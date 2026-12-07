package train

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

type moeRoute struct {
	expert  int
	tokens  []int32
	weights []float32
}

// Qwen4LinearGrad is a pair of device-resident LoRA adapter gradients.
type Qwen4LinearGrad struct {
	DA, DB compute.Buffer
}

// Qwen4MoEGrads holds all adapter gradients produced by the device MoE block.
type Qwen4MoEGrads struct {
	SharedGate, SharedUp, SharedDown Qwen4LinearGrad
	GateExps, UpExps, DownExps       []Qwen4LinearGrad
}

// DeviceMoE is the device-resident Qwen4 sparse MoE block. Routing is computed
// from the small router logits on the host; shared and routed expert
// projections, activation backward and all LoRA adapter gradients stay on the
// backend.
type DeviceMoE struct {
	be                      compute.Backend
	mobe                    compute.Qwen4MoEBackend
	n, T                    int
	nExp, topK, ffExp, ffSh int

	router, sharedInp                compute.Buffer
	sharedGate, sharedUp, sharedDown devLin
	// One uploaded parent per stacked expert tensor; per-expert base weights
	// are shared views into these buffers.
	gateExpsBase, upExpsBase, downExpsBase compute.Buffer
	gateExps, upExps, downExps             []devLin

	// Grouped expert path.
	grouped                              bool
	gbe                                  compute.Qwen4GroupedMoEBackend
	qbe                                  compute.Qwen4GroupedMoEQuantBackend
	tileCols, totalTiles                 int
	gateA, gateB, upA, upB, downA, downB compute.Buffer
	pairExp, pairStarts, pairCounts      compute.Buffer
	pairTok                              []int32
	pairW                                []float32
	xg, gateOut, upOut, act              compute.Buffer
	gateU, upU, downU                    compute.Buffer
	gateSilu                             compute.Buffer
	loraScale                            float32
	groupedGrads                         []compute.Buffer

	routes []moeRoute

	x, sg, su, siluG, sact, sd, sgate, sgateN, shared, out compute.Buffer
	uSG, uSU, uSD                                          compute.Buffer
}

func NewDeviceMoE(be compute.Backend, cfg *qwen4.Config, lw *qwen4.LayerWeights, T int, loCfg LoRAConfig, seed uint64) (*DeviceMoE, error) {
	mb, ok := be.(compute.Qwen4MoEBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4MoEBackend")
	}
	d := &DeviceMoE{be: be, mobe: mb, n: cfg.NEmbd, T: T,
		nExp: cfg.NExperts, topK: cfg.NExpertsUsed, ffExp: cfg.NFfExp, ffSh: cfg.NFfShexp}
	var err error
	if d.router, err = be.UploadWeight(lw.FfnGateInp.Typ, lw.FfnGateInp.Raw, lw.FfnGateInp.Dims); err != nil {
		return nil, err
	}
	if d.sharedInp, err = be.UploadWeight(lw.FfnGateInpShexp.Typ, lw.FfnGateInpShexp.Raw, lw.FfnGateInpShexp.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedGate, err = newDevLin(be, lw.FfnGateShexp, loCfg, seed+1); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedUp, err = newDevLin(be, lw.FfnUpShexp, loCfg, seed+2); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedDown, err = newDevLin(be, lw.FfnDownShexp, loCfg, seed+3); err != nil {
		d.Free()
		return nil, err
	}
	n := lw.FfnGateExps.ExpertCount()
	d.gateExps = make([]devLin, n)
	d.upExps = make([]devLin, n)
	d.downExps = make([]devLin, n)
	if d.gateExpsBase, err = be.UploadWeight(lw.FfnGateExps.Typ, lw.FfnGateExps.Raw, lw.FfnGateExps.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.upExpsBase, err = be.UploadWeight(lw.FfnUpExps.Typ, lw.FfnUpExps.Raw, lw.FfnUpExps.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.downExpsBase, err = be.UploadWeight(lw.FfnDownExps.Typ, lw.FfnDownExps.Raw, lw.FfnDownExps.Dims); err != nil {
		d.Free()
		return nil, err
	}
	for e := 0; e < n; e++ {
		base := seed + 4 + uint64(e)*3
		g, err := expertView(be, d.gateExpsBase, lw.FfnGateExps, lw.FfnGateExpsV[e], e)
		if err != nil {
			d.Free()
			return nil, err
		}
		if d.gateExps[e], err = newDevLinBase(be, lw.FfnGateExpsV[e], g, loCfg, base); err != nil {
			d.Free()
			return nil, err
		}
		u, err := expertView(be, d.upExpsBase, lw.FfnUpExps, lw.FfnUpExpsV[e], e)
		if err != nil {
			d.Free()
			return nil, err
		}
		if d.upExps[e], err = newDevLinBase(be, lw.FfnUpExpsV[e], u, loCfg, base+1); err != nil {
			d.Free()
			return nil, err
		}
		dn, err := expertView(be, d.downExpsBase, lw.FfnDownExps, lw.FfnDownExpsV[e], e)
		if err != nil {
			d.Free()
			return nil, err
		}
		if d.downExps[e], err = newDevLinBase(be, lw.FfnDownExpsV[e], dn, loCfg, base+2); err != nil {
			d.Free()
			return nil, err
		}
	}
	if err := d.initGrouped(); err != nil {
		d.Free()
		return nil, err
	}
	return d, nil
}

// expertView returns a shared device view of expert e in parent, falling back
// to a per-expert upload when the backend or alignment does not support views.
func expertView(be compute.Backend, parentBase compute.Buffer, parent, view *qwen38.Weight, e int) (compute.Buffer, error) {
	if vb, ok := be.(compute.WeightViewBackend); ok {
		size, err := parent.Typ.Size(int64(parent.In()) * int64(parent.Out()))
		if err == nil {
			if b, err := vb.WeightView(parentBase, int64(e)*size, []int{view.In(), view.Out()}); err == nil {
				return b, nil
			}
		}
	}
	return be.UploadWeight(view.Typ, view.Raw, view.Dims)
}

// FreeGroupedGrads releases the expert-gradient arenas retained by the last
// grouped backward. Call it only after the gradients have been copied or
// accumulated into owned buffers.
func (d *DeviceMoE) FreeGroupedGrads() {
	if d == nil || d.be == nil {
		return
	}
	for _, b := range d.groupedGrads {
		d.be.Free(b)
	}
	d.groupedGrads = nil
}

func (d *DeviceMoE) Free() {
	if d == nil || d.be == nil {
		return
	}
	d.FreeGroupedGrads()
	d.be.Free(d.router)
	d.be.Free(d.sharedInp)
	d.be.Free(d.gateExpsBase)
	d.be.Free(d.upExpsBase)
	d.be.Free(d.downExpsBase)
	freeBufs(d.be, &d.gateA, &d.gateB, &d.upA, &d.upB, &d.downA, &d.downB)
	d.sharedGate.Free()
	d.sharedUp.Free()
	d.sharedDown.Free()
	for e := range d.gateExps {
		d.gateExps[e].Free()
		d.upExps[e].Free()
		d.downExps[e].Free()
	}
	d.release()
	d.be = nil
}

func (d *DeviceMoE) release() {
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.x)
	free(d.sg)
	free(d.su)
	free(d.siluG)
	free(d.sact)
	free(d.sd)
	free(d.sgate)
	free(d.sgateN)
	free(d.shared)
	free(d.out)
	free(d.uSG)
	free(d.uSU)
	free(d.uSD)
	freeBufs(d.be, &d.pairExp, &d.pairStarts, &d.pairCounts)
	d.x, d.sg, d.su, d.siluG, d.sact, d.sd, d.sgate, d.sgateN = nil, nil, nil, nil, nil, nil, nil, nil
	d.shared, d.out, d.uSG, d.uSU, d.uSD = nil, nil, nil, nil, nil
}

func topKProbs(logits []float32, nExp, T, k int) []moeRoute {
	weightsByExp := make([][]float32, nExp)
	tokensByExp := make([][]int32, nExp)
	for t := 0; t < T; t++ {
		row := logits[t*nExp : (t+1)*nExp]
		probs := make([]float32, nExp)
		max := float32(math.Inf(-1))
		for _, v := range row {
			if v > max {
				max = v
			}
		}
		var sum float32
		for i, v := range row {
			e := float32(math.Exp(float64(v - max)))
			probs[i] = e
			sum += e
		}
		for i := range probs {
			probs[i] /= sum
		}
		order := make([]int, nExp)
		for i := range order {
			order[i] = i
		}
		sort.Slice(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })
		sel := order[:k]
		var wsum float32
		for _, e := range sel {
			wsum += probs[e]
		}
		for _, e := range sel {
			w := probs[e]
			if wsum != 0 {
				w /= wsum
			}
			tokensByExp[e] = append(tokensByExp[e], int32(t))
			weightsByExp[e] = append(weightsByExp[e], w)
		}
	}
	routes := make([]moeRoute, 0)
	for e := 0; e < nExp; e++ {
		if len(tokensByExp[e]) > 0 {
			routes = append(routes, moeRoute{expert: e, tokens: tokensByExp[e], weights: weightsByExp[e]})
		}
	}
	return routes
}

func (d *DeviceMoE) Forward(x *compute.Tensor) (*compute.Tensor, error) {
	d.release()
	if len(x.F32) != d.n*d.T {
		return nil, compute.ErrShape
	}
	var err error
	if d.x, err = d.be.Upload(x); err != nil {
		return nil, err
	}
	logits, err := d.be.MatMulWeight(d.router, d.x)
	if err != nil {
		return nil, err
	}
	logitT, err := d.be.Download(logits)
	d.be.Free(logits)
	if err != nil {
		return nil, err
	}
	d.routes = topKProbs(logitT.F32, d.nExp, d.T, d.topK)
	if d.grouped {
		if d.sg, d.uSG, err = d.sharedGate.forward(d.x); err != nil {
			return nil, err
		}
		if d.su, d.uSU, err = d.sharedUp.forward(d.x); err != nil {
			return nil, err
		}
		if d.siluG, err = d.be.Unary(compute.UnarySilu, d.sg); err != nil {
			return nil, err
		}
		if d.sact, err = d.be.Binary(compute.BinaryMul, d.siluG, d.su); err != nil {
			return nil, err
		}
		if d.sd, d.uSD, err = d.sharedDown.forward(d.sact); err != nil {
			return nil, err
		}
		sgRaw, err := d.be.MatMulWeight(d.sharedInp, d.x)
		if err != nil {
			return nil, err
		}
		if d.sgate, err = d.be.Unary(compute.UnarySigmoid, sgRaw); err != nil {
			d.be.Free(sgRaw)
			return nil, err
		}
		d.be.Free(sgRaw)
		if d.sgateN, err = d.mobe.BroadcastRow1(d.sgate, d.n, d.T); err != nil {
			return nil, err
		}
		if d.shared, err = d.be.Binary(compute.BinaryMul, d.sd, d.sgateN); err != nil {
			return nil, err
		}
		return d.forwardGrouped()
	}

	if d.sg, d.uSG, err = d.sharedGate.forward(d.x); err != nil {
		return nil, err
	}
	if d.su, d.uSU, err = d.sharedUp.forward(d.x); err != nil {
		return nil, err
	}
	if d.siluG, err = d.be.Unary(compute.UnarySilu, d.sg); err != nil {
		return nil, err
	}
	if d.sact, err = d.be.Binary(compute.BinaryMul, d.siluG, d.su); err != nil {
		return nil, err
	}
	if d.sd, d.uSD, err = d.sharedDown.forward(d.sact); err != nil {
		return nil, err
	}
	sgRaw, err := d.be.MatMulWeight(d.sharedInp, d.x)
	if err != nil {
		return nil, err
	}
	if d.sgate, err = d.be.Unary(compute.UnarySigmoid, sgRaw); err != nil {
		d.be.Free(sgRaw)
		return nil, err
	}
	d.be.Free(sgRaw)
	if d.sgateN, err = d.mobe.BroadcastRow1(d.sgate, d.n, d.T); err != nil {
		return nil, err
	}
	if d.shared, err = d.be.Binary(compute.BinaryMul, d.sd, d.sgateN); err != nil {
		return nil, err
	}

	zero := compute.NewF32(d.n, d.T)
	d.out, err = d.be.Upload(zero)
	if err != nil {
		return nil, err
	}
	for _, r := range d.routes {
		xg, err := d.be.GetRows(d.x, r.tokens)
		if err != nil {
			return nil, err
		}
		g, uG, err := d.gateExps[r.expert].forward(xg)
		if err != nil {
			d.be.Free(xg)
			return nil, err
		}
		d.be.Free(uG)
		u, uU, err := d.upExps[r.expert].forward(xg)
		if err != nil {
			d.be.Free(xg)
			return nil, err
		}
		d.be.Free(uU)
		d.be.Free(xg)
		silu, err := d.be.Unary(compute.UnarySilu, g)
		d.be.Free(g)
		if err != nil {
			return nil, err
		}
		act, err := d.be.Binary(compute.BinaryMul, silu, u)
		d.be.Free(silu)
		d.be.Free(u)
		if err != nil {
			return nil, err
		}
		down, uD, err := d.downExps[r.expert].forward(act)
		d.be.Free(uD)
		d.be.Free(act)
		if err != nil {
			return nil, err
		}
		wbuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(r.weights)}, F32: r.weights})
		if err != nil {
			d.be.Free(down)
			return nil, err
		}
		idx := make([]float32, len(r.tokens))
		for i, t := range r.tokens {
			idx[i] = float32(t)
		}
		ibuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(idx)}, F32: idx})
		if err != nil {
			d.be.Free(down)
			d.be.Free(wbuf)
			return nil, err
		}
		err = d.mobe.ScatterAddCols(d.out, down, wbuf, ibuf, d.n, len(r.tokens), d.T)
		d.be.Free(down)
		d.be.Free(wbuf)
		d.be.Free(ibuf)
		if err != nil {
			return nil, err
		}
	}
	sum, err := d.be.Binary(compute.BinaryAdd, d.shared, d.out)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(sum)
	return d.be.Download(sum)
}

// Backward returns the activation gradient and every adapter gradient.
func (d *DeviceMoE) Backward(dOut *compute.Tensor) (*compute.Tensor, *Qwen4MoEGrads, error) {
	if d.x == nil {
		return nil, nil, fmt.Errorf("train: MoE backward without forward")
	}
	if d.grouped {
		return d.backwardGrouped(dOut)
	}
	db, err := d.be.Upload(dOut)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(db)
	grads := &Qwen4MoEGrads{
		GateExps: make([]Qwen4LinearGrad, len(d.gateExps)),
		UpExps:   make([]Qwen4LinearGrad, len(d.upExps)),
		DownExps: make([]Qwen4LinearGrad, len(d.downExps)),
	}

	dSd, err := d.be.Binary(compute.BinaryMul, db, d.sgateN)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSd)
	dSgateN, err := d.be.Binary(compute.BinaryMul, db, d.sd)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSgateN)
	dSgate, err := d.mobe.BroadcastRow1Back(dSgateN, d.n, d.T)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSgate)
	dSgatePre, err := d.be.Binary(compute.BinarySigmoidBack, d.sgate, dSgate)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSgatePre)
	dXGate, err := d.be.MatMulWeightTranspose(d.sharedInp, dSgatePre)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dXGate)
	dSact, dASD, dBSD, err := d.sharedDown.backward(d.sact, d.uSD, dSd)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedDown = Qwen4LinearGrad{DA: dASD, DB: dBSD}
	defer d.be.Free(dSact)
	tmp, err := d.be.Binary(compute.BinaryMul, dSact, d.su)
	if err != nil {
		return nil, nil, err
	}
	dSg, err := d.be.SiluBack(d.sg, tmp)
	d.be.Free(tmp)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSg)
	dSu, err := d.be.Binary(compute.BinaryMul, dSact, d.siluG)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dSu)
	dXSG, dASG, dBSG, err := d.sharedGate.backward(d.x, d.uSG, dSg)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedGate = Qwen4LinearGrad{DA: dASG, DB: dBSG}
	defer d.be.Free(dXSG)
	dXSU, dASU, dBSu, err := d.sharedUp.backward(d.x, d.uSU, dSu)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedUp = Qwen4LinearGrad{DA: dASU, DB: dBSu}
	defer d.be.Free(dXSU)
	dXShared, err := d.be.Binary(compute.BinaryAdd, dXGate, dXSG)
	if err != nil {
		return nil, nil, err
	}
	dXShared2, err := d.be.Binary(compute.BinaryAdd, dXShared, dXSU)
	d.be.Free(dXShared)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dXShared2)

	zero := compute.NewF32(d.n, d.T)
	dXr, err := d.be.Upload(zero)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dXr)
	for _, r := range d.routes {
		xg, err := d.be.GetRows(d.x, r.tokens)
		if err != nil {
			return nil, nil, err
		}
		g, uG, err := d.gateExps[r.expert].forward(xg)
		if err != nil {
			d.be.Free(xg)
			return nil, nil, err
		}
		u, uU, err := d.upExps[r.expert].forward(xg)
		if err != nil {
			d.be.Free(g)
			d.be.Free(uG)
			d.be.Free(xg)
			return nil, nil, err
		}
		silu, err := d.be.Unary(compute.UnarySilu, g)
		if err != nil {
			return nil, nil, err
		}
		act, err := d.be.Binary(compute.BinaryMul, silu, u)
		if err != nil {
			return nil, nil, err
		}
		_, uD, err := d.downExps[r.expert].forward(act)
		if err != nil {
			return nil, nil, err
		}
		dE, err := d.be.GetRows(db, r.tokens)
		if err != nil {
			return nil, nil, err
		}
		wbuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(r.weights)}, F32: r.weights})
		if err != nil {
			return nil, nil, err
		}
		dEW, err := d.mobe.ScaleCols(dE, wbuf, d.n, len(r.tokens))
		d.be.Free(dE)
		d.be.Free(wbuf)
		if err != nil {
			return nil, nil, err
		}
		dAct, dAD, dBD, err := d.downExps[r.expert].backward(act, uD, dEW)
		d.be.Free(dEW)
		grads.DownExps[r.expert] = Qwen4LinearGrad{DA: dAD, DB: dBD}
		if err != nil {
			return nil, nil, err
		}
		tmp, err := d.be.Binary(compute.BinaryMul, dAct, u)
		if err != nil {
			return nil, nil, err
		}
		dGpre, err := d.be.SiluBack(g, tmp)
		d.be.Free(tmp)
		if err != nil {
			return nil, nil, err
		}
		dU, err := d.be.Binary(compute.BinaryMul, dAct, silu)
		d.be.Free(dAct)
		if err != nil {
			return nil, nil, err
		}
		dXg, dAG, dBG, err := d.gateExps[r.expert].backward(xg, uG, dGpre)
		grads.GateExps[r.expert] = Qwen4LinearGrad{DA: dAG, DB: dBG}
		if err != nil {
			return nil, nil, err
		}
		dXu, dAU, dBU, err := d.upExps[r.expert].backward(xg, uU, dU)
		grads.UpExps[r.expert] = Qwen4LinearGrad{DA: dAU, DB: dBU}
		d.be.Free(dGpre)
		d.be.Free(dU)
		d.be.Free(g)
		d.be.Free(u)
		d.be.Free(silu)
		d.be.Free(act)
		d.be.Free(uG)
		d.be.Free(uU)
		d.be.Free(uD)
		d.be.Free(xg)
		if err != nil {
			return nil, nil, err
		}
		dXe, err := d.be.Binary(compute.BinaryAdd, dXg, dXu)
		d.be.Free(dXg)
		d.be.Free(dXu)
		if err != nil {
			return nil, nil, err
		}
		ones := make([]float32, len(r.tokens))
		for i := range ones {
			ones[i] = 1
		}
		wone, err := d.be.Upload(&compute.Tensor{Dims: []int{len(ones)}, F32: ones})
		if err != nil {
			d.be.Free(dXe)
			return nil, nil, err
		}
		idx := make([]float32, len(r.tokens))
		for i, t := range r.tokens {
			idx[i] = float32(t)
		}
		ibuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(idx)}, F32: idx})
		if err != nil {
			d.be.Free(dXe)
			d.be.Free(wone)
			return nil, nil, err
		}
		err = d.mobe.ScatterAddCols(dXr, dXe, wone, ibuf, d.n, len(r.tokens), d.T)
		d.be.Free(dXe)
		d.be.Free(wone)
		d.be.Free(ibuf)
		if err != nil {
			return nil, nil, err
		}
	}
	dX, err := d.be.Binary(compute.BinaryAdd, dXShared2, dXr)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(dX)
	out, err := d.be.Download(dX)
	if err != nil {
		return nil, nil, err
	}
	return out, grads, nil
}
