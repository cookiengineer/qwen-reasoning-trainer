package train

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

type moeRoute struct {
	expert  int
	tokens  []int32
	weights []float32
}

// DeviceMoE is the device-resident Qwen4 sparse MoE block with frozen base
// weights. Routing is computed from the small router logits on the host; all
// expert projections, shared expert, scatter and activation backward stay on
// the backend. Expert LoRA is added by the device trainer layer above this.
type DeviceMoE struct {
	be                      compute.Backend
	mobe                    compute.Qwen4MoEBackend
	n, T                    int
	nExp, topK, ffExp, ffSh int

	router, sharedGate, sharedUp, sharedDown, sharedInp compute.Buffer
	gateExps, upExps, downExps                          []compute.Buffer

	routes                                        []moeRoute
	x                                             compute.Buffer
	sg, su, siluG, sd, sgate, sgateN, shared, out compute.Buffer
}

func NewDeviceMoE(be compute.Backend, cfg *qwen4.Config, lw *qwen4.LayerWeights, T int) (*DeviceMoE, error) {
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
	if d.sharedGate, err = be.UploadWeight(lw.FfnGateShexp.Typ, lw.FfnGateShexp.Raw, lw.FfnGateShexp.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedUp, err = be.UploadWeight(lw.FfnUpShexp.Typ, lw.FfnUpShexp.Raw, lw.FfnUpShexp.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedDown, err = be.UploadWeight(lw.FfnDownShexp.Typ, lw.FfnDownShexp.Raw, lw.FfnDownShexp.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.sharedInp, err = be.UploadWeight(lw.FfnGateInpShexp.Typ, lw.FfnGateInpShexp.Raw, lw.FfnGateInpShexp.Dims); err != nil {
		d.Free()
		return nil, err
	}
	n := lw.FfnGateExps.ExpertCount()
	d.gateExps = make([]compute.Buffer, n)
	d.upExps = make([]compute.Buffer, n)
	d.downExps = make([]compute.Buffer, n)
	for e := 0; e < n; e++ {
		if d.gateExps[e], err = be.UploadWeight(lw.FfnGateExpsV[e].Typ, lw.FfnGateExpsV[e].Raw, lw.FfnGateExpsV[e].Dims); err != nil {
			d.Free()
			return nil, err
		}
		if d.upExps[e], err = be.UploadWeight(lw.FfnUpExpsV[e].Typ, lw.FfnUpExpsV[e].Raw, lw.FfnUpExpsV[e].Dims); err != nil {
			d.Free()
			return nil, err
		}
		if d.downExps[e], err = be.UploadWeight(lw.FfnDownExpsV[e].Typ, lw.FfnDownExpsV[e].Raw, lw.FfnDownExpsV[e].Dims); err != nil {
			d.Free()
			return nil, err
		}
	}
	return d, nil
}

func (d *DeviceMoE) Free() {
	if d == nil || d.be == nil {
		return
	}
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.router)
	free(d.sharedGate)
	free(d.sharedUp)
	free(d.sharedDown)
	free(d.sharedInp)
	for e := range d.gateExps {
		free(d.gateExps[e])
		free(d.upExps[e])
		free(d.downExps[e])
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
	free(d.sd)
	free(d.sgate)
	free(d.sgateN)
	free(d.shared)
	free(d.out)
	d.x, d.sg, d.su, d.siluG, d.sd, d.sgate, d.sgateN = nil, nil, nil, nil, nil, nil, nil
	d.shared, d.out = nil, nil
}

func topKProbs(logits []float32, nExp, T, k int) []moeRoute {
	routes := make([]moeRoute, 0)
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

	// Shared expert.
	if d.sg, err = d.be.MatMulWeight(d.sharedGate, d.x); err != nil {
		return nil, err
	}
	if d.su, err = d.be.MatMulWeight(d.sharedUp, d.x); err != nil {
		return nil, err
	}
	if d.siluG, err = d.be.Unary(compute.UnarySilu, d.sg); err != nil {
		return nil, err
	}
	sact, err := d.be.Binary(compute.BinaryMul, d.siluG, d.su)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(sact)
	if d.sd, err = d.be.MatMulWeight(d.sharedDown, sact); err != nil {
		return nil, err
	}
	sg, err := d.be.MatMulWeight(d.sharedInp, d.x)
	if err != nil {
		return nil, err
	}
	if d.sgate, err = d.be.Unary(compute.UnarySigmoid, sg); err != nil {
		d.be.Free(sg)
		return nil, err
	}
	d.be.Free(sg)
	if d.sgateN, err = d.mobe.BroadcastRow1(d.sgate, d.n, d.T); err != nil {
		return nil, err
	}
	if d.shared, err = d.be.Binary(compute.BinaryMul, d.sd, d.sgateN); err != nil {
		return nil, err
	}
	// Routed experts.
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
		g, err := d.be.MatMulWeight(d.gateExps[r.expert], xg)
		if err != nil {
			d.be.Free(xg)
			return nil, err
		}
		u, err := d.be.MatMulWeight(d.upExps[r.expert], xg)
		d.be.Free(xg)
		if err != nil {
			d.be.Free(g)
			return nil, err
		}
		silu, err := d.be.Unary(compute.UnarySilu, g)
		d.be.Free(g)
		if err != nil {
			d.be.Free(u)
			return nil, err
		}
		act, err := d.be.Binary(compute.BinaryMul, silu, u)
		d.be.Free(silu)
		d.be.Free(u)
		if err != nil {
			return nil, err
		}
		down, err := d.be.MatMulWeight(d.downExps[r.expert], act)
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

// Backward returns the activation gradient for the MoE block. Router weights
// and expert LoRA are not differentiated here; the device trainer layer adds
// adapter gradients around this block.
func (d *DeviceMoE) Backward(dOut *compute.Tensor) (*compute.Tensor, error) {
	if d.x == nil {
		return nil, fmt.Errorf("train: MoE backward without forward")
	}
	if len(dOut.F32) != d.n*d.T {
		return nil, compute.ErrShape
	}
	db, err := d.be.Upload(dOut)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(db)

	// Shared expert branch.
	dSd, err := d.be.Binary(compute.BinaryMul, db, d.sgateN)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSd)
	dSgateN, err := d.be.Binary(compute.BinaryMul, db, d.sd)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSgateN)
	dSgate, err := d.mobe.BroadcastRow1Back(dSgateN, d.n, d.T)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSgate)
	dSgatePre, err := d.be.Binary(compute.BinarySigmoidBack, d.sgate, dSgate)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSgatePre)
	dXGate, err := d.be.MatMulWeightTranspose(d.sharedInp, dSgatePre)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXGate)
	dSact, err := d.be.MatMulWeightTranspose(d.sharedDown, dSd)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSact)
	tmp, err := d.be.Binary(compute.BinaryMul, dSact, d.su)
	if err != nil {
		return nil, err
	}
	dSg, err := d.be.SiluBack(d.sg, tmp)
	d.be.Free(tmp)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSg)
	dSu, err := d.be.Binary(compute.BinaryMul, dSact, d.siluG)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dSu)
	dXSharedGate, err := d.be.MatMulWeightTranspose(d.sharedGate, dSg)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXSharedGate)
	dXSharedUp, err := d.be.MatMulWeightTranspose(d.sharedUp, dSu)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXSharedUp)
	dXShared, err := d.be.Binary(compute.BinaryAdd, dXGate, dXSharedGate)
	if err != nil {
		return nil, err
	}
	dXShared2, err := d.be.Binary(compute.BinaryAdd, dXShared, dXSharedUp)
	d.be.Free(dXShared)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXShared2)

	// Routed experts.
	zero := compute.NewF32(d.n, d.T)
	dXr, err := d.be.Upload(zero)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXr)
	for _, r := range d.routes {
		xg, err := d.be.GetRows(d.x, r.tokens)
		if err != nil {
			return nil, err
		}
		g, err := d.be.MatMulWeight(d.gateExps[r.expert], xg)
		if err != nil {
			d.be.Free(xg)
			return nil, err
		}
		u, err := d.be.MatMulWeight(d.upExps[r.expert], xg)
		d.be.Free(xg)
		if err != nil {
			d.be.Free(g)
			return nil, err
		}
		silu, err := d.be.Unary(compute.UnarySilu, g)
		if err != nil {
			d.be.Free(g)
			d.be.Free(u)
			return nil, err
		}
		dE, err := d.be.GetRows(db, r.tokens)
		if err != nil {
			d.be.Free(g)
			d.be.Free(u)
			d.be.Free(silu)
			return nil, err
		}
		wbuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(r.weights)}, F32: r.weights})
		if err != nil {
			return nil, err
		}
		dEW, err := d.mobe.ScaleCols(dE, wbuf, d.n, len(r.tokens))
		d.be.Free(dE)
		d.be.Free(wbuf)
		if err != nil {
			return nil, err
		}
		dAct, err := d.be.MatMulWeightTranspose(d.downExps[r.expert], dEW)
		d.be.Free(dEW)
		if err != nil {
			return nil, err
		}
		tmp, err := d.be.Binary(compute.BinaryMul, dAct, u)
		if err != nil {
			return nil, err
		}
		dGpre, err := d.be.SiluBack(g, tmp)
		d.be.Free(tmp)
		d.be.Free(g)
		if err != nil {
			return nil, err
		}
		dU, err := d.be.Binary(compute.BinaryMul, dAct, silu)
		d.be.Free(dAct)
		d.be.Free(silu)
		d.be.Free(u)
		if err != nil {
			return nil, err
		}
		dXg, err := d.be.MatMulWeightTranspose(d.gateExps[r.expert], dGpre)
		d.be.Free(dGpre)
		if err != nil {
			return nil, err
		}
		dXu, err := d.be.MatMulWeightTranspose(d.upExps[r.expert], dU)
		d.be.Free(dU)
		if err != nil {
			d.be.Free(dXg)
			return nil, err
		}
		dXe, err := d.be.Binary(compute.BinaryAdd, dXg, dXu)
		d.be.Free(dXg)
		d.be.Free(dXu)
		if err != nil {
			return nil, err
		}
		ones := make([]float32, len(r.tokens))
		for i := range ones {
			ones[i] = 1
		}
		wone, err := d.be.Upload(&compute.Tensor{Dims: []int{len(ones)}, F32: ones})
		if err != nil {
			d.be.Free(dXe)
			return nil, err
		}
		idx := make([]float32, len(r.tokens))
		for i, t := range r.tokens {
			idx[i] = float32(t)
		}
		ibuf, err := d.be.Upload(&compute.Tensor{Dims: []int{len(idx)}, F32: idx})
		if err != nil {
			d.be.Free(dXe)
			d.be.Free(wone)
			return nil, err
		}
		err = d.mobe.ScatterAddCols(dXr, dXe, wone, ibuf, d.n, len(r.tokens), d.T)
		d.be.Free(dXe)
		d.be.Free(wone)
		d.be.Free(ibuf)
		if err != nil {
			return nil, err
		}
	}
	dX, err := d.be.Binary(compute.BinaryAdd, dXShared2, dXr)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dX)
	return d.be.Download(dX)
}
