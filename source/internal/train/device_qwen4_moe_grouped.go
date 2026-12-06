package train

import (
	"fmt"
	"os"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// initGrouped checks for grouped-kernel support and consolidates expert LoRA
// factors into per-projection arenas.
func (d *DeviceMoE) initGrouped() error {
	gbe, ok := d.be.(compute.Qwen4GroupedMoEBackend)
	if !ok {
		return nil
	}
	viewer, ok := d.be.(compute.WeightViewBackend)
	if !ok {
		return nil
	}
	n, ff := d.n, d.ffExp
	r := d.gateExps[0].lora.A.Ne(1)
	d.loraScale = d.gateExps[0].scale
	if err := d.consolidateGroup(d.gateExps, n, ff, r, viewer, &d.gateA, &d.gateB); err != nil {
		return err
	}
	if err := d.consolidateGroup(d.upExps, n, ff, r, viewer, &d.upA, &d.upB); err != nil {
		return err
	}
	if err := d.consolidateGroup(d.downExps, ff, n, r, viewer, &d.downA, &d.downB); err != nil {
		return err
	}
	d.gbe = gbe
	if os.Getenv("QWEN4_MOE_QUANT") != "0" {
		if q, ok := d.be.(compute.Qwen4GroupedMoEQuantBackend); ok {
			d.qbe = q
		}
	}
	d.grouped = true
	if os.Getenv("QWEN4_TRACE_MOE") != "" {
		typ := "unknown"
		if d.gateExpsBase != nil {
			typ = d.gateExpsBase.Type().String()
		}
		fmt.Fprintf(os.Stderr, "grouped MoE: parent=%s quant=%v\n", typ, d.qbe != nil)
	}
	return nil
}

// syncGroupedAdapters downloads the packed expert-adapter arenas and refreshes
// the host LoRA tensors. The grouped adapters stay pinned to these arenas (the
// global consolidation skips them), so this is also what checkpointing and
// overrides read.
func (d *DeviceMoE) syncGroup(aArena, bArena compute.Buffer, lins []devLin, strideA, strideB int) error {
	if aArena == nil || bArena == nil {
		return nil
	}
	ta, err := d.be.Download(aArena)
	if err != nil {
		return err
	}
	tb, err := d.be.Download(bArena)
	if err != nil {
		return err
	}
	for e := range lins {
		a, b := lins[e].lora.A, lins[e].lora.B
		if len(a.F32) != strideA || len(b.F32) != strideB {
			return fmt.Errorf("train: grouped adapter shape mismatch")
		}
		copy(a.F32, ta.F32[e*strideA:(e+1)*strideA])
		copy(b.F32, tb.F32[e*strideB:(e+1)*strideB])
	}
	return nil
}

func (d *DeviceMoE) syncGroupedAdapters() error {
	if !d.grouped {
		return nil
	}
	r := d.loraRank()
	if err := d.syncGroup(d.gateA, d.gateB, d.gateExps, d.n*r, d.ffExp*r); err != nil {
		return err
	}
	if err := d.syncGroup(d.upA, d.upB, d.upExps, d.n*r, d.ffExp*r); err != nil {
		return err
	}
	return d.syncGroup(d.downA, d.downB, d.downExps, d.ffExp*r, d.n*r)
}

// planTiles chooses the grouped column tile and its total tile count for the
// current route. Small batches get narrow tiles so padding does not dominate;
// large batches amortize the weight decode over wider tiles.
func (d *DeviceMoE) planTiles(P int) {
	active := 0
	for _, r := range d.routes {
		if len(r.tokens) > 0 {
			active++
		}
	}
	if active == 0 || P == 0 {
		d.tileCols, d.totalTiles = 4, 0
		return
	}
	avg := (P + active - 1) / active
	tc := 4
	for tc < avg && tc < 32 {
		tc *= 2
	}
	if tc > 32 {
		tc = 32
	}
	total := 0
	for _, r := range d.routes {
		c := len(r.tokens)
		if c > 0 {
			total += (c + tc - 1) / tc
		}
	}
	d.tileCols, d.totalTiles = tc, total
}

// quantGrouped reports whether the parent type has a direct quantized decoder
// and the backend exposes it.
func (d *DeviceMoE) quantGrouped(parent compute.Buffer) bool {
	return d.qbe != nil && parent != nil && compute.Qwen4MoEQuantSupported(parent.Type())
}

// groupedBase computes the frozen base projection for the grouped pairs.
func (d *DeviceMoE) groupedBase(parent, x compute.Buffer, K, N, P int) (compute.Buffer, error) {
	if d.quantGrouped(parent) {
		return d.qbe.MoEGroupedMatMulQuant(parent, x, d.pairStarts, d.pairCounts, d.tileCols, d.totalTiles, K, N, P)
	}
	w, err := d.dequantOwned(parent)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(w)
	return d.gbe.MoEGroupedMatMul(w, x, d.pairExp, K, N, P)
}

// groupedBaseT is the transposed counterpart of groupedBase.
func (d *DeviceMoE) groupedBaseT(parent, dY compute.Buffer, K, N, P int) (compute.Buffer, error) {
	if d.quantGrouped(parent) {
		return d.qbe.MoEGroupedMatMulQuantT(parent, dY, d.pairStarts, d.pairCounts, d.tileCols, d.totalTiles, K, N, P)
	}
	w, err := d.dequantOwned(parent)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(w)
	return d.gbe.MoEGroupedMatMulT(w, dY, d.pairExp, K, N, P)
}

// consolidateGroup packs lins into one A arena [E,K,R] and B arena [E,N,R],
// then replaces each adapter buffer with a shared view into the arena.
func (d *DeviceMoE) consolidateGroup(lins []devLin, K, N, R int, viewer compute.WeightViewBackend, aOut, bOut *compute.Buffer) error {
	E := len(lins)
	aHost := compute.NewF32(K*R, E)
	bHost := compute.NewF32(N*R, E)
	for e := range lins {
		if len(lins[e].lora.A.F32) != K*R || len(lins[e].lora.B.F32) != N*R {
			return fmt.Errorf("train: grouped MoE adapter shape mismatch")
		}
		copy(aHost.F32[e*K*R:], lins[e].lora.A.F32)
		copy(bHost.F32[e*N*R:], lins[e].lora.B.F32)
	}
	a, err := d.be.Upload(aHost)
	if err != nil {
		return err
	}
	b, err := d.be.Upload(bHost)
	if err != nil {
		d.be.Free(a)
		return err
	}
	av := make([]compute.Buffer, E)
	bv := make([]compute.Buffer, E)
	for e := 0; e < E; e++ {
		if av[e], err = viewer.WeightView(a, int64(e*K*R*4), []int{K, R}); err != nil {
			d.be.Free(a)
			d.be.Free(b)
			return err
		}
		if bv[e], err = viewer.WeightView(b, int64(e*N*R*4), []int{R, N}); err != nil {
			d.be.Free(a)
			d.be.Free(b)
			return err
		}
	}
	for e := 0; e < E; e++ {
		d.be.Free(lins[e].a)
		d.be.Free(lins[e].b)
		lins[e].a = av[e]
		lins[e].b = bv[e]
		lins[e].groupArena = true
	}
	*aOut, *bOut = a, b
	return nil
}

func (d *DeviceMoE) dequantOwned(w compute.Buffer) (compute.Buffer, error) {
	if x, ok := d.be.(interface {
		DequantWeightNoScratch(compute.Buffer) (compute.Buffer, error)
	}); ok {
		return x.DequantWeightNoScratch(w)
	}
	return d.be.DequantWeight(w)
}

// groupedLinear computes base(x) + scale*B(A^T x) for flattened pairs.
func (d *DeviceMoE) groupedLinear(parent, a, b, x compute.Buffer, K, N, P int) (y, u compute.Buffer, err error) {
	base, err := d.groupedBase(parent, x, K, N, P)
	if err != nil {
		return nil, nil, err
	}
	u, err = d.gbe.MoEGroupedLoRAMT(a, x, d.pairExp, K, d.loraRank(), P, 1, K)
	if err != nil {
		d.be.Free(base)
		return nil, nil, err
	}
	v, err := d.gbe.MoEGroupedLoRAMM(b, u, d.pairExp, N, d.loraRank(), P, d.loraRank(), 1)
	if err != nil {
		d.be.Free(base)
		d.be.Free(u)
		return nil, nil, err
	}
	vs, err := d.be.Scale(v, d.loraScale)
	d.be.Free(v)
	if err != nil {
		d.be.Free(base)
		d.be.Free(u)
		return nil, nil, err
	}
	y, err = d.be.Binary(compute.BinaryAdd, base, vs)
	d.be.Free(base)
	d.be.Free(vs)
	if err != nil {
		d.be.Free(u)
		return nil, nil, err
	}
	return y, u, nil
}

func (d *DeviceMoE) loraRank() int { return d.gateExps[0].lora.A.Ne(1) }

// buildPairs flattens routes into (token, weight, expert) arrays.
func (d *DeviceMoE) buildPairs() error {
	P := 0
	for _, r := range d.routes {
		P += len(r.tokens)
	}
	d.pairTok = d.pairTok[:0]
	d.pairW = d.pairW[:0]
	exp := make([]float32, 0, P)
	starts := make([]float32, d.nExp)
	counts := make([]float32, d.nExp)
	for _, r := range d.routes {
		starts[r.expert] = float32(len(d.pairTok))
		counts[r.expert] = float32(len(r.tokens))
		for i, t := range r.tokens {
			d.pairTok = append(d.pairTok, t)
			d.pairW = append(d.pairW, r.weights[i])
			exp = append(exp, float32(r.expert))
		}
	}
	var err error
	d.pairExp, err = d.be.Upload(&compute.Tensor{Dims: []int{P}, F32: exp})
	if err != nil {
		return err
	}
	d.pairStarts, err = d.be.Upload(&compute.Tensor{Dims: []int{d.nExp}, F32: starts})
	if err != nil {
		return err
	}
	d.pairCounts, err = d.be.Upload(&compute.Tensor{Dims: []int{d.nExp}, F32: counts})
	return err
}

// forwardGrouped is the grouped-kernel MoE forward.
func (d *DeviceMoE) forwardGrouped() (*compute.Tensor, error) {
	be := d.be
	if err := d.buildPairs(); err != nil {
		return nil, err
	}
	P := len(d.pairTok)
	if P == 0 {
		return nil, fmt.Errorf("train: MoE route is empty")
	}
	d.planTiles(P)
	var err error
	d.xg, err = be.GetRows(d.x, d.pairTok)
	if err != nil {
		return nil, err
	}
	d.gateOut, d.gateU, err = d.groupedLinear(d.gateExpsBase, d.gateA, d.gateB, d.xg, d.n, d.ffExp, P)
	if err != nil {
		return nil, err
	}
	d.upOut, d.upU, err = d.groupedLinear(d.upExpsBase, d.upA, d.upB, d.xg, d.n, d.ffExp, P)
	if err != nil {
		return nil, err
	}
	if d.gateSilu, err = be.Unary(compute.UnarySilu, d.gateOut); err != nil {
		return nil, err
	}
	if d.act, err = be.Binary(compute.BinaryMul, d.gateSilu, d.upOut); err != nil {
		return nil, err
	}
	downOut, downU, err := d.groupedLinear(d.downExpsBase, d.downA, d.downB, d.act, d.ffExp, d.n, P)
	if err != nil {
		return nil, err
	}
	d.downU = downU
	defer be.Free(downOut)
	zero := compute.NewF32(d.n, d.T)
	if d.out, err = be.Upload(zero); err != nil {
		return nil, err
	}
	wbuf, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: d.pairW})
	if err != nil {
		return nil, err
	}
	defer be.Free(wbuf)
	idx := make([]float32, P)
	for i, t := range d.pairTok {
		idx[i] = float32(t)
	}
	ibuf, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: idx})
	if err != nil {
		return nil, err
	}
	defer be.Free(ibuf)
	if err := d.mobe.ScatterAddCols(d.out, downOut, wbuf, ibuf, d.n, P, d.T); err != nil {
		return nil, err
	}
	sum, err := be.Binary(compute.BinaryAdd, d.shared, d.out)
	if err != nil {
		return nil, err
	}
	defer be.Free(sum)
	return be.Download(sum)
}

// gradViews makes per-expert views for a packed gradient arena.
func (d *DeviceMoE) gradViews(buf compute.Buffer, stride int, dims []int) ([]compute.Buffer, error) {
	viewer, ok := d.be.(compute.WeightViewBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks weight views")
	}
	out := make([]compute.Buffer, len(d.gateExps))
	for e := range out {
		v, err := viewer.WeightView(buf, int64(e*stride*4), dims)
		if err != nil {
			return nil, err
		}
		out[e] = v
	}
	d.groupedGrads = append(d.groupedGrads, buf)
	return out, nil
}

func (d *DeviceMoE) groupedBackwardLinear(parent, a, b, x, pre, u compute.Buffer, K, N, P int) (dx, daBuf, dbBuf compute.Buffer, err error) {
	dxBase, err := d.groupedBaseT(parent, pre, K, N, P)
	if err != nil {
		return nil, nil, nil, err
	}
	dU, err := d.gbe.MoEGroupedLoRAMT(b, pre, d.pairExp, N, d.loraRank(), P, d.loraRank(), 1)
	if err != nil {
		d.be.Free(dxBase)
		return nil, nil, nil, err
	}
	dxLora, err := d.gbe.MoEGroupedLoRAMM(a, dU, d.pairExp, K, d.loraRank(), P, 1, K)
	if err != nil {
		d.be.Free(dxBase)
		d.be.Free(dU)
		return nil, nil, nil, err
	}
	scale, err := d.be.Scale(dxLora, d.loraScale)
	d.be.Free(dxLora)
	if err != nil {
		d.be.Free(dxBase)
		d.be.Free(dU)
		return nil, nil, nil, err
	}
	dx, err = d.be.Binary(compute.BinaryAdd, dxBase, scale)
	d.be.Free(dxBase)
	d.be.Free(scale)
	if err != nil {
		d.be.Free(dU)
		return nil, nil, nil, err
	}
	daBuf, err = d.gbe.MoEGroupedLoRAGrad(x, dU, d.pairStarts, d.pairCounts, d.nExp, K, d.loraRank(), P, 1, K)
	if err != nil {
		d.be.Free(dU)
		return nil, nil, nil, err
	}
	dbBuf, err = d.gbe.MoEGroupedLoRAGrad(pre, u, d.pairStarts, d.pairCounts, d.nExp, N, d.loraRank(), P, d.loraRank(), 1)
	d.be.Free(dU)
	if err != nil {
		return nil, nil, nil, err
	}
	return dx, daBuf, dbBuf, nil
}

// backwardGrouped is the grouped-kernel MoE backward.
func (d *DeviceMoE) backwardGrouped(dOut *compute.Tensor) (*compute.Tensor, *Qwen4MoEGrads, error) {
	be := d.be
	if d.xg == nil {
		return nil, nil, fmt.Errorf("train: grouped MoE backward without forward")
	}
	db, err := be.Upload(dOut)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(db)
	P := len(d.pairTok)
	grads := &Qwen4MoEGrads{
		GateExps: make([]Qwen4LinearGrad, len(d.gateExps)),
		UpExps:   make([]Qwen4LinearGrad, len(d.upExps)),
		DownExps: make([]Qwen4LinearGrad, len(d.downExps)),
	}

	// Shared expert backward is unchanged.
	dSd, err := be.Binary(compute.BinaryMul, db, d.sgateN)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSd)
	dSgateN, err := be.Binary(compute.BinaryMul, db, d.sd)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSgateN)
	dSgate, err := d.mobe.BroadcastRow1Back(dSgateN, d.n, d.T)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSgate)
	dSgatePre, err := be.Binary(compute.BinarySigmoidBack, d.sgate, dSgate)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSgatePre)
	dXGate, err := be.MatMulWeightTranspose(d.sharedInp, dSgatePre)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXGate)
	dSact, dASD, dBSD, err := d.sharedDown.backward(d.sact, d.uSD, dSd)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedDown = Qwen4LinearGrad{DA: dASD, DB: dBSD}
	defer be.Free(dSact)
	tmp, err := be.Binary(compute.BinaryMul, dSact, d.su)
	if err != nil {
		return nil, nil, err
	}
	dSg, err := be.SiluBack(d.sg, tmp)
	be.Free(tmp)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSg)
	dSu, err := be.Binary(compute.BinaryMul, dSact, d.siluG)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dSu)
	dXSG, dASG, dBSG, err := d.sharedGate.backward(d.x, d.uSG, dSg)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedGate = Qwen4LinearGrad{DA: dASG, DB: dBSG}
	defer be.Free(dXSG)
	dXSU, dASU, dBSu, err := d.sharedUp.backward(d.x, d.uSU, dSu)
	if err != nil {
		return nil, nil, err
	}
	grads.SharedUp = Qwen4LinearGrad{DA: dASU, DB: dBSu}
	defer be.Free(dXSU)
	dXShared, err := be.Binary(compute.BinaryAdd, dXGate, dXSG)
	if err != nil {
		return nil, nil, err
	}
	dXShared2, err := be.Binary(compute.BinaryAdd, dXShared, dXSU)
	be.Free(dXShared)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXShared2)

	dYg, err := be.GetRows(db, d.pairTok)
	if err != nil {
		return nil, nil, err
	}
	wbuf, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: d.pairW})
	if err != nil {
		be.Free(dYg)
		return nil, nil, err
	}
	dYw, err := d.mobe.ScaleCols(dYg, wbuf, d.n, P)
	be.Free(dYg)
	be.Free(wbuf)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dYw)

	// Down projection.
	dActBase, err := d.groupedBaseT(d.downExpsBase, dYw, d.ffExp, d.n, P)
	if err != nil {
		return nil, nil, err
	}
	dUdown, err := d.gbe.MoEGroupedLoRAMT(d.downB, dYw, d.pairExp, d.n, d.loraRank(), P, d.loraRank(), 1)
	if err != nil {
		be.Free(dActBase)
		return nil, nil, err
	}
	dActLora, err := d.gbe.MoEGroupedLoRAMM(d.downA, dUdown, d.pairExp, d.ffExp, d.loraRank(), P, 1, d.ffExp)
	if err != nil {
		be.Free(dActBase)
		be.Free(dUdown)
		return nil, nil, err
	}
	dActScaled, err := be.Scale(dActLora, d.loraScale)
	be.Free(dActLora)
	if err != nil {
		be.Free(dActBase)
		be.Free(dUdown)
		return nil, nil, err
	}
	dAct, err := be.Binary(compute.BinaryAdd, dActBase, dActScaled)
	be.Free(dActBase)
	be.Free(dActScaled)
	if err != nil {
		be.Free(dUdown)
		return nil, nil, err
	}
	defer be.Free(dAct)
	dAdown, err := d.gbe.MoEGroupedLoRAGrad(d.act, dUdown, d.pairStarts, d.pairCounts, d.nExp, d.ffExp, d.loraRank(), P, 1, d.ffExp)
	if err != nil {
		be.Free(dUdown)
		return nil, nil, err
	}
	dBdown, err := d.gbe.MoEGroupedLoRAGrad(dYw, d.downU, d.pairStarts, d.pairCounts, d.nExp, d.n, d.loraRank(), P, d.loraRank(), 1)
	be.Free(dUdown)
	if err != nil {
		return nil, nil, err
	}
	downAViews, err := d.gradViews(dAdown, d.ffExp*d.loraRank(), []int{d.ffExp, d.loraRank()})
	if err != nil {
		return nil, nil, err
	}
	downBViews, err := d.gradViews(dBdown, d.n*d.loraRank(), []int{d.loraRank(), d.n})
	if err != nil {
		return nil, nil, err
	}

	// Activation grads.
	tmpU, err := be.Binary(compute.BinaryMul, dAct, d.upOut)
	if err != nil {
		return nil, nil, err
	}
	dGatePre, err := be.SiluBack(d.gateOut, tmpU)
	be.Free(tmpU)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dGatePre)
	dUp, err := be.Binary(compute.BinaryMul, dAct, d.gateSilu)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dUp)

	dXg, dAg, dBg, err := d.groupedBackwardLinear(d.gateExpsBase, d.gateA, d.gateB, d.xg, dGatePre, d.gateU, d.n, d.ffExp, P)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXg)
	dXu, dAu, dBu, err := d.groupedBackwardLinear(d.upExpsBase, d.upA, d.upB, d.xg, dUp, d.upU, d.n, d.ffExp, P)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXu)
	gateAViews, err := d.gradViews(dAg, d.n*d.loraRank(), []int{d.n, d.loraRank()})
	if err != nil {
		return nil, nil, err
	}
	gateBViews, err := d.gradViews(dBg, d.ffExp*d.loraRank(), []int{d.loraRank(), d.ffExp})
	if err != nil {
		return nil, nil, err
	}
	upAViews, err := d.gradViews(dAu, d.n*d.loraRank(), []int{d.n, d.loraRank()})
	if err != nil {
		return nil, nil, err
	}
	upBViews, err := d.gradViews(dBu, d.ffExp*d.loraRank(), []int{d.loraRank(), d.ffExp})
	if err != nil {
		return nil, nil, err
	}

	dXe, err := be.Binary(compute.BinaryAdd, dXg, dXu)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXe)
	dXr, err := be.Upload(compute.NewF32(d.n, d.T))
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dXr)
	idx := make([]float32, P)
	for i, t := range d.pairTok {
		idx[i] = float32(t)
	}
	ibuf, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: idx})
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(ibuf)
	wbuf2, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: d.pairW})
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(wbuf2)
	if err := d.mobe.ScatterAddCols(dXr, dXe, wbuf2, ibuf, d.n, P, d.T); err != nil {
		return nil, nil, err
	}
	dX, err := be.Binary(compute.BinaryAdd, dXShared2, dXr)
	if err != nil {
		return nil, nil, err
	}
	defer be.Free(dX)
	out, err := be.Download(dX)
	if err != nil {
		return nil, nil, err
	}
	for e := range d.gateExps {
		grads.GateExps[e] = Qwen4LinearGrad{DA: gateAViews[e], DB: gateBViews[e]}
		grads.UpExps[e] = Qwen4LinearGrad{DA: upAViews[e], DB: upBViews[e]}
		grads.DownExps[e] = Qwen4LinearGrad{DA: downAViews[e], DB: downBViews[e]}
	}
	return out, grads, nil
}
