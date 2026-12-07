package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// DeviceMTPHead is the trailing hyper-connection mixer of the MTP block. It is
// the same grouped-norm / low-rank / sigmoid-gate structure as DeviceHCMix, but
// the down and up projections carry LoRA adapters (nextn.hc_head_down/up).
type DeviceMTPHead struct {
	be   compute.Backend
	hcbe compute.Qwen4HCBackend
	n    int
	hc   int
	t    int

	ones, gamma compute.Buffer
	down, up    devLin

	x, xn, gateRaw, gateSig, gate3, loPre, mixed compute.Buffer
	uDown, uUp                                   compute.Buffer
}

func NewDeviceMTPHead(be compute.Backend, n, hc, T int, normW []float32, down, up *qwen4.Weight, loCfg LoRAConfig, seed uint64) (*DeviceMTPHead, error) {
	b, ok := be.(compute.Qwen4HCBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4HCBackend")
	}
	d := &DeviceMTPHead{be: be, hcbe: b, n: n, hc: hc, t: T}
	var err error
	ones := compute.NewF32(n)
	for i := range ones.F32 {
		ones.F32[i] = 1
	}
	if d.ones, err = be.Upload(ones); err != nil {
		return nil, err
	}
	if d.gamma, err = be.Upload(&compute.Tensor{Dims: []int{hc * n}, F32: append([]float32(nil), normW...)}); err != nil {
		d.Free()
		return nil, err
	}
	if d.down, err = newDevLin(be, down, loCfg, seed+1); err != nil {
		d.Free()
		return nil, err
	}
	if d.up, err = newDevLin(be, up, loCfg, seed+2); err != nil {
		d.Free()
		return nil, err
	}
	return d, nil
}

func (d *DeviceMTPHead) devLins() []*devLin { return []*devLin{&d.down, &d.up} }

func (d *DeviceMTPHead) release() {
	freeBufs(d.be, &d.x, &d.xn, &d.gateRaw, &d.gateSig, &d.gate3, &d.loPre, &d.mixed, &d.uDown, &d.uUp)
}

func (d *DeviceMTPHead) Free() {
	if d == nil || d.be == nil {
		return
	}
	freeBufs(d.be, &d.ones, &d.gamma)
	d.down.Free()
	d.up.Free()
	d.release()
	d.be = nil
}

// Forward runs the final MTP HC mix for x [n,hc,T] and returns [n,T].
func (d *DeviceMTPHead) Forward(x *compute.Tensor) (*compute.Tensor, error) {
	d.release()
	if len(x.F32) != d.n*d.hc*d.t {
		return nil, fmt.Errorf("train: MTP head input %v has %d elems, want %d", x.Dims, len(x.F32), d.n*d.hc*d.t)
	}
	var err error
	if d.x, err = d.be.Upload(x); err != nil {
		return nil, err
	}
	norm, err := d.be.RMSNorm(d.x, d.ones, 1e-6)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(norm)
	if d.xn, err = d.hcbe.StreamGamma(norm, d.gamma, d.n, d.hc, d.t); err != nil {
		return nil, err
	}
	xf, err := d.be.Reshape(d.xn, []int{d.n * d.hc, d.t})
	if err != nil {
		return nil, err
	}
	lo, uDown, err := d.down.forward(xf)
	if err != nil {
		return nil, err
	}
	d.uDown = uDown
	loScaled, err := d.be.Scale(lo, 1/float32(d.hc))
	d.be.Free(lo)
	if err != nil {
		return nil, err
	}
	silu, err := d.be.Unary(compute.UnarySilu, loScaled)
	if err != nil {
		d.be.Free(loScaled)
		return nil, err
	}
	d.loPre = loScaled
	gate, uUp, err := d.up.forward(silu)
	d.be.Free(silu)
	if err != nil {
		return nil, err
	}
	d.uUp = uUp
	d.gateRaw = gate
	if d.gate3, err = d.be.Reshape(gate, []int{d.n, d.hc, d.t}); err != nil {
		return nil, err
	}
	if d.gateSig, err = d.be.Unary(compute.UnarySigmoid, d.gate3); err != nil {
		return nil, err
	}
	gated, err := d.be.Binary(compute.BinaryMul, d.gateSig, d.xn)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(gated)
	if d.mixed, err = d.hcbe.MeanStreams(gated, d.n, d.hc, d.t); err != nil {
		return nil, err
	}
	return d.be.Download(d.mixed)
}

// Backward returns dX plus the down/up adapter gradients.
func (d *DeviceMTPHead) Backward(dMixed *compute.Tensor) (*compute.Tensor, [2]compute.Buffer, [2]compute.Buffer, error) {
	var noGrads [2]compute.Buffer
	if d.xn == nil {
		return nil, noGrads, noGrads, fmt.Errorf("train: MTP head backward without forward")
	}
	dmb, err := d.be.Upload(dMixed)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dmb)
	dGated, err := d.hcbe.MeanStreamsBack(dmb, d.n, d.hc, d.t)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dGated)
	dGate3, err := d.be.Binary(compute.BinaryMul, dGated, d.xn)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dGate3)
	dXnGate, err := d.be.Binary(compute.BinaryMul, dGated, d.gateSig)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dXnGate)
	dGate, err := d.be.Reshape(dGate3, []int{d.n * d.hc, d.t})
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dGatePre, err := d.be.Binary(compute.BinarySigmoidBack, d.gateSig, dGate)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dGatePre)
	dGatePreFlat, err := d.be.Reshape(dGatePre, []int{d.n * d.hc, d.t})
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dLo, dAUp, dBUp, err := d.up.backward(d.loPre, d.uUp, dGatePreFlat)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dLoPre, err := d.be.SiluBack(d.loPre, dLo)
	d.be.Free(dLo)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dLoScaled, err := d.be.Scale(dLoPre, 1/float32(d.hc))
	d.be.Free(dLoPre)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	xf, err := d.be.Reshape(d.xn, []int{d.n * d.hc, d.t})
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dXfDown, dADown, dBDown, err := d.down.backward(xf, d.uDown, dLoScaled)
	d.be.Free(dLoScaled)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dXfDown)
	dXnDown, err := d.be.Reshape(dXfDown, []int{d.n, d.hc, d.t})
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	dXn, err := d.be.Binary(compute.BinaryAdd, dXnGate, dXnDown)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dXn)
	dNorm, err := d.hcbe.StreamGamma(dXn, d.gamma, d.n, d.hc, d.t)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dNorm)
	dX, err := d.be.RMSNormBack(d.x, d.ones, dNorm, 1e-6)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	defer d.be.Free(dX)
	out, err := d.be.Download(dX)
	if err != nil {
		return nil, noGrads, noGrads, err
	}
	return out, [2]compute.Buffer{dADown, dBDown}, [2]compute.Buffer{dAUp, dBUp}, nil
}

type qwen4MTPCtx struct {
	catB, cat2, uEh, prevB, mixerIn compute.Buffer
	attn                            *qwen4AttentionCtx
	y, ffn, x1, x2                  *compute.Tensor
	mixedA, mixedF, injA, injF      *compute.Tensor
}

type qwen4MTPGrads struct {
	Attn     *qwen4AttentionGrads
	MoE      *Qwen4MoEGrads
	Eh       [2]compute.Buffer
	HeadDown [2]compute.Buffer
	HeadUp   [2]compute.Buffer
}

// DeviceQwen4MTP is the trailing MTP decoder block. It consumes the trunk's
// pre-head hyper-connection residual, fuses it with the token embeddings, and
// runs one full-attention MoE block plus the final nextn HC head.
type DeviceQwen4MTP struct {
	be  compute.Backend
	cfg *qwen4.Config
	w   *qwen4.Weights
	t   int

	hcA  *DeviceHCMix
	hcF  *DeviceHCMix
	attn *DeviceQwen4Attention
	moe  *DeviceMoE
	eh   devLin
	head *DeviceMTPHead

	enormF32 []float32
	hnorm    compute.Buffer
}

func NewDeviceQwen4MTP(be compute.Backend, cfg *qwen4.Config, w *qwen4.Weights, T int, loCfg LoRAConfig, seed uint64) (*DeviceQwen4MTP, error) {
	if w.MTP == nil {
		return nil, fmt.Errorf("train: model has no MTP block")
	}
	lw := w.MTP
	d := &DeviceQwen4MTP{be: be, cfg: cfg, w: w, t: T, enormF32: append([]float32(nil), w.MTPEnorm...)}
	var err error
	if d.hcA, err = NewDeviceHCMix(be, cfg.NEmbd, cfg.HC, T, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject); err != nil {
		return nil, err
	}
	if d.hcF, err = NewDeviceHCMix(be, cfg.NEmbd, cfg.HC, T, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject); err != nil {
		d.Free()
		return nil, err
	}
	if d.attn, err = NewDeviceQwen4Attention(be, cfg, lw, cfg.MTPLayer, loCfg, seed+1); err != nil {
		d.Free()
		return nil, err
	}
	if d.moe, err = NewDeviceMoE(be, cfg, lw, T, loCfg, seed+16); err != nil {
		d.Free()
		return nil, err
	}
	if d.eh, err = newDevLin(be, w.MTPEhProj, loCfg, seed+32); err != nil {
		d.Free()
		return nil, err
	}
	if d.head, err = NewDeviceMTPHead(be, cfg.NEmbd, cfg.HC, T, w.MTPHCHeadNorm, w.MTPHCHeadDown, w.MTPHCHeadUp, loCfg, seed+48); err != nil {
		d.Free()
		return nil, err
	}
	if d.hnorm, err = uploadVec(be, w.MTPHnorm); err != nil {
		d.Free()
		return nil, err
	}
	if err := d.assignNames(w, loCfg); err != nil {
		d.Free()
		return nil, err
	}
	return d, nil
}

func (d *DeviceQwen4MTP) devLins() []*devLin {
	var out []*devLin
	a := d.attn
	out = append(out, &a.q, &a.k, &a.v, &a.o)
	if a.hasIndexer {
		out = append(out, &a.indexerQ, &a.indexerK)
	}
	out = append(out, &d.moe.sharedGate, &d.moe.sharedUp, &d.moe.sharedDown)
	for e := range d.moe.gateExps {
		out = append(out, &d.moe.gateExps[e], &d.moe.upExps[e], &d.moe.downExps[e])
	}
	out = append(out, &d.eh)
	out = append(out, d.head.devLins()...)
	return out
}

func (d *DeviceQwen4MTP) assignNames(w *qwen4.Weights, loCfg LoRAConfig) error {
	il := d.cfg.MTPLayer
	names := qwen4TargetWeights(w.MTP, false, loCfg.Targets, il)
	lins := d.devLins()
	if len(lins) != len(names)+3 {
		return fmt.Errorf("train: Qwen4 MTP requires the full LoRA target set: %d names for %d adapters", len(names), len(lins))
	}
	for i := range names {
		lins[i].name = names[i].name
		lins[i].parentName = names[i].parent
		lins[i].parent = names[i].parentW
		lins[i].expert = names[i].expert
		lins[i].expertW = names[i].expertW
	}
	nextn := []struct {
		lin    *devLin
		suffix string
		parent *qwen4.Weight
	}{
		{&d.eh, "nextn.eh_proj", w.MTPEhProj},
		{&d.head.down, "nextn.hc_head_down", w.MTPHCHeadDown},
		{&d.head.up, "nextn.hc_head_up", w.MTPHCHeadUp},
	}
	for _, n := range nextn {
		name := fmt.Sprintf("blk.%d.%s.weight", il, n.suffix)
		n.lin.name = name
		n.lin.parentName = name
		n.lin.parent = n.parent
		n.lin.expert = -1
		n.lin.expertW = false
	}
	return nil
}

// SetHostKV uses a host-resident MTP K/V prefix cache.
func (d *DeviceQwen4MTP) SetHostKV(on bool) {
	if d.attn != nil {
		d.attn.SetHostKV(on)
	}
}

// SetKVQuant selects the MTP K/V cache storage type.
func (d *DeviceQwen4MTP) SetKVQuant(typ quant.Type) {
	if d.attn != nil {
		d.attn.SetKVQuant(typ)
	}
}

// SetChunked enables the persistent KV cache on the MTP attention block.
func (d *DeviceQwen4MTP) SetChunked(on bool) {
	if d.attn != nil {
		d.attn.SetChunked(on)
	}
}

// SetChunkCapacity sizes the MTP KV cache for maxSeq tokens.
func (d *DeviceQwen4MTP) SetChunkCapacity(maxSeq int) error {
	if d.attn == nil {
		return nil
	}
	return d.attn.SetChunkCapacity(maxSeq)
}

// ResetChunk clears the MTP KV cache without freeing it.
func (d *DeviceQwen4MTP) ResetChunk() {
	if d.attn != nil {
		d.attn.ResetChunk()
	}
}

func (d *DeviceQwen4MTP) Free() {
	if d == nil || d.be == nil {
		return
	}
	if d.hcA != nil {
		d.hcA.Free()
	}
	if d.hcF != nil {
		d.hcF.Free()
	}
	if d.attn != nil {
		d.attn.Free()
	}
	if d.moe != nil {
		d.moe.Free()
	}
	d.eh.Free()
	if d.head != nil {
		d.head.Free()
	}
	freeBufs(d.be, &d.hnorm)
	d.be = nil
}

// Release frees the activations retained by a forward pass.
func (d *DeviceQwen4MTP) Release(c *qwen4MTPCtx) {
	if c == nil {
		return
	}
	if d.attn != nil && c.attn != nil {
		d.attn.releaseCtx(c.attn)
	}
	freeBufs(d.be, &c.catB, &c.cat2, &c.uEh, &c.prevB, &c.mixerIn)
	if d.hcA != nil {
		d.hcA.release()
	}
	if d.hcF != nil {
		d.hcF.release()
	}
	if d.moe != nil {
		d.moe.release()
	}
	if d.head != nil {
		d.head.release()
	}
	c.attn = nil
}

// expansion of the first token embedding across the hyper-connection streams.
func (d *DeviceQwen4MTP) firstHidden(token int32) (*compute.Tensor, error) {
	emb, err := d.w.TokenEmbd.GetRows([]int32{token})
	if err != nil {
		return nil, err
	}
	n, hc := d.cfg.NEmbd, d.cfg.HC
	out := compute.NewF32(n, hc, 1)
	for s := 0; s < hc; s++ {
		copy(out.F32[s*n:(s+1)*n], emb.F32)
	}
	return out, nil
}

// Forward runs the MTP block and returns the draft logits [vocab,T].
func (d *DeviceQwen4MTP) Forward(trunkX *compute.Tensor, tokens []int32, positions []int32, outW compute.Buffer) (compute.Buffer, *qwen4MTPCtx, error) {
	cfg := d.cfg
	n, hc, T := cfg.NEmbd, cfg.HC, d.t
	if len(tokens) != T || len(positions) != T {
		return nil, nil, fmt.Errorf("train: MTP expects %d tokens/positions, got %d/%d", T, len(tokens), len(positions))
	}
	if len(trunkX.F32) != n*hc*T {
		return nil, nil, fmt.Errorf("train: MTP trunk residual has %d elems, want %d", len(trunkX.F32), n*hc*T)
	}
	emb, err := d.w.TokenEmbd.GetRows(tokens)
	if err != nil {
		return nil, nil, err
	}
	e := compute.RMSNorm(emb, d.enormF32, cfg.RmsEps)
	prev := compute.NewF32(n, hc, T)
	first, err := d.firstHidden(tokens[0])
	if err != nil {
		return nil, nil, err
	}
	copy(prev.F32[:n*hc], first.F32)
	for t := 1; t < T; t++ {
		copy(prev.F32[t*n*hc:(t+1)*n*hc], trunkX.F32[(t-1)*n*hc:t*n*hc])
	}
	prevB, err := d.be.Upload(prev)
	if err != nil {
		return nil, nil, err
	}
	prevFlat, err := d.be.Reshape(prevB, []int{hc * n, T})
	if err != nil {
		d.be.Free(prevB)
		return nil, nil, err
	}
	hnFlat, err := d.be.RMSNorm(prevFlat, d.hnorm, cfg.RmsEps)
	if err != nil {
		d.be.Free(prevB)
		return nil, nil, err
	}
	hnB, err := d.be.Reshape(hnFlat, []int{n, hc, T})
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(hnFlat)
		return nil, nil, err
	}
	hn, err := d.be.Download(hnB)
	d.be.Free(hnFlat)
	if err != nil {
		d.be.Free(prevB)
		return nil, nil, err
	}
	cat := compute.NewF32(2*n, hc, T)
	width := 2 * n
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			base := s*width + t*width*hc
			copy(cat.F32[base:base+n], e.F32[t*n:(t+1)*n])
			copy(cat.F32[base+n:base+width], hn.F32[s*n+t*n*hc:s*n+t*n*hc+n])
		}
	}
	catB, err := d.be.Upload(cat)
	if err != nil {
		d.be.Free(prevB)
		return nil, nil, err
	}
	cat2, err := d.be.Reshape(catB, []int{2 * n, hc * T})
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, err
	}
	proj2, uEh, err := d.eh.forward(cat2)
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp eh: %w", err)
	}
	curB, err := d.be.Reshape(proj2, []int{n, hc, T})
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		d.be.Free(proj2)
		return nil, nil, err
	}
	cur, err := d.be.Download(curB)
	d.be.Free(proj2)
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, err
	}

	mixedA, injA, err := d.hcA.Forward(cur)
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp hcA: %w", err)
	}
	xb, err := d.be.Upload(mixedA)
	if err != nil {
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, err
	}
	actx, err := d.attn.Forward(xb, positions)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp attn: %w", err)
	}
	y, err := d.be.Download(actx.o)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, err
	}
	x1 := combineHost(cur, y, injA, hc)
	mixedF, injF, err := d.hcF.Forward(x1)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp hcF: %w", err)
	}
	ffn, err := d.moe.Forward(mixedF)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp moe: %w", err)
	}
	x2 := combineHost(x1, ffn, injF, hc)
	final, err := d.head.Forward(x2)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp head: %w", err)
	}
	finalB, err := d.be.Upload(final)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, err
	}
	logits, err := d.be.MatMulWeight(outW, finalB)
	d.be.Free(finalB)
	if err != nil {
		d.be.Free(xb)
		d.be.Free(prevB)
		d.be.Free(catB)
		return nil, nil, fmt.Errorf("mtp out: %w", err)
	}
	ctx := &qwen4MTPCtx{
		catB: catB, cat2: cat2, uEh: uEh, prevB: prevB, mixerIn: xb,
		attn: actx, y: y, ffn: ffn, x1: x1, x2: x2,
		mixedA: mixedA, mixedF: mixedF, injA: injA, injF: injF,
	}
	return logits, ctx, nil
}

// Backward returns the gradient for the trunk pre-head residual plus the MTP
// adapter gradients.
func (d *DeviceQwen4MTP) Backward(ctx *qwen4MTPCtx, dLogits compute.Buffer, positions []int32, outW compute.Buffer) (*compute.Tensor, *qwen4MTPGrads, error) {
	cfg := d.cfg
	n, hc, T := cfg.NEmbd, cfg.HC, len(positions)
	if ctx == nil {
		return nil, nil, fmt.Errorf("train: MTP backward without forward")
	}
	dFinalB, err := d.be.MatMulWeightTranspose(outW, dLogits)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd out: %w", err)
	}
	dFinal, err := d.be.Download(dFinalB)
	d.be.Free(dFinalB)
	if err != nil {
		return nil, nil, err
	}
	dX2, dDown, dUp, err := d.head.Backward(dFinal)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd head: %w", err)
	}
	_, dBlockF, dInjF := combineBackHost(dX2, ctx.ffn, ctx.injF, hc)
	dMixedF, moeGrads, err := d.moe.Backward(dBlockF)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd moe: %w", err)
	}
	dX1F, err := d.hcF.Backward(dMixedF, dInjF)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd hcF: %w", err)
	}
	dX1 := addHost(dX2, dX1F)
	_, dBlockA, dInjA := combineBackHost(dX1, ctx.y, ctx.injA, hc)
	db, err := d.be.Upload(dBlockA)
	if err != nil {
		return nil, nil, err
	}
	attnGrads, err := d.attn.Backward(ctx.attn, db, positions)
	d.be.Free(db)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd attn: %w", err)
	}
	dMixedA, err := d.be.Download(attnGrads.DX)
	d.be.Free(attnGrads.DX)
	if err != nil {
		return nil, nil, err
	}
	dX0A, err := d.hcA.Backward(dMixedA, dInjA)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd hcA: %w", err)
	}
	dCur := addHost(dX1, dX0A)

	dCurB, err := d.be.Upload(dCur)
	if err != nil {
		return nil, nil, err
	}
	dCur2, err := d.be.Reshape(dCurB, []int{n, hc * T})
	if err != nil {
		d.be.Free(dCurB)
		return nil, nil, err
	}
	dCat2, dAEh, dBEh, err := d.eh.backward(ctx.cat2, ctx.uEh, dCur2)
	d.be.Free(dCurB)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd eh: %w", err)
	}
	dCat, err := d.be.Download(dCat2)
	d.be.Free(dCat2)
	if err != nil {
		return nil, nil, err
	}

	// Split the fusion gradient back into e and h, then through the stream norm
	// and the one-token shift. The token embedding is frozen, so only columns
	// 1..T-1 contribute to the trunk residual.
	dHn := compute.NewF32(n, hc, T)
	width := 2 * n
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			base := s*width + t*width*hc
			copy(dHn.F32[s*n+t*n*hc:s*n+t*n*hc+n], dCat.F32[base+n:base+width])
		}
	}
	dHnB, err := d.be.Upload(&compute.Tensor{Dims: []int{hc * n, T}, F32: dHn.F32})
	if err != nil {
		return nil, nil, err
	}
	prevFlat, err := d.be.Reshape(ctx.prevB, []int{hc * n, T})
	if err != nil {
		d.be.Free(dHnB)
		return nil, nil, err
	}
	dPrevB, err := d.be.RMSNormBack(prevFlat, d.hnorm, dHnB, cfg.RmsEps)
	d.be.Free(dHnB)
	if err != nil {
		return nil, nil, fmt.Errorf("mtp bwd hnorm: %w", err)
	}
	dPrev, err := d.be.Download(dPrevB)
	d.be.Free(dPrevB)
	if err != nil {
		return nil, nil, err
	}
	dTrunk := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 1; t < T; t++ {
			copy(dTrunk.F32[s*n+(t-1)*n*hc:s*n+(t-1)*n*hc+n], dPrev.F32[s*n+t*n*hc:s*n+t*n*hc+n])
		}
	}
	grads := &qwen4MTPGrads{
		Attn: attnGrads, MoE: moeGrads,
		Eh: [2]compute.Buffer{dAEh, dBEh}, HeadDown: dDown, HeadUp: dUp,
	}
	return dTrunk, grads, nil
}

// adapterGrads returns the MTP adapter gradients in devLins order.
func (d *DeviceQwen4MTP) adapterGrads(g *qwen4MTPGrads) []adapterGrad {
	var out []adapterGrad
	if g == nil {
		return out
	}
	if g.Attn != nil {
		a := d.attn
		out = append(out,
			adapterGrad{&a.q, g.Attn.DQ[0], g.Attn.DQ[1]},
			adapterGrad{&a.k, g.Attn.DK[0], g.Attn.DK[1]},
			adapterGrad{&a.v, g.Attn.DV[0], g.Attn.DV[1]},
			adapterGrad{&a.o, g.Attn.DO[0], g.Attn.DO[1]},
		)
		if a.hasIndexer {
			// The current QSA path computes indexer Q/K but does not expose
			// their gradients separately; they stay nil until the sparse
			// selector is differentiable.
		}
	}
	if g.MoE != nil {
		out = append(out,
			adapterGrad{&d.moe.sharedGate, g.MoE.SharedGate.DA, g.MoE.SharedGate.DB},
			adapterGrad{&d.moe.sharedUp, g.MoE.SharedUp.DA, g.MoE.SharedUp.DB},
			adapterGrad{&d.moe.sharedDown, g.MoE.SharedDown.DA, g.MoE.SharedDown.DB},
		)
		for e := range g.MoE.GateExps {
			if g.MoE.GateExps[e].DA == nil {
				continue
			}
			out = append(out,
				adapterGrad{&d.moe.gateExps[e], g.MoE.GateExps[e].DA, g.MoE.GateExps[e].DB},
				adapterGrad{&d.moe.upExps[e], g.MoE.UpExps[e].DA, g.MoE.UpExps[e].DB},
				adapterGrad{&d.moe.downExps[e], g.MoE.DownExps[e].DA, g.MoE.DownExps[e].DB},
			)
		}
	}
	out = append(out,
		adapterGrad{&d.eh, g.Eh[0], g.Eh[1]},
		adapterGrad{&d.head.down, g.HeadDown[0], g.HeadDown[1]},
		adapterGrad{&d.head.up, g.HeadUp[0], g.HeadUp[1]},
	)
	return out
}
