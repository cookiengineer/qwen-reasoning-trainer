package train

import (
	"fmt"
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// DeviceQwen4Attention is the device-resident Qwen4 full-attention token mixer.
// It expects the already-mixed [n,T] block input from the HC mixer and returns
// only the attention output; the residual/HC combine and MoE are separate
// device blocks.
type DeviceQwen4Attention struct {
	be    compute.Backend
	cfg   *qwen4.Config
	scale float32
	theta float64
	nrot  int

	qNormB, kNormB               compute.Buffer
	indexerQNormB, indexerKNormB compute.Buffer
	q, k, v, o                   devLin
	indexerQ, indexerK           devLin
	hasIndexer                   bool
	hasQSA                       bool
	qsaEnabled                   bool
	qsa                          *devQSAState
	qsaSeqLen                    int
	il                           int
	lw                           *qwen4.LayerWeights
}

func NewDeviceQwen4Attention(be compute.Backend, cfg *qwen4.Config, lw *qwen4.LayerWeights, il int, loCfg LoRAConfig, seed uint64) (*DeviceQwen4Attention, error) {
	if lw.AttnQ == nil {
		return nil, fmt.Errorf("train: layer is not full attention")
	}
	d := &DeviceQwen4Attention{be: be, cfg: cfg, il: il, lw: lw, scale: float32(1 / math.Sqrt(float64(cfg.HeadDim))), theta: cfg.RopeTheta, nrot: cfg.NRot}
	var err error
	if d.qNormB, err = uploadVec(be, lw.AttnQNorm); err != nil {
		return nil, err
	}
	if d.kNormB, err = uploadVec(be, lw.AttnKNorm); err != nil {
		return nil, err
	}
	for _, e := range []struct {
		dst  *devLin
		w    *qwen4.Weight
		seed uint64
	}{
		{&d.q, lw.AttnQ, seed + 1}, {&d.k, lw.AttnK, seed + 2},
		{&d.v, lw.AttnV, seed + 3}, {&d.o, lw.AttnOutput, seed + 4},
	} {
		if *e.dst, err = newDevLin(be, e.w, loCfg, e.seed); err != nil {
			return nil, err
		}
	}
	if lw.IndexerQProj != nil && lw.IndexerKProj != nil {
		d.hasIndexer = true
		d.hasQSA = true
		d.qsaEnabled = true
		if d.indexerQ, err = newDevLin(be, lw.IndexerQProj, loCfg, seed+5); err != nil {
			return nil, err
		}
		if d.indexerK, err = newDevLin(be, lw.IndexerKProj, loCfg, seed+6); err != nil {
			return nil, err
		}
		if d.indexerQNormB, err = uploadVec(be, lw.IndexerQNorm); err != nil {
			d.Free()
			return nil, err
		}
		if d.indexerKNormB, err = uploadVec(be, lw.IndexerKNorm); err != nil {
			d.Free()
			return nil, err
		}
	}
	return d, nil
}

type qwen4AttentionCtx struct {
	x, qg, qPre, kPre, vn, gateSig, qR, kR, attn0, attn, attnFlat, o compute.Buffer
	uQ, uK, uV, uO                                                   compute.Buffer
	qsaSel                                                           [][]int32
	qsaSelIdx, qsaSelOff, qsaKSel, qsaVSel                           compute.Buffer
	qsaTotal, qsaMaxSel                                              int
	qsaDevice                                                        bool
}

type qwen4AttentionGrads struct {
	DX             compute.Buffer
	DQ, DK, DV, DO [2]compute.Buffer
}

func (d *DeviceQwen4Attention) Forward(x compute.Buffer, positions []int32) (*qwen4AttentionCtx, error) {
	be := d.be
	cfg := d.cfg
	hd := cfg.HeadDim
	T := x.Dims()[1]
	ctx := &qwen4AttentionCtx{x: x}
	var err error
	if ctx.qg, ctx.uQ, err = d.q.forward(x); err != nil {
		return nil, err
	}
	qSplit, gate, err := be.SplitQG(ctx.qg, hd, cfg.NHead, T)
	if err != nil {
		return nil, err
	}
	if ctx.gateSig, err = be.Unary(compute.UnarySigmoid, gate); err != nil {
		return nil, err
	}
	ctx.qPre = qSplit
	var kBuf, vBuf compute.Buffer
	if kBuf, ctx.uK, err = d.k.forward(x); err != nil {
		return nil, err
	}
	if vBuf, ctx.uV, err = d.v.forward(x); err != nil {
		return nil, err
	}
	if ctx.kPre, err = be.Reshape(kBuf, []int{hd, cfg.NHeadKV, T}); err != nil {
		return nil, err
	}
	if ctx.vn, err = be.Reshape(vBuf, []int{hd, cfg.NHeadKV, T}); err != nil {
		return nil, err
	}
	qN, err := be.RMSNorm(ctx.qPre, d.qNormB, cfg.RmsEps)
	if err != nil {
		return nil, err
	}
	kN, err := be.RMSNorm(ctx.kPre, d.kNormB, cfg.RmsEps)
	if err != nil {
		return nil, err
	}
	if ctx.qR, err = be.RoPE(qN, positions, d.theta, d.nrot); err != nil {
		return nil, err
	}
	if ctx.kR, err = be.RoPE(kN, positions, d.theta, d.nrot); err != nil {
		return nil, err
	}
	useQSA := d.qsaEnabled && d.hasQSA && len(positions) > cfg.IndexerTopK+cfg.CompressRatio(d.il)-1
	if useQSA {
		ctx.attn0, ctx.qsaSel, err = d.qsaForward(ctx, positions)
	} else {
		ctx.attn0, err = be.Attention(ctx.qR, ctx.kR, ctx.vn, cfg.NHead, cfg.NHeadKV, d.scale, true)
	}
	if err != nil {
		return nil, err
	}
	if ctx.attn, err = be.Binary(compute.BinaryMul, ctx.attn0, ctx.gateSig); err != nil {
		return nil, err
	}
	if ctx.attnFlat, err = be.Reshape(ctx.attn, []int{cfg.NHead * hd, T}); err != nil {
		return nil, err
	}
	if ctx.o, ctx.uO, err = d.o.forward(ctx.attnFlat); err != nil {
		return nil, err
	}
	return ctx, nil
}

func (d *DeviceQwen4Attention) Backward(ctx *qwen4AttentionCtx, dY compute.Buffer, positions []int32) (*qwen4AttentionGrads, error) {
	be := d.be
	cfg := d.cfg
	hd := cfg.HeadDim
	T := dY.Dims()[1]
	g := &qwen4AttentionGrads{}
	var err error
	var dA, dB compute.Buffer
	var dAttnFlat compute.Buffer
	if dAttnFlat, dA, dB, err = d.o.backward(ctx.attnFlat, ctx.uO, dY); err != nil {
		return nil, err
	}
	g.DO = [2]compute.Buffer{dA, dB}
	dAttn, err := be.Reshape(dAttnFlat, []int{hd, cfg.NHead, T})
	if err != nil {
		return nil, err
	}
	dAttn0, err := be.Binary(compute.BinaryMul, dAttn, ctx.gateSig)
	if err != nil {
		return nil, err
	}
	dGateSig, err := be.Binary(compute.BinaryMul, dAttn, ctx.attn0)
	if err != nil {
		return nil, err
	}
	dGatePre, err := be.Binary(compute.BinarySigmoidBack, ctx.gateSig, dGateSig)
	if err != nil {
		return nil, err
	}
	var dQR, dKR, dV compute.Buffer
	if ctx.qsaSel != nil {
		dQR, dKR, dV, err = d.qsaBackward(ctx, dAttn0)
	} else {
		dQR, dKR, dV, err = be.AttentionBackward(ctx.qR, ctx.kR, ctx.vn, dAttn0, cfg.NHead, cfg.NHeadKV, d.scale, true)
	}
	if err != nil {
		return nil, err
	}
	neg := make([]int32, len(positions))
	for i, p := range positions {
		neg[i] = -p
	}
	dQN, err := be.RoPE(dQR, neg, d.theta, d.nrot)
	if err != nil {
		return nil, err
	}
	dKN, err := be.RoPE(dKR, neg, d.theta, d.nrot)
	if err != nil {
		return nil, err
	}
	dQpre, err := be.RMSNormBack(ctx.qPre, d.qNormB, dQN, cfg.RmsEps)
	if err != nil {
		return nil, err
	}
	dKpre, err := be.RMSNormBack(ctx.kPre, d.kNormB, dKN, cfg.RmsEps)
	if err != nil {
		return nil, err
	}
	dQG, err := be.SplitQGBack(dQpre, dGatePre)
	if err != nil {
		return nil, err
	}
	dKflat, err := be.Reshape(dKpre, []int{cfg.NHeadKV * hd, T})
	if err != nil {
		return nil, err
	}
	dVflat, err := be.Reshape(dV, []int{cfg.NHeadKV * hd, T})
	if err != nil {
		return nil, err
	}
	var dXq, dXk, dXv compute.Buffer
	if dXq, dA, dB, err = d.q.backward(ctx.x, ctx.uQ, dQG); err != nil {
		return nil, err
	}
	g.DQ = [2]compute.Buffer{dA, dB}
	if dXk, dA, dB, err = d.k.backward(ctx.x, ctx.uK, dKflat); err != nil {
		return nil, err
	}
	g.DK = [2]compute.Buffer{dA, dB}
	if dXv, dA, dB, err = d.v.backward(ctx.x, ctx.uV, dVflat); err != nil {
		return nil, err
	}
	g.DV = [2]compute.Buffer{dA, dB}
	dX, err := be.Binary(compute.BinaryAdd, dXq, dXk)
	if err != nil {
		return nil, err
	}
	if g.DX, err = be.Binary(compute.BinaryAdd, dX, dXv); err != nil {
		return nil, err
	}
	return g, nil
}

// releaseCtx frees the device buffers retained by a forward context and clears
// the pointers so a recompute cannot double-free them.
func (d *DeviceQwen4Attention) releaseCtx(c *qwen4AttentionCtx) {
	if c == nil {
		return
	}
	freeBufs(d.be, &c.qg, &c.uQ, &c.qPre, &c.kPre, &c.vn, &c.gateSig,
		&c.qR, &c.kR, &c.attn0, &c.attn, &c.attnFlat, &c.o, &c.uK, &c.uV, &c.uO)
	freeBufs(d.be, &c.qsaSelIdx, &c.qsaSelOff, &c.qsaKSel, &c.qsaVSel)
}

// Free releases the attention weights and adapters.
func (d *DeviceQwen4Attention) Free() {
	if d == nil || d.be == nil {
		return
	}
	freeBufs(d.be, &d.qNormB, &d.kNormB, &d.indexerQNormB, &d.indexerKNormB)
	d.q.Free()
	d.k.Free()
	d.v.Free()
	d.o.Free()
	if d.hasIndexer {
		d.indexerQ.Free()
		d.indexerK.Free()
	}
	d.qsa.release(d.be)
	d.be = nil
}
