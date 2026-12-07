package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// convInputStateBackend is the persistent-history variant of ConvInput.
type convInputStateBackend interface {
	ConvInputState(qkv, hist compute.Buffer, dConv, convDim, T int) (compute.Buffer, error)
}

// DeviceQwen4GDN is the device-resident Qwen4 GatedDeltaNet token mixer. It
// consumes the mixed [n,T] block input and returns only the mixer output; the
// HC combine and MoE are separate blocks.
type DeviceQwen4GDN struct {
	be    compute.Backend
	split compute.Qwen4SplitBackend
	cfg   *qwen4.Config

	ssmNormB, conv1dB, betaAlphaB compute.Buffer
	ssma, ssdt                    []float32

	qkvz, out devLin

	// Chunked prefill state.
	chunked  bool
	state    compute.Buffer
	stateAlt compute.Buffer
	convHist compute.Buffer
	// preConv snapshots the chunk-start conv history for activation replay.
	preConv compute.Buffer
}

// SnapshotState saves the conv history for a chunk replay. The recurrent state
// is snapshotted implicitly by the forward buffer rotation.
func (d *DeviceQwen4GDN) SnapshotState() error {
	if d.convHist == nil {
		return nil
	}
	if d.preConv == nil {
		return fmt.Errorf("train: GDN replay snapshot is not initialised")
	}
	return d.be.Copy(d.preConv, d.convHist)
}

// RestoreState swaps the rotated recurrent buffers back so the replay forward
// sees the chunk-start state, and restores the conv history.
func (d *DeviceQwen4GDN) RestoreState() error {
	if d.stateAlt == nil {
		return nil
	}
	d.state, d.stateAlt = d.stateAlt, d.state
	if d.convHist != nil && d.preConv != nil {
		if err := d.be.Copy(d.convHist, d.preConv); err != nil {
			return err
		}
	}
	return nil
}

func NewDeviceQwen4GDN(be compute.Backend, cfg *qwen4.Config, lw *qwen4.LayerWeights, loCfg LoRAConfig, seed uint64) (*DeviceQwen4GDN, error) {
	if lw.AttnQKVGate == nil {
		return nil, fmt.Errorf("train: layer is not linear attention")
	}
	sb, ok := be.(compute.Qwen4SplitBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4SplitBackend")
	}
	d := &DeviceQwen4GDN{be: be, split: sb, cfg: cfg, ssma: lw.SSMA, ssdt: lw.SSMDt}
	var err error
	if d.ssmNormB, err = uploadVec(be, lw.SSMNorm); err != nil {
		return nil, err
	}
	if d.conv1dB, err = be.Upload(lw.SSMConv1d); err != nil {
		return nil, err
	}
	if d.betaAlphaB, err = be.UploadWeight(lw.SSMBetaAlpha.Typ, lw.SSMBetaAlpha.Raw, lw.SSMBetaAlpha.Dims); err != nil {
		return nil, err
	}
	if d.qkvz, err = newDevLin(be, lw.AttnQKVGate, loCfg, seed+1); err != nil {
		return nil, err
	}
	if d.out, err = newDevLin(be, lw.SSMOut, loCfg, seed+2); err != nil {
		return nil, err
	}
	return d, nil
}

type qwen4GDNCtx struct {
	x, qkvz, qkv, z, ba, betaRaw, alpha, beta, pre, sigPre, sp, gate, betaT compute.Buffer
	convIn, convRaw, convOut, qPre, kPre, v, q, k, q48, k48, out            compute.Buffer
	norm, zr, sigZ, gated, flat, y                                          compute.Buffer
	uQKV, uOut, dtB, aB, zeroState, newState                                compute.Buffer
}

type qwen4GDNGrads struct {
	DX         compute.Buffer
	DQKV, DOUT [2]compute.Buffer
}

// SetChunked enables persistent GDN state for chunked prefill.
func (d *DeviceQwen4GDN) SetChunked(on bool) { d.chunked = on }

// ResetChunk clears the recurrent state and conv history in place. Buffers are
// kept allocated so they never come from the scratch arena.
func (d *DeviceQwen4GDN) ResetChunk() {
	headVDim := d.cfg.HeadVDim()
	nV := d.cfg.DtRank
	if d.state != nil {
		if z, err := uploadZeros(d.be, headVDim, headVDim, nV); err == nil {
			_ = d.be.Copy(d.state, z)
			d.be.Free(z)
		}
	}
	if d.stateAlt != nil {
		if z, err := uploadZeros(d.be, headVDim, headVDim, nV); err == nil {
			_ = d.be.Copy(d.stateAlt, z)
			d.be.Free(z)
		}
	}
	if d.convHist != nil {
		if z, err := uploadZeros(d.be, d.cfg.DConv-1, d.cfg.ConvDim()); err == nil {
			_ = d.be.Copy(d.convHist, z)
			d.be.Free(z)
		}
	}
}

func (d *DeviceQwen4GDN) ensureChunkState() error {
	headVDim := d.cfg.HeadVDim()
	nV := d.cfg.DtRank
	if d.state == nil {
		s, err := uploadZeros(d.be, headVDim, headVDim, nV)
		if err != nil {
			return err
		}
		d.state = s
	}
	if d.stateAlt == nil {
		s, err := uploadZeros(d.be, headVDim, headVDim, nV)
		if err != nil {
			return err
		}
		d.stateAlt = s
	}
	if d.convHist == nil && d.cfg.DConv > 1 {
		h, err := uploadZeros(d.be, d.cfg.DConv-1, d.cfg.ConvDim())
		if err != nil {
			return err
		}
		d.convHist = h
	}
	if d.convHist != nil && d.preConv == nil {
		h, err := uploadZeros(d.be, d.convHist.Dims()...)
		if err != nil {
			return err
		}
		d.preConv = h
	}
	return nil
}

func (d *DeviceQwen4GDN) Forward(x compute.Buffer, positions []int32) (*qwen4GDNCtx, error) {
	be := d.be
	cfg := d.cfg
	T := x.Dims()[1]
	headVDim := cfg.HeadVDim()
	nV := cfg.DtRank
	nK := cfg.GroupCount
	headKDim := cfg.DState
	keyDim := cfg.KeyDim()
	convDim := cfg.ConvDim()
	ctx := &qwen4GDNCtx{x: x}
	var err error
	if ctx.dtB, err = constVec(be, d.ssdt, T); err != nil {
		return nil, err
	}
	if ctx.aB, err = constVec(be, d.ssma, T); err != nil {
		return nil, err
	}
	if d.chunked {
		if err := d.ensureChunkState(); err != nil {
			return nil, err
		}
		ctx.zeroState = d.state
	} else if ctx.zeroState, err = uploadZeros(be, headVDim, headVDim, nV); err != nil {
		return nil, err
	}
	if ctx.qkvz, ctx.uQKV, err = d.qkvz.forward(x); err != nil {
		return nil, err
	}
	if ctx.qkv, ctx.z, err = d.split.SplitMergedRows(ctx.qkvz, convDim, cfg.ValueDim(), T); err != nil {
		return nil, err
	}
	if ctx.ba, err = be.MatMulWeight(d.betaAlphaB, x); err != nil {
		return nil, err
	}
	if ctx.betaRaw, ctx.alpha, err = d.split.SplitMergedRows(ctx.ba, nV, nV, T); err != nil {
		return nil, err
	}
	if ctx.beta, err = be.Unary(compute.UnarySigmoid, ctx.betaRaw); err != nil {
		return nil, err
	}
	if ctx.pre, err = be.Binary(compute.BinaryAdd, ctx.alpha, ctx.dtB); err != nil {
		return nil, err
	}
	if ctx.sigPre, err = be.Unary(compute.UnarySigmoid, ctx.pre); err != nil {
		return nil, err
	}
	if ctx.sp, err = be.Unary(compute.UnarySoftplus, ctx.pre); err != nil {
		return nil, err
	}
	gateFlat, err := be.Binary(compute.BinaryMul, ctx.sp, ctx.aB)
	if err != nil {
		return nil, err
	}
	if ctx.gate, err = be.Reshape(gateFlat, []int{1, nV, T}); err != nil {
		return nil, err
	}
	if ctx.betaT, err = be.Reshape(ctx.beta, []int{1, nV, T}); err != nil {
		return nil, err
	}
	if d.chunked && cfg.DConv > 1 {
		cb, ok := be.(convInputStateBackend)
		if !ok {
			return nil, fmt.Errorf("train: backend lacks ConvInputState")
		}
		if ctx.convIn, err = cb.ConvInputState(ctx.qkv, d.convHist, cfg.DConv, convDim, T); err != nil {
			return nil, err
		}
	} else if ctx.convIn, err = be.ConvInput(ctx.qkv, cfg.DConv, convDim, T); err != nil {
		return nil, err
	}
	if ctx.convRaw, err = be.SSMConv(ctx.convIn, d.conv1dB); err != nil {
		return nil, err
	}
	if ctx.convOut, err = be.Unary(compute.UnarySilu, ctx.convRaw); err != nil {
		return nil, err
	}
	if ctx.qPre, err = be.GatherHeads(ctx.convOut, 0, headKDim, nK, T, convDim); err != nil {
		return nil, err
	}
	if ctx.kPre, err = be.GatherHeads(ctx.convOut, keyDim, headKDim, nK, T, convDim); err != nil {
		return nil, err
	}
	if ctx.v, err = be.GatherHeads(ctx.convOut, 2*keyDim, headVDim, nV, T, convDim); err != nil {
		return nil, err
	}
	if ctx.q, err = be.L2Norm(ctx.qPre, 1e-6); err != nil {
		return nil, err
	}
	if ctx.k, err = be.L2Norm(ctx.kPre, 1e-6); err != nil {
		return nil, err
	}
	if ctx.q48, err = be.RepeatHeads(ctx.q, headKDim, nK, nV, T); err != nil {
		return nil, err
	}
	if ctx.k48, err = be.RepeatHeads(ctx.k, headKDim, nK, nV, T); err != nil {
		return nil, err
	}
	ctx.out, ctx.newState, err = be.GatedDeltaNet(ctx.q48, ctx.k48, ctx.v, ctx.gate, ctx.betaT, ctx.zeroState)
	if err != nil {
		return nil, err
	}
	if d.chunked {
		if d.stateAlt == nil {
			return nil, fmt.Errorf("train: GDN chunk state is not initialised")
		}
		if err := be.Copy(d.stateAlt, ctx.newState); err != nil {
			return nil, err
		}
		be.Free(ctx.newState)
		ctx.newState = nil
		d.state, d.stateAlt = d.stateAlt, d.state
	}
	if ctx.norm, err = be.RMSNorm(ctx.out, d.ssmNormB, cfg.RmsEps); err != nil {
		return nil, err
	}
	if ctx.zr, err = be.Reshape(ctx.z, []int{headVDim, nV, T}); err != nil {
		return nil, err
	}
	if ctx.sigZ, err = be.Unary(compute.UnarySigmoid, ctx.zr); err != nil {
		return nil, err
	}
	if ctx.gated, err = be.Binary(compute.BinaryMul, ctx.norm, ctx.sigZ); err != nil {
		return nil, err
	}
	if ctx.flat, err = be.Reshape(ctx.gated, []int{cfg.ValueDim(), T}); err != nil {
		return nil, err
	}
	if ctx.y, ctx.uOut, err = d.out.forward(ctx.flat); err != nil {
		return nil, err
	}
	return ctx, nil
}

func (d *DeviceQwen4GDN) Backward(ctx *qwen4GDNCtx, dY compute.Buffer) (*qwen4GDNGrads, error) {
	be := d.be
	cfg := d.cfg
	T := dY.Dims()[1]
	headVDim := cfg.HeadVDim()
	nV := cfg.DtRank
	nK := cfg.GroupCount
	headKDim := cfg.DState
	keyDim := cfg.KeyDim()
	convDim := cfg.ConvDim()
	g := &qwen4GDNGrads{}
	var err error
	var dA, dB compute.Buffer
	dFlat, dA, dB, err := d.out.backward(ctx.flat, ctx.uOut, dY)
	if err != nil {
		return nil, err
	}
	g.DOUT = [2]compute.Buffer{dA, dB}
	dGated, err := be.Reshape(dFlat, []int{headVDim, nV, T})
	if err != nil {
		return nil, err
	}
	dNorm, err := be.Binary(compute.BinaryMul, dGated, ctx.sigZ)
	if err != nil {
		return nil, err
	}
	dSigZ, err := be.Binary(compute.BinaryMul, dGated, ctx.norm)
	if err != nil {
		return nil, err
	}
	dZpre, err := be.Binary(compute.BinarySigmoidBack, ctx.sigZ, dSigZ)
	if err != nil {
		return nil, err
	}
	dZ, err := be.Reshape(dZpre, []int{cfg.ValueDim(), T})
	if err != nil {
		return nil, err
	}
	dOut, err := be.RMSNormBack(ctx.out, d.ssmNormB, dNorm, cfg.RmsEps)
	if err != nil {
		return nil, err
	}
	zerosNew, err := uploadZeros(be, headVDim, headVDim, nV)
	if err != nil {
		return nil, err
	}
	defer be.Free(zerosNew)
	var dQ48, dK48, dV, dGate, dBeta, dState compute.Buffer
	if cb, ok := be.(chunkedGDNBackend); ok {
		dQ48, dK48, dV, dGate, dBeta, dState, err = cb.GatedDeltaNetChunkedBackward(
			ctx.q48, ctx.k48, ctx.v, ctx.gate, ctx.betaT, ctx.zeroState, dOut, zerosNew, deviceGDNChunk)
	} else {
		dQ48, dK48, dV, dGate, dBeta, dState, err = be.GatedDeltaNetBackward(
			ctx.q48, ctx.k48, ctx.v, ctx.gate, ctx.betaT, ctx.zeroState, dOut, zerosNew)
	}
	be.Free(dState)
	if err != nil {
		return nil, err
	}
	dGate2, err := be.Reshape(dGate, []int{nV, T})
	if err != nil {
		return nil, err
	}
	dPreA, err := be.Binary(compute.BinaryMul, dGate2, ctx.aB)
	if err != nil {
		return nil, err
	}
	dPre, err := be.Binary(compute.BinaryMul, dPreA, ctx.sigPre)
	if err != nil {
		return nil, err
	}
	dAlpha := dPre
	dBeta2, err := be.Reshape(dBeta, []int{nV, T})
	if err != nil {
		return nil, err
	}
	dBetaPre, err := be.Binary(compute.BinarySigmoidBack, ctx.beta, dBeta2)
	if err != nil {
		return nil, err
	}
	dBA, err := d.split.SplitMergedRowsBack(dBetaPre, dAlpha, nV, nV, T)
	if err != nil {
		return nil, err
	}
	dHBA, err := be.MatMulWeightTranspose(d.betaAlphaB, dBA)
	if err != nil {
		return nil, err
	}
	dQ, err := be.RepeatHeadsBack(dQ48, headKDim, nK, nV, T)
	if err != nil {
		return nil, err
	}
	dK, err := be.RepeatHeadsBack(dK48, headKDim, nK, nV, T)
	if err != nil {
		return nil, err
	}
	dQpre, err := be.L2NormBack(ctx.qPre, dQ, 1e-6)
	if err != nil {
		return nil, err
	}
	dKpre, err := be.L2NormBack(ctx.kPre, dK, 1e-6)
	if err != nil {
		return nil, err
	}
	dCOq, err := be.GatherHeadsBack(dQpre, 0, headKDim, nK, T, convDim)
	if err != nil {
		return nil, err
	}
	dCOk, err := be.GatherHeadsBack(dKpre, keyDim, headKDim, nK, T, convDim)
	if err != nil {
		return nil, err
	}
	dCOv, err := be.GatherHeadsBack(dV, 2*keyDim, headVDim, nV, T, convDim)
	if err != nil {
		return nil, err
	}
	dCO, err := be.Binary(compute.BinaryAdd, dCOq, dCOk)
	if err != nil {
		return nil, err
	}
	if dCO, err = be.Binary(compute.BinaryAdd, dCO, dCOv); err != nil {
		return nil, err
	}
	dRaw, err := be.SiluBack(ctx.convRaw, dCO)
	if err != nil {
		return nil, err
	}
	dConvIn, _, err := be.SSMConvBack(ctx.convIn, d.conv1dB, dRaw)
	if err != nil {
		return nil, err
	}
	dQKV, err := be.ConvInputBack(dConvIn, cfg.DConv, convDim, T)
	if err != nil {
		return nil, err
	}
	dQKVZ, err := d.split.SplitMergedRowsBack(dQKV, dZ, convDim, cfg.ValueDim(), T)
	if err != nil {
		return nil, err
	}
	dX, dA, dB, err := d.qkvz.backward(ctx.x, ctx.uQKV, dQKVZ)
	if err != nil {
		return nil, err
	}
	g.DQKV = [2]compute.Buffer{dA, dB}
	if g.DX, err = be.Binary(compute.BinaryAdd, dX, dHBA); err != nil {
		return nil, err
	}
	return g, nil
}

// releaseCtx frees the device buffers retained by a forward context and clears
// the pointers so a recompute cannot double-free them.
func (d *DeviceQwen4GDN) releaseCtx(c *qwen4GDNCtx) {
	if c == nil {
		return
	}
	if d.chunked {
		// zeroState alternates with d.state and is owned by the layer.
		c.zeroState, c.newState = nil, nil
	}
	freeBufs(d.be, &c.qkvz, &c.qkv, &c.z, &c.ba, &c.betaRaw, &c.alpha, &c.beta,
		&c.pre, &c.sigPre, &c.sp, &c.gate, &c.betaT, &c.convIn, &c.convRaw,
		&c.convOut, &c.qPre, &c.kPre, &c.v, &c.q, &c.k, &c.q48, &c.k48,
		&c.out, &c.norm, &c.zr, &c.sigZ, &c.gated, &c.flat, &c.y,
		&c.uQKV, &c.uOut, &c.dtB, &c.aB, &c.zeroState, &c.newState)
}

// Free releases the GDN weights and adapters.
func (d *DeviceQwen4GDN) Free() {
	if d == nil || d.be == nil {
		return
	}
	freeBufs(d.be, &d.ssmNormB, &d.conv1dB, &d.betaAlphaB)
	freeBufs(d.be, &d.state, &d.stateAlt, &d.convHist)
	freeBufs(d.be, &d.preConv)
	d.qkvz.Free()
	d.out.Free()
	d.be = nil
}
