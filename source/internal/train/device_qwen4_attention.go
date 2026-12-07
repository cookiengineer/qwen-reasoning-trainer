package train

import (
	"fmt"
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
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
	qsaMaxSeq                    int
	il                           int
	lw                           *qwen4.LayerWeights

	// Optional persistent KV cache for chunked prefill/inference.
	chunked        bool
	replay         bool
	kvHost         bool
	kvQuant        quant.Type
	kvCap, kvLen   int
	kCache, vCache compute.Buffer
	kHost, vHost   hostKV

	// Host Q8 staging: the dense prefix or the per-chunk selected union is
	// uploaded here, then read by the Q8 attention kernels.
	kStage, vStage               compute.Buffer
	stageSlots                   int
	stageScratchK, stageScratchV []byte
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

// SetChunked enables the persistent KV cache used for chunked prefill.
func (d *DeviceQwen4Attention) SetChunked(on bool) {
	d.chunked = on
}

// SetHostKV selects a host-resident prefix cache. QWEN4_KV_Q8=1 makes it a
// Q8_0 cache; otherwise it stores float32 values.
func (d *DeviceQwen4Attention) SetHostKV(on bool) {
	if d.kvHost == on {
		return
	}
	d.kvHost = on
	d.kvLen = 0
	d.kHost.clear()
	d.vHost.clear()
	d.freeStage()
	if on {
		freeBufs(d.be, &d.kCache, &d.vCache)
		d.kvCap = 0
	}
}

// SetKVQuant selects the device KV cache storage type. Q8_0 requires a
// backend with quantized KV support and a headDim multiple of 64.
func (d *DeviceQwen4Attention) SetKVQuant(typ quant.Type) {
	if d.kvQuant == typ {
		return
	}
	d.kvQuant = typ
	d.kvCap, d.kvLen = 0, 0
	freeBufs(d.be, &d.kCache, &d.vCache)
	d.freeStage()
}

// SetChunkCapacity allocates the persistent KV cache for maxSeq tokens.
func (d *DeviceQwen4Attention) SetChunkCapacity(maxSeq int) error {
	if maxSeq <= 0 {
		return fmt.Errorf("train: invalid chunk capacity %d", maxSeq)
	}
	if d.kvHost {
		if maxSeq > d.qsaMaxSeq {
			d.qsaMaxSeq = maxSeq
		}
		d.kvCap = maxSeq
		if err := d.kHost.init(d.cfg.HeadDim, d.cfg.NHeadKV, maxSeq, d.kvQuant); err != nil {
			return err
		}
		if err := d.vHost.init(d.cfg.HeadDim, d.cfg.NHeadKV, maxSeq, d.kvQuant); err != nil {
			return err
		}
		return nil
	}
	if d.kvQuant != quant.TypeF32 && d.kvQuant != quant.TypeQ8_0 {
		return fmt.Errorf("train: unsupported KV cache type %s", d.kvQuant)
	}
	if d.kCache != nil && d.kvCap >= maxSeq {
		if maxSeq > d.qsaMaxSeq {
			d.qsaMaxSeq = maxSeq
		}
		return nil
	}
	if err := d.resizeKVCache(maxSeq); err != nil {
		return err
	}
	d.ResetChunk()
	return nil
}

// ResetChunk clears the prefix without releasing the cache/state buffers.
func (d *DeviceQwen4Attention) ResetChunk() {
	d.kvLen = 0
	if d.qsa != nil {
		d.qsa.nGroups = 0
		d.qsa.rawCount = 0
		d.qsa.groupPos = 0
	}
}

func (d *DeviceQwen4Attention) resizeKVCache(maxSeq int) error {
	cfg := d.cfg
	hd, nKV := cfg.HeadDim, cfg.NHeadKV
	kvbe, ok := d.be.(compute.Qwen4KVBackend)
	if !ok {
		return fmt.Errorf("train: backend lacks Qwen4KVBackend")
	}
	kNew, err := kvbe.AllocKV(hd, nKV, maxSeq, d.kvQuant)
	if err != nil {
		return err
	}
	vNew, err := kvbe.AllocKV(hd, nKV, maxSeq, d.kvQuant)
	if err != nil {
		d.be.Free(kNew)
		return err
	}
	if d.kvLen > 0 && d.kCache != nil {
		if d.kvQuant == quant.TypeQ8_0 {
			per := (hd / 32) * 34
			n := d.kvLen * nKV * per
			rawK, err := kvbe.ReadKV(d.kCache, 0, n)
			if err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
			rawV, err := kvbe.ReadKV(d.vCache, 0, n)
			if err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
			if err := kvbe.WriteKV(kNew, 0, rawK); err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
			if err := kvbe.WriteKV(vNew, 0, rawV); err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
		} else {
			if err := kvbe.KVAppend(kNew, d.kCache, hd, nKV, 0, d.kvLen); err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
			if err := kvbe.KVAppend(vNew, d.vCache, hd, nKV, 0, d.kvLen); err != nil {
				d.be.Free(kNew)
				d.be.Free(vNew)
				return err
			}
		}
	}
	freeBufs(d.be, &d.kCache, &d.vCache)
	d.kCache, d.vCache = kNew, vNew
	d.kvCap = maxSeq
	if maxSeq > d.qsaMaxSeq {
		d.qsaMaxSeq = maxSeq
	}
	return nil
}

func (d *DeviceQwen4Attention) ensureKVCap(n int) error {
	if d.kCache != nil && d.kvCap >= n {
		return nil
	}
	cap := n
	if cap < 2*d.kvCap {
		cap = 2 * d.kvCap
	}
	if cap < 16 {
		cap = 16
	}
	return d.resizeKVCache(cap)
}

func (d *DeviceQwen4Attention) releaseKV() {
	freeBufs(d.be, &d.kCache, &d.vCache)
	d.kHost.clear()
	d.vHost.clear()
	d.freeStage()
	d.kvCap, d.kvLen = 0, 0
}

func (d *DeviceQwen4Attention) freeStage() {
	freeBufs(d.be, &d.kStage, &d.vStage)
	d.stageSlots = 0
	d.stageScratchK = nil
	d.stageScratchV = nil
}

// prepareStage allocates the host-Q8 device staging buffer before the chunk
// allocation scope is active. It sizes the buffer for the larger of the dense
// prefix and the worst-case per-chunk selected union.
func (d *DeviceQwen4Attention) prepareStage(cfg *qwen4.Config, graphT int) error {
	if !d.kvHost || d.kvQuant != quant.TypeQ8_0 {
		return nil
	}
	slots := graphT
	if r := cfg.CompressRatio(d.il); r > 0 {
		block := qwen4.QSABlockSize()
		if block < 1 {
			block = 1
		}
		nBlocks := (graphT + block - 1) / block
		budget := cfg.IndexerTopK / r
		if budget <= 0 {
			budget = 1
		}
		if s := nBlocks * (budget*r + r); s > slots {
			slots = s
		}
	}
	if slots <= 0 {
		return nil
	}
	return d.ensureStage(slots)
}

// ensureStage allocates a Q8 device staging buffer large enough for the dense
// prefix or the selected per-chunk union. It is sized by slots, never by the
// full sequence, so host mode keeps the device footprint small.
func (d *DeviceQwen4Attention) ensureStage(slots int) error {
	if slots <= 0 {
		return fmt.Errorf("train: invalid Q8 stage size %d", slots)
	}
	if d.kStage != nil && d.stageSlots >= slots {
		return nil
	}
	capacity := slots
	if capacity < 2*d.stageSlots {
		capacity = 2 * d.stageSlots
	}
	if capacity < 16 {
		capacity = 16
	}
	kv, ok := d.be.(compute.Qwen4KVBackend)
	if !ok {
		return fmt.Errorf("train: backend lacks Qwen4KVBackend")
	}
	hd, nKV := d.cfg.HeadDim, d.cfg.NHeadKV
	kNew, err := kv.AllocKV(hd, nKV, capacity, quant.TypeQ8_0)
	if err != nil {
		return err
	}
	vNew, err := kv.AllocKV(hd, nKV, capacity, quant.TypeQ8_0)
	if err != nil {
		d.be.Free(kNew)
		return err
	}
	freeBufs(d.be, &d.kStage, &d.vStage)
	d.kStage, d.vStage = kNew, vNew
	d.stageSlots = capacity
	per := hostKVRowBytes(hd, nKV)
	if cap(d.stageScratchK) < capacity*per {
		d.stageScratchK = make([]byte, capacity*per)
		d.stageScratchV = make([]byte, capacity*per)
	}
	return nil
}

type qwen4AttentionCtx struct {
	x, qg, qPre, kPre, vn, gateSig, qR, kR, attn0, attn, attnFlat, o compute.Buffer
	uQ, uK, uV, uO                                                   compute.Buffer
	qsaSel                                                           [][]int32
	qsaSelIdx, qsaSelOff, qsaKSel, qsaVSel                           compute.Buffer
	qsaTotal, qsaMaxSel                                              int
	qsaDevice                                                        bool
	qsaHost                                                          bool
	qsaStart, qsaCount, qsaAbs                                       compute.Buffer
	qsaStageK, qsaStageV                                             compute.Buffer
	qsaCompactTotal, qsaCompactMax                                   int
	kAttn, vAttn                                                     compute.Buffer
	kvPrefix                                                         int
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
	d.qsaSeqLen = T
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
	if d.chunked {
		prefix := int(positions[0])
		ctx.kvPrefix = prefix
		if d.replay {
			if prefix+T != d.kvLen {
				return nil, fmt.Errorf("train: replay chunk %d..%d, cache %d", prefix, prefix+T, d.kvLen)
			}
		} else {
			if prefix == 0 {
				d.ResetChunk()
			}
			if prefix != d.kvLen {
				return nil, fmt.Errorf("train: non-contiguous chunk prefix %d, cache %d", prefix, d.kvLen)
			}
			if d.kvHost {
				if err := d.kHost.appendFrom(be, ctx.kR, hd, cfg.NHeadKV, prefix, T); err != nil {
					return nil, err
				}
				if err := d.vHost.appendFrom(be, ctx.vn, hd, cfg.NHeadKV, prefix, T); err != nil {
					return nil, err
				}
				d.kvLen = prefix + T
			} else {
				if err := d.ensureKVCap(prefix + T); err != nil {
					return nil, err
				}
				kvbe, ok := be.(compute.Qwen4KVBackend)
				if !ok {
					return nil, fmt.Errorf("train: backend lacks Qwen4KVBackend")
				}
				if err := kvbe.KVAppend(d.kCache, ctx.kR, hd, cfg.NHeadKV, prefix, T); err != nil {
					return nil, err
				}
				if err := kvbe.KVAppend(d.vCache, ctx.vn, hd, cfg.NHeadKV, prefix, T); err != nil {
					return nil, err
				}
				d.kvLen = prefix + T
			}
		}
		if !d.kvHost {
			viewer, ok := be.(compute.WeightViewBackend)
			if !ok {
				return nil, fmt.Errorf("train: backend lacks WeightViewBackend")
			}
			if ctx.kAttn, err = viewer.WeightView(d.kCache, 0, []int{hd, cfg.NHeadKV, d.kvLen}); err != nil {
				return nil, err
			}
			if ctx.vAttn, err = viewer.WeightView(d.vCache, 0, []int{hd, cfg.NHeadKV, d.kvLen}); err != nil {
				return nil, err
			}
		}
	}
	total := T
	if d.chunked {
		total = d.kvLen
	}
	useQSA := d.qsaEnabled && d.hasQSA && total > cfg.IndexerTopK+cfg.CompressRatio(d.il)-1
	if d.kvHost && useQSA && d.kvQuant != quant.TypeQ8_0 {
		return nil, fmt.Errorf("train: host F32 KV with QSA is not supported; set QWEN4_KV_Q8=1")
	}
	if !d.replay && d.chunked && d.hasQSA && !useQSA && qwen4.QSADeviceEnabled() {
		if qbe, ok := be.(compute.Qwen4QSABackend); ok {
			if err := d.qsaDeviceAppendKeys(qbe, ctx.x, positions); err != nil {
				return nil, err
			}
		}
	}
	if d.chunked && useQSA && !qwen4.QSADeviceEnabled() {
		return nil, fmt.Errorf("train: chunked QSA requires QWEN4_QSA_DEVICE=1")
	}
	if useQSA {
		ctx.attn0, ctx.qsaSel, err = d.qsaForward(ctx, positions)
	} else if d.kvHost {
		if d.kvQuant == quant.TypeQ8_0 {
			if err := d.ensureStage(d.kvLen); err != nil {
				return nil, err
			}
			kvbe, ok := be.(compute.Qwen4KVBackend)
			if !ok {
				return nil, fmt.Errorf("train: backend lacks Qwen4KVBackend")
			}
			if err := d.kHost.stage(kvbe, d.kStage, hd, cfg.NHeadKV, d.kvLen, nil, d.stageScratchK); err != nil {
				return nil, err
			}
			if err := d.vHost.stage(kvbe, d.vStage, hd, cfg.NHeadKV, d.kvLen, nil, d.stageScratchV); err != nil {
				return nil, err
			}
			viewer, ok := be.(compute.WeightViewBackend)
			if !ok {
				return nil, fmt.Errorf("train: backend lacks WeightViewBackend")
			}
			if ctx.kAttn, err = viewer.WeightView(d.kStage, 0, []int{hd, cfg.NHeadKV, d.kvLen}); err != nil {
				return nil, err
			}
			if ctx.vAttn, err = viewer.WeightView(d.vStage, 0, []int{hd, cfg.NHeadKV, d.kvLen}); err != nil {
				return nil, err
			}
			cb, ok := be.(compute.Qwen4ChunkAttnBackend)
			if !ok {
				return nil, fmt.Errorf("train: backend lacks chunk attention")
			}
			ctx.attn0, err = cb.AttentionChunk(ctx.qR, ctx.kAttn, ctx.vAttn, cfg.NHead, cfg.NHeadKV, d.scale)
		} else {
			if ctx.kAttn, err = d.kHost.uploadPrefix(be, hd, cfg.NHeadKV, d.kvLen); err != nil {
				return nil, err
			}
			if ctx.vAttn, err = d.vHost.uploadPrefix(be, hd, cfg.NHeadKV, d.kvLen); err != nil {
				return nil, err
			}
			if cb, ok := be.(compute.Qwen4ChunkAttnBackend); ok {
				ctx.attn0, err = cb.AttentionChunk(ctx.qR, ctx.kAttn, ctx.vAttn, cfg.NHead, cfg.NHeadKV, d.scale)
			} else {
				ctx.attn0, err = be.Attention(ctx.qR, ctx.kAttn, ctx.vAttn, cfg.NHead, cfg.NHeadKV, d.scale, true)
			}
		}
	} else if ctx.kAttn != nil {
		if cb, ok := be.(compute.Qwen4ChunkAttnBackend); ok {
			ctx.attn0, err = cb.AttentionChunk(ctx.qR, ctx.kAttn, ctx.vAttn, cfg.NHead, cfg.NHeadKV, d.scale)
		} else {
			ctx.attn0, err = be.Attention(ctx.qR, ctx.kAttn, ctx.vAttn, cfg.NHead, cfg.NHeadKV, d.scale, true)
		}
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
	} else if d.chunked {
		dQR, dKR, dV, err = d.denseBackwardChunked(ctx, dAttn0)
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
	freeBufs(d.be, &c.qsaStart, &c.qsaCount, &c.qsaAbs)
	freeBufs(d.be, &c.kAttn, &c.vAttn)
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
	d.releaseKV()
	d.be = nil
}

// chunkColumns extracts the current chunk's columns from a full-cache gradient.
// When the chunk covers the whole cache the input is returned unchanged.
func chunkColumns(be compute.Backend, full compute.Buffer, prefix, T, hd, nKV int) (compute.Buffer, error) {
	dims := full.Dims()
	if len(dims) != 3 {
		return nil, fmt.Errorf("train: chunk gradient has %d dims", len(dims))
	}
	kvLen := dims[2]
	if prefix == 0 && kvLen == T {
		return full, nil
	}
	view, err := be.Reshape(full, []int{hd * nKV, kvLen})
	if err != nil {
		return nil, err
	}
	idx := make([]int32, T)
	for i := range idx {
		idx[i] = int32(prefix + i)
	}
	got, err := be.GetRows(view, idx)
	if err != nil {
		return nil, err
	}
	be.Free(full)
	return be.Reshape(got, []int{hd, nKV, T})
}

// denseBackwardChunked backpropagates dense attention through the persistent
// cache and returns gradients for the current chunk's Q/K/V only. Prefix K/V
// gradients are intentionally truncated at the chunk boundary.
func (d *DeviceQwen4Attention) denseBackwardChunked(ctx *qwen4AttentionCtx, dAttn0 compute.Buffer) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	be := d.be
	cfg := d.cfg
	T := d.qsaSeqLen
	hd, nKV := cfg.HeadDim, cfg.NHeadKV
	if cb, ok := be.(compute.Qwen4ChunkAttnBackend); ok {
		return cb.AttentionBackwardChunk(ctx.qR, ctx.kAttn, ctx.vAttn, dAttn0, cfg.NHead, nKV, d.scale)
	}
	// Fallback for backends without the chunk-aware kernel: run the full
	// backward and keep only the chunk's K/V columns.
	dQ, dKFull, dVFull, err := be.AttentionBackward(ctx.qR, ctx.kAttn, ctx.vAttn, dAttn0, cfg.NHead, nKV, d.scale, true)
	if err != nil {
		return nil, nil, nil, err
	}
	dK, err := chunkColumns(be, dKFull, ctx.kvPrefix, T, hd, nKV)
	if err != nil {
		return nil, nil, nil, err
	}
	dV, err := chunkColumns(be, dVFull, ctx.kvPrefix, T, hd, nKV)
	if err != nil {
		return nil, nil, nil, err
	}
	return dQ, dK, dV, nil
}
