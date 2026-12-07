package vulkan

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func (b *Backend) qsaPositions(positions []int32, n int) (*buffer, error) {
	if len(positions) < n {
		return nil, compute.ErrShape
	}
	f := make([]float32, n)
	for i := 0; i < n; i++ {
		f[i] = float32(positions[i])
	}
	buf, err := b.Upload(&compute.Tensor{Dims: []int{len(f)}, F32: f})
	if err != nil {
		return nil, err
	}
	pb, ok := buf.(*buffer)
	if !ok {
		b.Free(buf)
		return nil, fmt.Errorf("vulkan: foreign position buffer")
	}
	return pb, nil
}

func qsaDimsOK(cfg compute.Qwen4QSAConfig) error {
	if cfg.IdxDim <= 0 || cfg.IdxDim > 256 || cfg.R <= 0 || cfg.SeqLen <= 0 {
		return fmt.Errorf("vulkan: invalid QSA config")
	}
	if cfg.RotDims <= 0 || cfg.RotDims > cfg.IdxDim || cfg.RotDims%2 != 0 {
		return fmt.Errorf("vulkan: invalid QSA rope dimensions %d", cfg.RotDims)
	}
	return nil
}

func qsaBlocks(cfg compute.Qwen4QSAConfig) int {
	if cfg.BlockSize <= 0 || cfg.SeqLen <= 0 {
		return 0
	}
	return (cfg.SeqLen + cfg.BlockSize - 1) / cfg.BlockSize
}

// QSAPool implements compute.Qwen4QSABackend.
func (b *Backend) QSAPool(kRaw, kNorm, pooled, pooledPos compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig, baseGroup int) error {
	if err := qsaDimsOK(cfg); err != nil {
		return err
	}
	kb, err := asBuffer(kRaw)
	if err != nil {
		return err
	}
	nb, err := asBuffer(kNorm)
	if err != nil {
		return err
	}
	pb, err := asBuffer(pooled)
	if err != nil {
		return err
	}
	ppb, err := asBuffer(pooledPos)
	if err != nil {
		return err
	}
	groups := cfg.SeqLen / cfg.R
	if groups <= 0 || baseGroup < 0 || baseGroup+groups > cfg.NGroups ||
		kb.NumElements() < cfg.IdxDim*cfg.SeqLen || nb.NumElements() < cfg.IdxDim ||
		pb.NumElements() < cfg.IdxDim*cfg.NGroups || ppb.NumElements() < cfg.NGroups {
		return compute.ErrShape
	}
	if uint32(groups) > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA pool dispatch too large")
	}
	posB, err := b.qsaPositions(positions, cfg.SeqLen)
	if err != nil {
		return err
	}
	defer b.Free(posB)
	return b.dispatch("qsa_pool", []*buffer{kb, nb, posB, pb, ppb},
		push(uint32(cfg.IdxDim), uint32(cfg.R), uint32(cfg.SeqLen), uint32(cfg.NGroups), uint32(baseGroup), uint32(cfg.RotDims), cfg.Eps, float32(cfg.RopeTheta)),
		[3]uint32{uint32(groups), 1, 1})
}

// QSAPrepareQ implements compute.Qwen4QSABackend.
func (b *Backend) QSAPrepareQ(qRaw, qNorm, qIdx compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaDimsOK(cfg); err != nil {
		return err
	}
	rb, err := asBuffer(qRaw)
	if err != nil {
		return err
	}
	nb, err := asBuffer(qNorm)
	if err != nil {
		return err
	}
	ob, err := asBuffer(qIdx)
	if err != nil {
		return err
	}
	if cfg.NHead <= 0 || rb.NumElements() < cfg.NHead*cfg.IdxDim*cfg.SeqLen ||
		nb.NumElements() < cfg.IdxDim || ob.NumElements() < cfg.IdxDim*cfg.NHead*cfg.SeqLen {
		return compute.ErrShape
	}
	total := uint32(cfg.NHead * cfg.SeqLen)
	if total > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA prepare dispatch too large")
	}
	posB, err := b.qsaPositions(positions, cfg.SeqLen)
	if err != nil {
		return err
	}
	defer b.Free(posB)
	return b.dispatch("qsa_prepare_q", []*buffer{rb, nb, posB, ob},
		push(uint32(cfg.IdxDim), uint32(cfg.NHead), uint32(cfg.SeqLen), uint32(cfg.RotDims), cfg.Eps, float32(cfg.RopeTheta), uint32(0), uint32(0)),
		[3]uint32{total, 1, 1})
}

// QSAScore implements compute.Qwen4QSABackend.
func (b *Backend) QSAScore(qIdx, pooled, scores compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaDimsOK(cfg); err != nil {
		return err
	}
	if cfg.NHead <= 0 || cfg.BlockSize <= 0 {
		return fmt.Errorf("vulkan: invalid QSA score config")
	}
	qb, err := asBuffer(qIdx)
	if err != nil {
		return err
	}
	pb, err := asBuffer(pooled)
	if err != nil {
		return err
	}
	sb, err := asBuffer(scores)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if nBlocks <= 0 || qb.NumElements() < cfg.IdxDim*cfg.NHead*cfg.SeqLen ||
		pb.NumElements() < cfg.IdxDim*cfg.NGroups || sb.NumElements() < nBlocks*cfg.NGroups {
		return compute.ErrShape
	}
	posB, err := b.qsaPositions(positions, cfg.SeqLen)
	if err != nil {
		return err
	}
	defer b.Free(posB)
	total := uint32(nBlocks * cfg.NGroups)
	return b.dispatch1D("qsa_score", []*buffer{qb, pb, posB, sb}, total, func(base uint32) []byte {
		return push(uint32(cfg.IdxDim), uint32(cfg.NHead), uint32(cfg.NGroups), uint32(cfg.SeqLen),
			uint32(cfg.R), uint32(cfg.BlockSize), uint32(nBlocks), base)
	})
}

// QSATopK implements compute.Qwen4QSABackend.
func (b *Backend) QSATopK(scores, groups, counts compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if cfg.Budget <= 0 || cfg.Budget > 512 || cfg.BlockSize <= 0 || cfg.SeqLen <= 0 || cfg.NGroups < 0 {
		return fmt.Errorf("vulkan: invalid QSA top-k config")
	}
	sb, err := asBuffer(scores)
	if err != nil {
		return err
	}
	gb, err := asBuffer(groups)
	if err != nil {
		return err
	}
	cb, err := asBuffer(counts)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if nBlocks <= 0 || sb.NumElements() < nBlocks*cfg.NGroups ||
		gb.NumElements() < nBlocks*cfg.Budget || cb.NumElements() < nBlocks {
		return compute.ErrShape
	}
	return b.dispatch("qsa_topk", []*buffer{sb, gb, cb},
		push(uint32(cfg.NGroups), uint32(cfg.Budget), uint32(nBlocks), uint32(0)),
		[3]uint32{uint32(nBlocks), 1, 1})
}

func qsaAttnCheck(cfg compute.Qwen4QSAConfig) error {
	if cfg.HeadDim <= 0 || cfg.NHead <= 0 || cfg.NHeadKV <= 0 || cfg.NHead%cfg.NHeadKV != 0 ||
		cfg.SeqLen <= 0 || cfg.TotalSel < 0 || cfg.MaxSel < 0 || cfg.MaxSel > 2304 ||
		cfg.KVCacheLen < 0 || (cfg.KVCacheLen > 0 && cfg.KVCacheLen < cfg.SeqLen) {
		return fmt.Errorf("vulkan: invalid QSA attention config")
	}
	return nil
}

func qsaKVLen(cfg compute.Qwen4QSAConfig) int {
	if cfg.KVCacheLen > 0 {
		return cfg.KVCacheLen
	}
	return cfg.SeqLen
}

// QSAGather implements compute.Qwen4QSABackend.
func (b *Backend) QSAGather(kc, vc, selIdx, selOff, kSel, vSel compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	kb, err := asBuffer(kc)
	if err != nil {
		return err
	}
	vb, err := asBuffer(vc)
	if err != nil {
		return err
	}
	ib, err := asBuffer(selIdx)
	if err != nil {
		return err
	}
	ob, err := asBuffer(selOff)
	if err != nil {
		return err
	}
	ksb, err := asBuffer(kSel)
	if err != nil {
		return err
	}
	vsb, err := asBuffer(vSel)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	if kb.NumElements() < row*kvLen || vb.NumElements() < row*kvLen ||
		ib.NumElements() < cfg.TotalSel || ob.NumElements() < cfg.SeqLen+1 ||
		ksb.NumElements() < row*cfg.TotalSel || vsb.NumElements() < row*cfg.TotalSel {
		return compute.ErrShape
	}
	if uint32(cfg.SeqLen) > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA gather dispatch too large")
	}
	return b.dispatch("qsa_gather", []*buffer{kb, vb, ib, ob, ksb, vsb},
		push(uint32(cfg.HeadDim), uint32(cfg.NHeadKV), uint32(cfg.SeqLen), uint32(cfg.TotalSel), uint32(0), uint32(0), uint32(0), uint32(0)),
		[3]uint32{uint32(cfg.SeqLen), 1, 1})
}

// QSAAttn implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttn(q, kSel, vSel, selOff, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	ksb, err := asBuffer(kSel)
	if err != nil {
		return err
	}
	vsb, err := asBuffer(vSel)
	if err != nil {
		return err
	}
	ob, err := asBuffer(selOff)
	if err != nil {
		return err
	}
	outb, err := asBuffer(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if qb.NumElements() < hd*nHead*cfg.SeqLen || ksb.NumElements() < row*cfg.TotalSel ||
		vsb.NumElements() < row*cfg.TotalSel || ob.NumElements() < cfg.SeqLen+1 ||
		outb.NumElements() < hd*nHead*cfg.SeqLen {
		return compute.ErrShape
	}
	total := uint32(cfg.SeqLen * nHead)
	if total > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA attention dispatch too large")
	}
	return b.dispatch("qsa_attn", []*buffer{qb, ksb, vsb, ob, outb},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(cfg.TotalSel), scale, uint32(0), uint32(0)),
		[3]uint32{total, 1, 1})
}

// QSAAttnBack implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBack(q, kSel, vSel, selOff, dOut, dQ, dKSel, dVSel compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	ksb, err := asBuffer(kSel)
	if err != nil {
		return err
	}
	vsb, err := asBuffer(vSel)
	if err != nil {
		return err
	}
	ob, err := asBuffer(selOff)
	if err != nil {
		return err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return err
	}
	dqb, err := asBuffer(dQ)
	if err != nil {
		return err
	}
	dksb, err := asBuffer(dKSel)
	if err != nil {
		return err
	}
	dvsb, err := asBuffer(dVSel)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if qb.NumElements() < hd*nHead*cfg.SeqLen || ksb.NumElements() < row*cfg.TotalSel ||
		vsb.NumElements() < row*cfg.TotalSel || ob.NumElements() < cfg.SeqLen+1 ||
		db.NumElements() < hd*nHead*cfg.SeqLen || dqb.NumElements() < hd*nHead*cfg.SeqLen ||
		dksb.NumElements() < row*cfg.TotalSel || dvsb.NumElements() < row*cfg.TotalSel {
		return compute.ErrShape
	}
	zero, err := b.newZeroF32Buffer(dksb.NumElements())
	if err != nil {
		return err
	}
	defer b.Free(zero)
	if err := b.Copy(dksb, zero); err != nil {
		return err
	}
	if err := b.Copy(dvsb, zero); err != nil {
		return err
	}
	if uint32(cfg.SeqLen) > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA attention backward dispatch too large")
	}
	return b.dispatch("qsa_attn_back", []*buffer{qb, ksb, vsb, ob, db, dqb, dksb, dvsb},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(cfg.TotalSel), scale, uint32(0), uint32(0)),
		[3]uint32{uint32(cfg.SeqLen), 1, 1})
}

// QSAScatter implements compute.Qwen4QSABackend.
func (b *Backend) QSAScatter(selIdx, selOff, dKSel, dVSel, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	if !b.caps.Float32Atomics {
		return fmt.Errorf("vulkan: QSA scatter needs VK_EXT_shader_atomic_float")
	}
	ib, err := asBuffer(selIdx)
	if err != nil {
		return err
	}
	dksb, err := asBuffer(dKSel)
	if err != nil {
		return err
	}
	dvsb, err := asBuffer(dVSel)
	if err != nil {
		return err
	}
	dkb, err := asBuffer(dK)
	if err != nil {
		return err
	}
	dvb, err := asBuffer(dV)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	if ib.NumElements() < cfg.TotalSel || dksb.NumElements() < row*cfg.TotalSel ||
		dvsb.NumElements() < row*cfg.TotalSel || dkb.NumElements() < row*kvLen ||
		dvb.NumElements() < row*kvLen {
		return compute.ErrShape
	}
	total := uint32(cfg.TotalSel * row)
	return b.dispatch1D("qsa_scatter", []*buffer{ib, dksb, dvsb, dkb, dvb}, total, func(base uint32) []byte {
		return push(uint32(cfg.HeadDim), uint32(cfg.NHeadKV), uint32(cfg.TotalSel), 0, uint32(kvLen), base)
	})
}

// QSAScatterChunk implements compute.Qwen4QSABackend. It drops selected
// tokens that belong to the cache prefix and scatters chunk-local tokens.
func (b *Backend) QSAScatterChunk(selIdx, selOff, dKSel, dVSel, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, tokenBase int) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	if !b.caps.Float32Atomics {
		return fmt.Errorf("vulkan: QSA scatter needs VK_EXT_shader_atomic_float")
	}
	ib, err := asBuffer(selIdx)
	if err != nil {
		return err
	}
	dksb, err := asBuffer(dKSel)
	if err != nil {
		return err
	}
	dvsb, err := asBuffer(dVSel)
	if err != nil {
		return err
	}
	dkb, err := asBuffer(dK)
	if err != nil {
		return err
	}
	dvb, err := asBuffer(dV)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	if tokenBase < 0 || ib.NumElements() < cfg.TotalSel ||
		dksb.NumElements() < row*cfg.TotalSel || dvsb.NumElements() < row*cfg.TotalSel ||
		dkb.NumElements() < row*cfg.SeqLen || dvb.NumElements() < row*cfg.SeqLen {
		return compute.ErrShape
	}
	total := uint32(cfg.TotalSel * row)
	return b.dispatch1D("qsa_scatter", []*buffer{ib, dksb, dvsb, dkb, dvb}, total, func(base uint32) []byte {
		return push(uint32(cfg.HeadDim), uint32(cfg.NHeadKV), uint32(cfg.TotalSel), uint32(tokenBase), uint32(cfg.SeqLen), base)
	})
}

// QSAAttnIndexed implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnIndexed(q, kc, vc, selIdx, selOff, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	kb, err := asBuffer(kc)
	if err != nil {
		return err
	}
	vb, err := asBuffer(vc)
	if err != nil {
		return err
	}
	ib, err := asBuffer(selIdx)
	if err != nil {
		return err
	}
	ob, err := asBuffer(selOff)
	if err != nil {
		return err
	}
	outb, err := asBuffer(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	row := hd * nKV
	if qb.NumElements() < hd*nHead*cfg.SeqLen || kb.NumElements() < row*kvLen ||
		vb.NumElements() < row*kvLen || ob.NumElements() < cfg.SeqLen+1 ||
		outb.NumElements() < hd*nHead*cfg.SeqLen {
		return compute.ErrShape
	}
	total := uint32(cfg.SeqLen * nHead)
	if total > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA indexed attention dispatch too large")
	}
	shader := "qsa_attn_indexed"
	if kb.typ == quant.TypeQ8_0 {
		if vb.typ != quant.TypeQ8_0 || hd%64 != 0 {
			return fmt.Errorf("vulkan: q8_0 indexed attention needs headDim %% 64 and matching caches")
		}
		per := uint64((hd / 32) * 34)
		if uint64(kvLen)*uint64(nKV)*per > kb.size || uint64(kvLen)*uint64(nKV)*per > vb.size {
			return compute.ErrShape
		}
		shader = "qsa_attn_indexed_q8"
	} else if kb.typ != quant.TypeF32 {
		return fmt.Errorf("vulkan: no indexed attention shader for %s", kb.typ)
	}
	return b.dispatch(shader, []*buffer{qb, kb, vb, ib, ob, outb},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(kvLen), uint32(cfg.TotalSel), scale, uint32(0)),
		[3]uint32{total, 1, 1})
}

// QSAAttnBackIndexed implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBackIndexed(q, kc, vc, selIdx, selOff, dOut, dQ, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	if !b.caps.Float32Atomics {
		return fmt.Errorf("vulkan: indexed QSA backward needs VK_EXT_shader_atomic_float")
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	kb, err := asBuffer(kc)
	if err != nil {
		return err
	}
	vb, err := asBuffer(vc)
	if err != nil {
		return err
	}
	ib, err := asBuffer(selIdx)
	if err != nil {
		return err
	}
	ob, err := asBuffer(selOff)
	if err != nil {
		return err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return err
	}
	dqb, err := asBuffer(dQ)
	if err != nil {
		return err
	}
	dkb, err := asBuffer(dK)
	if err != nil {
		return err
	}
	dvb, err := asBuffer(dV)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	tokenBase := kvLen - cfg.SeqLen
	row := hd * nKV
	if tokenBase < 0 || qb.NumElements() < hd*nHead*cfg.SeqLen || kb.NumElements() < row*kvLen ||
		vb.NumElements() < row*kvLen || ob.NumElements() < cfg.SeqLen+1 ||
		db.NumElements() < hd*nHead*cfg.SeqLen || dqb.NumElements() < hd*nHead*cfg.SeqLen ||
		dkb.NumElements() < row*cfg.SeqLen || dvb.NumElements() < row*cfg.SeqLen {
		return compute.ErrShape
	}
	if uint32(cfg.SeqLen) > maxWorkGroups {
		return fmt.Errorf("vulkan: QSA indexed backward dispatch too large")
	}
	shader := "qsa_attn_back_indexed"
	if kb.typ == quant.TypeQ8_0 {
		if vb.typ != quant.TypeQ8_0 || hd%64 != 0 {
			return fmt.Errorf("vulkan: q8_0 indexed backward needs headDim %% 64 and matching caches")
		}
		per := uint64((hd / 32) * 34)
		if uint64(kvLen)*uint64(nKV)*per > kb.size || uint64(kvLen)*uint64(nKV)*per > vb.size {
			return compute.ErrShape
		}
		shader = "qsa_attn_back_indexed_q8"
	} else if kb.typ != quant.TypeF32 {
		return fmt.Errorf("vulkan: no indexed attention backward shader for %s", kb.typ)
	}
	return b.dispatch(shader, []*buffer{qb, kb, vb, ib, ob, db, dqb, dkb, dvb},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(kvLen), uint32(cfg.TotalSel), uint32(tokenBase), scale),
		[3]uint32{uint32(cfg.SeqLen), 1, 1})
}

// QSAAttnCompact implements compute.Qwen4QSABackend. Query i reads count[i]
// contiguous compact rows starting at start[i].
func (b *Backend) QSAAttnCompact(q, kc, vc, start, count, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	kb, err := asBuffer(kc)
	if err != nil {
		return err
	}
	vb, err := asBuffer(vc)
	if err != nil {
		return err
	}
	sb, err := asBuffer(start)
	if err != nil {
		return err
	}
	cb, err := asBuffer(count)
	if err != nil {
		return err
	}
	ob, err := asBuffer(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	if hd%64 != 0 || kb.typ != quant.TypeQ8_0 || vb.typ != quant.TypeQ8_0 {
		return fmt.Errorf("vulkan: compact Q8 attention needs headDim %% 64 and Q8 caches")
	}
	per := uint64((hd / 32) * 34)
	if qb.NumElements() < hd*nHead*cfg.SeqLen || sb.NumElements() < cfg.SeqLen ||
		cb.NumElements() < cfg.SeqLen || ob.NumElements() < hd*nHead*cfg.SeqLen ||
		uint64(cfg.TotalSel)*uint64(nKV)*per > kb.size ||
		uint64(cfg.TotalSel)*uint64(nKV)*per > vb.size {
		return compute.ErrShape
	}
	total := uint32(cfg.SeqLen * nHead)
	if total > maxWorkGroups {
		return fmt.Errorf("vulkan: compact QSA attention dispatch too large")
	}
	return b.dispatch("qsa_attn_compact_q8", []*buffer{qb, kb, vb, sb, cb, ob},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(cfg.TotalSel), scale, uint32(0), uint32(0)),
		[3]uint32{total, 1, 1})
}

// QSAAttnBackCompact implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBackCompact(q, kc, vc, start, count, abs, dOut, dQ, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, tokenBase int, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	if !b.caps.Float32Atomics {
		return fmt.Errorf("vulkan: compact QSA backward needs VK_EXT_shader_atomic_float")
	}
	qb, err := asBuffer(q)
	if err != nil {
		return err
	}
	kb, err := asBuffer(kc)
	if err != nil {
		return err
	}
	vb, err := asBuffer(vc)
	if err != nil {
		return err
	}
	sb, err := asBuffer(start)
	if err != nil {
		return err
	}
	cb, err := asBuffer(count)
	if err != nil {
		return err
	}
	ab, err := asBuffer(abs)
	if err != nil {
		return err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return err
	}
	dqb, err := asBuffer(dQ)
	if err != nil {
		return err
	}
	dkb, err := asBuffer(dK)
	if err != nil {
		return err
	}
	dvb, err := asBuffer(dV)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if hd%64 != 0 || kb.typ != quant.TypeQ8_0 || vb.typ != quant.TypeQ8_0 || tokenBase < 0 {
		return fmt.Errorf("vulkan: compact Q8 backward needs headDim %% 64 and Q8 caches")
	}
	per := uint64((hd / 32) * 34)
	if qb.NumElements() < hd*nHead*cfg.SeqLen || sb.NumElements() < cfg.SeqLen ||
		cb.NumElements() < cfg.SeqLen || ab.NumElements() < cfg.TotalSel ||
		db.NumElements() < hd*nHead*cfg.SeqLen || dqb.NumElements() < hd*nHead*cfg.SeqLen ||
		dkb.NumElements() < row*cfg.SeqLen || dvb.NumElements() < row*cfg.SeqLen ||
		uint64(cfg.TotalSel)*uint64(nKV)*per > kb.size ||
		uint64(cfg.TotalSel)*uint64(nKV)*per > vb.size {
		return compute.ErrShape
	}
	if uint32(cfg.SeqLen) > maxWorkGroups {
		return fmt.Errorf("vulkan: compact QSA backward dispatch too large")
	}
	return b.dispatch("qsa_attn_back_compact_q8", []*buffer{qb, kb, vb, sb, cb, ab, db, dqb, dkb, dvb},
		push(uint32(hd), uint32(nHead), uint32(nKV), uint32(cfg.SeqLen), uint32(cfg.TotalSel), uint32(tokenBase), scale, uint32(0)),
		[3]uint32{uint32(cfg.SeqLen), 1, 1})
}

// KVAppend implements compute.Qwen4KVBackend.
func (b *Backend) KVAppend(dst, src compute.Buffer, hd, nKV, prefix, chunk int) error {
	db, err := asBuffer(dst)
	if err != nil {
		return err
	}
	sb, err := asBuffer(src)
	if err != nil {
		return err
	}
	row := hd * nKV
	if hd <= 0 || nKV <= 0 || prefix < 0 || chunk < 0 ||
		sb.NumElements() < row*chunk || db.NumElements() < row*(prefix+chunk) {
		return compute.ErrShape
	}
	if db.typ == quant.TypeQ8_0 {
		if hd%64 != 0 || (hd*nKV)%32 != 0 {
			return fmt.Errorf("vulkan: q8_0 KV append needs headDim %% 64, got %d", hd)
		}
		per := (hd / 32) * 34
		if uint64((prefix+chunk)*nKV*per) > db.size {
			return compute.ErrShape
		}
		// Quantize on the host so CPU and device caches hold byte-identical
		// values; device-side encoding rounds differently at the int8 ties.
		t, err := b.Download(src)
		if err != nil {
			return err
		}
		if len(t.F32) < row*chunk {
			return compute.ErrShape
		}
		enc := make([]byte, chunk*nKV*per)
		if err := quant.EncodeQ8_0KV(t.F32[:row*chunk], enc); err != nil {
			return err
		}
		return b.WriteKV(dst, prefix*nKV*per, enc)
	}
	if db.typ != quant.TypeF32 {
		return fmt.Errorf("vulkan: no KV append shader for %s", db.typ)
	}
	total := uint32(row * chunk)
	return b.dispatch1D("kv_append_f32", []*buffer{sb, db}, total, func(base uint32) []byte {
		return push(uint32(hd), uint32(nKV), uint32(chunk), uint32(prefix), base)
	})
}

// QSAPoolChunk implements compute.Qwen4QSABackend.
func (b *Backend) QSAPoolChunk(kRaw, kNorm, raw, pooled, pooledPos compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig, baseGroup, rawCount int, groupPos int32) (int, int32, error) {
	if err := qsaDimsOK(cfg); err != nil {
		return 0, 0, err
	}
	if rawCount < 0 || rawCount >= cfg.R || baseGroup < 0 {
		return 0, 0, compute.ErrShape
	}
	kb, err := asBuffer(kRaw)
	if err != nil {
		return 0, 0, err
	}
	nb, err := asBuffer(kNorm)
	if err != nil {
		return 0, 0, err
	}
	rb, err := asBuffer(raw)
	if err != nil {
		return 0, 0, err
	}
	pb, err := asBuffer(pooled)
	if err != nil {
		return 0, 0, err
	}
	ppb, err := asBuffer(pooledPos)
	if err != nil {
		return 0, 0, err
	}
	total := rawCount + cfg.SeqLen
	newGroups := total / cfg.R
	newRawCount := total % cfg.R
	if kb.NumElements() < cfg.IdxDim*cfg.SeqLen || nb.NumElements() < cfg.IdxDim ||
		rb.NumElements() < cfg.IdxDim*cfg.R || pb.NumElements() < cfg.IdxDim*cfg.NGroups ||
		ppb.NumElements() < cfg.NGroups || baseGroup+newGroups > cfg.NGroups {
		return 0, 0, compute.ErrShape
	}
	if newGroups > 0 {
		if uint32(newGroups) > maxWorkGroups {
			return 0, 0, fmt.Errorf("vulkan: QSA chunk pool dispatch too large")
		}
		posB, err := b.qsaPositions(positions, cfg.SeqLen)
		if err != nil {
			return 0, 0, err
		}
		defer b.Free(posB)
		if err := b.dispatch("qsa_pool_chunk", []*buffer{kb, nb, rb, posB, pb, ppb},
			push(uint32(cfg.IdxDim), uint32(cfg.R), uint32(cfg.SeqLen), uint32(cfg.NGroups),
				uint32(baseGroup), uint32(rawCount), uint32(groupPos), uint32(cfg.RotDims),
				cfg.Eps, float32(cfg.RopeTheta)),
			[3]uint32{uint32(newGroups), 1, 1}); err != nil {
			return 0, 0, err
		}
	}
	if newRawCount == 0 {
		return 0, 0, nil
	}
	if newGroups == 0 {
		if rawCount+cfg.SeqLen > cfg.R {
			return 0, 0, compute.ErrShape
		}
		rawT, err := b.Download(raw)
		if err != nil {
			return 0, 0, err
		}
		kT, err := b.Download(kRaw)
		if err != nil {
			return 0, 0, err
		}
		copy(rawT.F32[rawCount*cfg.IdxDim:(rawCount+cfg.SeqLen)*cfg.IdxDim], kT.F32[:cfg.SeqLen*cfg.IdxDim])
		up, err := b.Upload(rawT)
		if err != nil {
			return 0, 0, err
		}
		if err := b.Copy(raw, up); err != nil {
			b.Free(up)
			return 0, 0, err
		}
		b.Free(up)
		pos := groupPos
		if rawCount == 0 {
			pos = positions[0]
		}
		return rawCount + cfg.SeqLen, pos, nil
	}
	start := newGroups*cfg.R - rawCount
	if start < 0 || start+newRawCount > cfg.SeqLen {
		return 0, 0, compute.ErrShape
	}
	idx := make([]int32, newRawCount)
	for i := range idx {
		idx[i] = int32(start + i)
	}
	tail, err := b.GetRows(kRaw, idx)
	if err != nil {
		return 0, 0, err
	}
	defer b.Free(tail)
	rawView, err := b.WeightView(raw, 0, []int{cfg.IdxDim, newRawCount})
	if err != nil {
		return 0, 0, err
	}
	if err := b.Copy(rawView, tail); err != nil {
		return 0, 0, err
	}
	return newRawCount, positions[start], nil
}
