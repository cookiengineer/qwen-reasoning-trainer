package vulkan

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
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
