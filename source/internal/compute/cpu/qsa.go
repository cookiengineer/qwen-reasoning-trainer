package cpu

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

func qsaBlocks(cfg compute.Qwen4QSAConfig) int {
	if cfg.BlockSize <= 0 || cfg.SeqLen <= 0 {
		return 0
	}
	return (cfg.SeqLen + cfg.BlockSize - 1) / cfg.BlockSize
}

func qsaCheck(cfg compute.Qwen4QSAConfig) error {
	if cfg.IdxDim <= 0 || cfg.R <= 0 || cfg.NGroups < 0 || cfg.SeqLen <= 0 {
		return fmt.Errorf("cpu: invalid QSA config")
	}
	if cfg.RotDims <= 0 || cfg.RotDims > cfg.IdxDim || cfg.RotDims%2 != 0 {
		return fmt.Errorf("cpu: invalid QSA rope dimensions %d", cfg.RotDims)
	}
	if cfg.BlockSize <= 0 || cfg.Budget <= 0 {
		return fmt.Errorf("cpu: invalid QSA block/budget")
	}
	return nil
}

// QSAPool implements compute.Qwen4QSABackend.
func (b *Backend) QSAPool(kRaw, kNorm, pooled, pooledPos compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig, baseGroup int) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	tk, err := tensor(kRaw)
	if err != nil {
		return err
	}
	tn, err := tensor(kNorm)
	if err != nil {
		return err
	}
	tp, err := tensor(pooled)
	if err != nil {
		return err
	}
	tpp, err := tensor(pooledPos)
	if err != nil {
		return err
	}
	groups := cfg.SeqLen / cfg.R
	if len(positions) < cfg.SeqLen || len(tk.F32) != cfg.IdxDim*cfg.SeqLen ||
		len(tn.F32) < cfg.IdxDim || len(tp.F32) < cfg.IdxDim*cfg.NGroups ||
		len(tpp.F32) < cfg.NGroups || baseGroup < 0 || baseGroup+groups > cfg.NGroups {
		return compute.ErrShape
	}
	for g := 0; g < groups; g++ {
		pos := positions[g*cfg.R]
		mean := compute.NewF32(cfg.IdxDim, 1, 1)
		for d := 0; d < cfg.IdxDim; d++ {
			var sum float32
			for j := 0; j < cfg.R; j++ {
				sum += tk.F32[(g*cfg.R+j)*cfg.IdxDim+d]
			}
			mean.F32[d] = sum / float32(cfg.R)
		}
		mean = compute.RMSNorm(mean, tn.F32, cfg.Eps)
		mean, err = compute.RoPENeoX(mean, []int32{pos}, cfg.RopeTheta, cfg.RotDims)
		if err != nil {
			return err
		}
		copy(tp.F32[(baseGroup+g)*cfg.IdxDim:], mean.F32)
		tpp.F32[baseGroup+g] = float32(pos)
	}
	return nil
}

// QSAPrepareQ implements compute.Qwen4QSABackend.
func (b *Backend) QSAPrepareQ(qRaw, qNorm, qIdx compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	tr, err := tensor(qRaw)
	if err != nil {
		return err
	}
	tn, err := tensor(qNorm)
	if err != nil {
		return err
	}
	to, err := tensor(qIdx)
	if err != nil {
		return err
	}
	if len(positions) < cfg.SeqLen || len(tr.F32) != cfg.NHead*cfg.IdxDim*cfg.SeqLen ||
		len(tn.F32) < cfg.IdxDim || len(to.F32) < cfg.IdxDim*cfg.NHead*cfg.SeqLen {
		return compute.ErrShape
	}
	tmp := compute.NewF32(cfg.IdxDim, cfg.NHead, cfg.SeqLen)
	for t := 0; t < cfg.SeqLen; t++ {
		for h := 0; h < cfg.NHead; h++ {
			base := h*cfg.IdxDim + t*cfg.NHead*cfg.IdxDim
			for d := 0; d < cfg.IdxDim; d++ {
				tmp.F32[d+h*cfg.IdxDim+t*cfg.NHead*cfg.IdxDim] = tr.F32[base+d]
			}
		}
	}
	tmp = compute.RMSNorm(tmp, tn.F32, cfg.Eps)
	tmp, err = compute.RoPENeoX(tmp, positions[:cfg.SeqLen], cfg.RopeTheta, cfg.RotDims)
	if err != nil {
		return err
	}
	copy(to.F32, tmp.F32)
	return nil
}

// QSAScore implements compute.Qwen4QSABackend.
func (b *Backend) QSAScore(qIdx, pooled, scores compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(qIdx)
	if err != nil {
		return err
	}
	tp, err := tensor(pooled)
	if err != nil {
		return err
	}
	ts, err := tensor(scores)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if len(tq.F32) < cfg.IdxDim*cfg.NHead*cfg.SeqLen || len(tp.F32) < cfg.IdxDim*cfg.NGroups ||
		len(ts.F32) < nBlocks*cfg.NGroups || len(positions) < cfg.SeqLen {
		return compute.ErrShape
	}
	invIdx := float32(1 / math.Sqrt(float64(cfg.IdxDim)))
	for b := 0; b < nBlocks; b++ {
		q := b * cfg.BlockSize
		if q >= cfg.SeqLen {
			q = cfg.SeqLen - 1
		}
		nComplete := int(positions[q]) / cfg.R
		if nComplete > cfg.NGroups {
			nComplete = cfg.NGroups
		}
		for g := 0; g < cfg.NGroups; g++ {
			if g >= nComplete {
				ts.F32[b*cfg.NGroups+g] = float32(math.Inf(-1))
				continue
			}
			var sum float32
			for h := 0; h < cfg.NHead; h++ {
				qbase := h*cfg.IdxDim + q*cfg.NHead*cfg.IdxDim
				pbase := g * cfg.IdxDim
				var dot float32
				for d := 0; d < cfg.IdxDim; d++ {
					dot += tq.F32[qbase+d] * tp.F32[pbase+d]
				}
				if dot > 0 {
					sum += dot
				}
			}
			ts.F32[b*cfg.NGroups+g] = sum * invIdx
		}
	}
	return nil
}

// QSATopK implements compute.Qwen4QSABackend.
func (b *Backend) QSATopK(scores, groups, counts compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if cfg.Budget <= 0 || cfg.BlockSize <= 0 || cfg.NGroups < 0 || cfg.SeqLen <= 0 {
		return fmt.Errorf("cpu: invalid QSA top-k config")
	}
	ts, err := tensor(scores)
	if err != nil {
		return err
	}
	tg, err := tensor(groups)
	if err != nil {
		return err
	}
	tc, err := tensor(counts)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if len(ts.F32) < nBlocks*cfg.NGroups || len(tg.F32) < nBlocks*cfg.Budget || len(tc.F32) < nBlocks {
		return compute.ErrShape
	}
	type cand struct {
		score float32
		g     int
	}
	for b := 0; b < nBlocks; b++ {
		cands := make([]cand, 0, cfg.NGroups)
		for g := 0; g < cfg.NGroups; g++ {
			s := ts.F32[b*cfg.NGroups+g]
			if math.IsInf(float64(s), -1) {
				continue
			}
			cands = append(cands, cand{score: s, g: g})
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].score == cands[j].score {
				return cands[i].g < cands[j].g
			}
			return cands[i].score > cands[j].score
		})
		keep := cfg.Budget
		if keep > len(cands) {
			keep = len(cands)
		}
		for k := 0; k < keep; k++ {
			tg.F32[b*cfg.Budget+k] = float32(cands[k].g)
		}
		tc.F32[b] = float32(keep)
	}
	return nil
}
