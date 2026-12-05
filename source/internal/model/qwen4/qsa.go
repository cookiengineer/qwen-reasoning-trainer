package qwen4

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// qsaGroupCache is the compressed-indexer state of one QSA layer. raw holds the
// keys of the group currently being filled; pooled holds complete groups as
// [indexer_dim, n_groups].
type qsaGroupCache struct {
	raw       []float32
	rawCount  int
	groupPos  int32
	pooled    []float32
	pooledPos []int32
}

// qsaAppendKeys feeds the raw indexer keys of the current chunk into the
// compressed-group cache. It must run for every full layer, even when the
// short-context dense attention path is used, so the cache is ready when the
// sequence crosses the indexer budget.
func (m *Model) qsaAppendKeys(lw *LayerWeights, h *compute.Tensor, positions []int32, st *State, il int) error {
	cfg := m.Cfg
	qsa := st.QSA[il]
	if qsa == nil || lw.IndexerKProj == nil {
		return nil
	}
	idxDim := cfg.IndexerDim
	r := cfg.CompressRatio(il)
	if idxDim <= 0 || r <= 0 {
		return nil
	}
	T := h.Ne(1)
	kRaw, err := m.mm(lw.IndexerKProj, h)
	if err != nil {
		return err
	}
	for i := 0; i < T; i++ {
		if qsa.rawCount == 0 {
			qsa.groupPos = positions[i]
		}
		copy(qsa.raw[qsa.rawCount*idxDim:(qsa.rawCount+1)*idxDim], kRaw.F32[i*idxDim:(i+1)*idxDim])
		qsa.rawCount++
		if qsa.rawCount != r {
			continue
		}
		mean := compute.NewF32(idxDim, 1, 1)
		for d := 0; d < idxDim; d++ {
			var sum float32
			for j := 0; j < r; j++ {
				sum += qsa.raw[j*idxDim+d]
			}
			mean.F32[d] = sum / float32(r)
		}
		mean = compute.RMSNorm(mean, lw.IndexerKNorm, cfg.RmsEps)
		nDims := cfg.NRot
		if nDims > idxDim {
			nDims = idxDim
		}
		mean, err = compute.RoPENeoX(mean, []int32{qsa.groupPos}, cfg.RopeTheta, nDims)
		if err != nil {
			return err
		}
		qsa.pooled = append(qsa.pooled, mean.F32...)
		qsa.pooledPos = append(qsa.pooledPos, qsa.groupPos)
		qsa.rawCount = 0
	}
	return nil
}

// qsaAttention runs the selected-block attention for a full layer. The complete
// groups are selected by the indexer score; the incomplete tail of the current
// group is always kept.
func (m *Model) qsaAttention(lw *LayerWeights, h *compute.Tensor, positions []int32, st *State, il int, q, kc, vc *compute.Tensor, nHead, nKV, hd, T int) (*compute.Tensor, error) {
	cfg := m.Cfg
	qsa := st.QSA[il]
	idxDim := cfg.IndexerDim
	nIdx := cfg.IndexerNHead
	r := cfg.CompressRatio(il)
	if qsa == nil || lw.IndexerQProj == nil || idxDim <= 0 || nIdx <= 0 || r <= 0 {
		return nil, fmt.Errorf("qwen4: invalid QSA state")
	}
	qRaw, err := m.mm(lw.IndexerQProj, h) // [nIdx*idxDim, T]
	if err != nil {
		return nil, err
	}
	qIdx := compute.NewF32(idxDim, nIdx, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nIdx; hh++ {
			base := hh*idxDim + t*nIdx*idxDim
			for d := 0; d < idxDim; d++ {
				qIdx.F32[d+hh*idxDim+t*nIdx*idxDim] = qRaw.F32[base+d]
			}
		}
	}
	qIdx = compute.RMSNorm(qIdx, lw.IndexerQNorm, cfg.RmsEps)
	nDims := cfg.NRot
	if nDims > idxDim {
		nDims = idxDim
	}
	qIdx, err = compute.RoPENeoX(qIdx, positions, cfg.RopeTheta, nDims)
	if err != nil {
		return nil, err
	}

	nGroups := len(qsa.pooled) / idxDim
	budget := cfg.IndexerTopK / r
	if budget <= 0 {
		budget = 1
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	invIdx := float32(1 / math.Sqrt(float64(idxDim)))
	out := compute.NewF32(hd, nHead, T)
	scores := make([]float32, nGroups)
	order := make([]int, nGroups)

	for i := 0; i < T; i++ {
		p := int(positions[i])
		nComplete := p / r
		if nComplete > nGroups {
			nComplete = nGroups
		}
		for g := 0; g < nComplete; g++ {
			var sum float32
			for hh := 0; hh < nIdx; hh++ {
				var dot float32
				for d := 0; d < idxDim; d++ {
					dot += qIdx.F32[d+hh*idxDim+i*nIdx*idxDim] * qsa.pooled[g*idxDim+d]
				}
				if dot > 0 {
					sum += dot
				}
			}
			scores[g] = sum * invIdx
			order[g] = g
		}
		for g := nComplete; g < nGroups; g++ {
			scores[g] = float32(math.Inf(-1))
		}
		sort.Slice(order[:nComplete], func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
		keep := budget
		if keep > nComplete {
			keep = nComplete
		}
		sel := make([]int, 0, keep*r+r)
		for k := 0; k < keep; k++ {
			g := order[k]
			for j := 0; j < r; j++ {
				sel = append(sel, g*r+j)
			}
		}
		tailStart := nComplete * r
		for idx := tailStart; idx < p; idx++ {
			sel = append(sel, idx)
		}
		if len(sel) == 0 {
			continue
		}
		nSel := len(sel)
		kk := compute.NewF32(hd, nKV, nSel)
		vv := compute.NewF32(hd, nKV, nSel)
		for j, idx := range sel {
			if idx < 0 || idx >= kc.Ne(2) {
				continue
			}
			for hh := 0; hh < nKV; hh++ {
				copy(kk.F32[j*hd*nKV+hh*hd:j*hd*nKV+(hh+1)*hd], kc.F32[idx*hd*nKV+hh*hd:idx*hd*nKV+(hh+1)*hd])
				copy(vv.F32[j*hd*nKV+hh*hd:j*hd*nKV+(hh+1)*hd], vc.F32[idx*hd*nKV+hh*hd:idx*hd*nKV+(hh+1)*hd])
			}
		}
		qq := compute.NewF32(hd, nHead, 1)
		for hh := 0; hh < nHead; hh++ {
			copy(qq.F32[hh*hd:(hh+1)*hd], q.F32[i*nHead*hd+hh*hd:i*nHead*hd+(hh+1)*hd])
		}
		attn, err := compute.Attention(qq, kk, vv, nHead, nKV, scale, false)
		if err != nil {
			return nil, err
		}
		copy(out.F32[i*nHead*hd:(i+1)*nHead*hd], attn.F32)
	}
	return out, nil
}
