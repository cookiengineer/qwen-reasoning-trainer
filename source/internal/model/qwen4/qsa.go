package qwen4

import (
	"fmt"
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// qsaAppendKeys feeds the raw indexer keys of the current chunk into the
// compressed-group state. It must run for every full layer, even when the
// short-context dense attention path is used, so the cache is ready when the
// sequence crosses the indexer budget.
func (m *Model) qsaAppendKeys(lw *LayerWeights, h *compute.Tensor, positions []int32, st *State, il int) error {
	qsa := st.QSA[il]
	if qsa == nil || lw.IndexerKProj == nil {
		return nil
	}
	kRaw, err := m.mm(lw.IndexerKProj, h)
	if err != nil {
		return err
	}
	return qsa.AppendKeys(m.Cfg, lw, kRaw, positions)
}

// qsaAttention runs the selected-block attention for a full layer. The complete
// groups are selected by the indexer score; the incomplete tail of the current
// group is always kept.
func (m *Model) qsaAttention(lw *LayerWeights, h *compute.Tensor, positions []int32, st *State, il int, q, kc, vc *compute.Tensor, nHead, nKV, hd, T int) (*compute.Tensor, error) {
	cfg := m.Cfg
	qsa := st.QSA[il]
	if qsa == nil || lw.IndexerQProj == nil {
		return nil, fmt.Errorf("qwen4: invalid QSA state")
	}
	qRaw, err := m.mm(lw.IndexerQProj, h)
	if err != nil {
		return nil, err
	}
	qIdx, err := PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		return nil, err
	}
	block := QSABlockSize()
	var sel [][]int32
	if block > 1 {
		sel, err = QSASelectBlockwise(cfg, lw, qsa, qIdx, positions, block, 0)
	} else {
		sel, err = QSASelectPerQuery(cfg, lw, qsa, qIdx, positions, 0)
	}
	if err != nil {
		return nil, err
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	return AttentionSelected(q, kc, vc, sel, nHead, nKV, hd, scale)
}
