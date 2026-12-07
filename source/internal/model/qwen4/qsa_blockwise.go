package qwen4

import (
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// QSADeviceEnabled reports whether the device pool/score/top-k path should be
// used. It is off by default during bring-up; the host selector remains the
// fallback.
func QSADeviceEnabled() bool {
	return os.Getenv("QWEN4_QSA_DEVICE") == "1"
}

// QSABlockSize returns the blockwise query-block size. The default 1 selects
// the per-query reference; QWEN4_QSA_BLOCK is a bring-up switch for the
// blockwise path.
func QSABlockSize() int {
	if v := os.Getenv("QWEN4_QSA_BLOCK"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 1
}

// QSAState is the compressed indexer state of one QSA layer. It carries the
// partial compression group across chunks, so a chunked forward can append new
// keys without re-reading the prefix.
//
// Raw holds the keys of the group currently being filled as [R,IdxDim];
// Pooled holds complete groups as [IdxDim,nGroups]. Group positions are the
// absolute position of the first key in each group and are used for RoPE.
type QSAState struct {
	IdxDim    int
	R         int
	Raw       []float32
	RawCount  int
	GroupPos  int32
	Pooled    []float32
	PooledPos []int32
}

// NewQSAState builds the state for one indexed layer.
func NewQSAState(cfg *Config, il int) *QSAState {
	return NewQSAStateDims(cfg.IndexerDim, cfg.CompressRatio(il))
}

// NewQSAStateDims builds a state with explicit dimensions.
func NewQSAStateDims(idxDim, r int) *QSAState {
	if idxDim <= 0 || r <= 0 {
		return &QSAState{}
	}
	return &QSAState{IdxDim: idxDim, R: r, Raw: make([]float32, r*idxDim)}
}

// Groups returns the number of complete compressed groups.
func (s *QSAState) Groups() int {
	if s == nil || s.IdxDim <= 0 {
		return 0
	}
	return len(s.Pooled) / s.IdxDim
}

// Clone deep-copies the state so a speculative verification branch can append
// keys without committing them to the live state.
func (s *QSAState) Clone() *QSAState {
	if s == nil {
		return nil
	}
	out := &QSAState{
		IdxDim: s.IdxDim, R: s.R, RawCount: s.RawCount, GroupPos: s.GroupPos,
		Raw:       append([]float32(nil), s.Raw...),
		Pooled:    append([]float32(nil), s.Pooled...),
		PooledPos: append([]int32(nil), s.PooledPos...),
	}
	return out
}

// AppendKeys feeds raw indexer keys [IdxDim,T] into the state and pools every R
// keys. positions are the absolute positions of the keys. The partial group is
// retained, so a group may span chunks without changing its pooled value.
func (s *QSAState) AppendKeys(cfg *Config, lw *LayerWeights, kRaw *compute.Tensor, positions []int32) error {
	if s == nil || s.IdxDim <= 0 || s.R <= 0 {
		return fmt.Errorf("qwen4: invalid QSA state")
	}
	T := len(positions)
	if len(kRaw.F32) != s.IdxDim*T {
		return fmt.Errorf("qwen4: QSA key shape %d, want %d", len(kRaw.F32), s.IdxDim*T)
	}
	nrot := cfg.NRot
	if nrot > s.IdxDim {
		nrot = s.IdxDim
	}
	for i := 0; i < T; i++ {
		if s.RawCount == 0 {
			s.GroupPos = positions[i]
		}
		copy(s.Raw[s.RawCount*s.IdxDim:(s.RawCount+1)*s.IdxDim], kRaw.F32[i*s.IdxDim:(i+1)*s.IdxDim])
		s.RawCount++
		if s.RawCount != s.R {
			continue
		}
		mean := compute.NewF32(s.IdxDim, 1, 1)
		for d := 0; d < s.IdxDim; d++ {
			var sum float32
			for j := 0; j < s.R; j++ {
				sum += s.Raw[j*s.IdxDim+d]
			}
			mean.F32[d] = sum / float32(s.R)
		}
		mean = compute.RMSNorm(mean, lw.IndexerKNorm, cfg.RmsEps)
		var err error
		mean, err = compute.RoPENeoX(mean, []int32{s.GroupPos}, cfg.RopeTheta, nrot)
		if err != nil {
			return err
		}
		s.Pooled = append(s.Pooled, mean.F32...)
		s.PooledPos = append(s.PooledPos, s.GroupPos)
		s.RawCount = 0
	}
	return nil
}

// PrepareIndexerQ rearranges, normalizes and rotates the raw indexer Q
// [IndexerNHead*IndexerDim,T]. The result is [IndexerDim,IndexerNHead,T], the
// layout used by the selectors.
func PrepareIndexerQ(cfg *Config, lw *LayerWeights, qRaw *compute.Tensor, positions []int32) (*compute.Tensor, error) {
	idxDim, nIdx := cfg.IndexerDim, cfg.IndexerNHead
	T := len(positions)
	if idxDim <= 0 || nIdx <= 0 {
		return nil, fmt.Errorf("qwen4: invalid indexer config")
	}
	if len(qRaw.F32) != idxDim*nIdx*T {
		return nil, fmt.Errorf("qwen4: QSA query shape %d, want %d", len(qRaw.F32), idxDim*nIdx*T)
	}
	qIdx := compute.NewF32(idxDim, nIdx, T)
	for t := 0; t < T; t++ {
		for h := 0; h < nIdx; h++ {
			base := h*idxDim + t*nIdx*idxDim
			for d := 0; d < idxDim; d++ {
				qIdx.F32[d+h*idxDim+t*nIdx*idxDim] = qRaw.F32[base+d]
			}
		}
	}
	qIdx = compute.RMSNorm(qIdx, lw.IndexerQNorm, cfg.RmsEps)
	nrot := cfg.NRot
	if nrot > idxDim {
		nrot = idxDim
	}
	return compute.RoPENeoX(qIdx, positions, cfg.RopeTheta, nrot)
}

func qsaBudget(cfg *Config, r int) int {
	budget := cfg.IndexerTopK / r
	if budget <= 0 {
		budget = 1
	}
	return budget
}

func qsaScoreGroups(cfg *Config, state *QSAState, qIdx *compute.Tensor, query, nComplete int, scores []float32) {
	invIdx := float32(1 / math.Sqrt(float64(state.IdxDim)))
	for g := 0; g < nComplete; g++ {
		var sum float32
		for h := 0; h < cfg.IndexerNHead; h++ {
			qbase := h*state.IdxDim + query*cfg.IndexerNHead*state.IdxDim
			pbase := g * state.IdxDim
			var dot float32
			for d := 0; d < state.IdxDim; d++ {
				dot += qIdx.F32[qbase+d] * state.Pooled[pbase+d]
			}
			if dot > 0 {
				sum += dot
			}
		}
		scores[g] = sum * invIdx
	}
}

// qsaOrder fills order[0:n] with group indices sorted by score. Ties break on
// the lower group index so selection is deterministic.
func qsaOrder(scores []float32, order []int, n int) {
	for g := 0; g < n; g++ {
		order[g] = g
	}
	sort.Slice(order[:n], func(a, b int) bool {
		ga, gb := order[a], order[b]
		if scores[ga] == scores[gb] {
			return ga < gb
		}
		return scores[ga] > scores[gb]
	})
}

// QSASelectionFromGroups expands a block's selected groups to token indices
// and appends the causal tail up to p. The local window, when non-zero, adds
// the most recent tokens up to p without duplicating the group/tail entries.
func QSASelectionFromGroups(r int, groups []int32, nComplete, p, localWindow int) []int32 {
	if r <= 0 || p < 0 {
		return nil
	}
	sel := make([]int32, 0, len(groups)*r+r+localWindow)
	for _, g := range groups {
		base := int(g) * r
		for j := 0; j < r; j++ {
			sel = append(sel, int32(base+j))
		}
	}
	for idx := nComplete * r; idx < p; idx++ {
		sel = append(sel, int32(idx))
	}
	if localWindow > 0 && p > 0 {
		start := p - localWindow
		if start < 0 {
			start = 0
		}
		seen := make(map[int32]struct{}, len(sel))
		for _, idx := range sel {
			seen[idx] = struct{}{}
		}
		for idx := start; idx < p; idx++ {
			v := int32(idx)
			if _, ok := seen[v]; ok {
				continue
			}
			sel = append(sel, v)
		}
	}
	return sel
}

// qsaSelection expands the selected groups and appends the causal tail up to p.
// nComplete is the number of complete groups visible to the block summary.
func qsaSelection(state *QSAState, order []int, keep, nComplete, p, localWindow int) []int32 {
	groups := make([]int32, keep)
	for k := 0; k < keep; k++ {
		groups[k] = int32(order[k])
	}
	return QSASelectionFromGroups(state.R, groups, nComplete, p, localWindow)
}

// QSASelectPerQuery is the reference selector: every query chooses its own
// top-k compressed groups. It reproduces the original correctness-first path.
func QSASelectPerQuery(cfg *Config, lw *LayerWeights, state *QSAState, qIdx *compute.Tensor, positions []int32, localWindow int) ([][]int32, error) {
	if state == nil || state.IdxDim <= 0 || state.R <= 0 {
		return nil, fmt.Errorf("qwen4: invalid QSA state")
	}
	T := len(positions)
	nGroups := state.Groups()
	budget := qsaBudget(cfg, state.R)
	scores := make([]float32, nGroups)
	order := make([]int, nGroups)
	out := make([][]int32, T)
	for i := 0; i < T; i++ {
		p := int(positions[i])
		nComplete := p / state.R
		if nComplete > nGroups {
			nComplete = nGroups
		}
		qsaScoreGroups(cfg, state, qIdx, i, nComplete, scores)
		qsaOrder(scores, order, nComplete)
		keep := budget
		if keep > nComplete {
			keep = nComplete
		}
		out[i] = qsaSelection(state, order, keep, nComplete, p, localWindow)
	}
	return out, nil
}

// QSASelectBlockwise selects groups once per query block using the first query
// as the block summary. The selected groups are shared by the block; each query
// still receives its own causal tail from the block cutoff to its position.
//
// Block size 1 is exactly the per-query selector, which is the reference used
// by the parity tests.
func QSASelectBlockwise(cfg *Config, lw *LayerWeights, state *QSAState, qIdx *compute.Tensor, positions []int32, blockSize, localWindow int) ([][]int32, error) {
	if state == nil || state.IdxDim <= 0 || state.R <= 0 {
		return nil, fmt.Errorf("qwen4: invalid QSA state")
	}
	if blockSize < 1 {
		blockSize = 1
	}
	T := len(positions)
	nGroups := state.Groups()
	budget := qsaBudget(cfg, state.R)
	scores := make([]float32, nGroups)
	order := make([]int, nGroups)
	out := make([][]int32, T)
	for b0 := 0; b0 < T; b0 += blockSize {
		b1 := b0 + blockSize
		if b1 > T {
			b1 = T
		}
		p0 := int(positions[b0])
		nComplete := p0 / state.R
		if nComplete > nGroups {
			nComplete = nGroups
		}
		qsaScoreGroups(cfg, state, qIdx, b0, nComplete, scores)
		qsaOrder(scores, order, nComplete)
		keep := budget
		if keep > nComplete {
			keep = nComplete
		}
		for i := b0; i < b1; i++ {
			out[i] = qsaSelection(state, order, keep, nComplete, int(positions[i]), localWindow)
		}
	}
	return out, nil
}

// QSASelectBlockGroups returns the selected group indices for each query
// block. It is the direct reference for the device qsa_topk output.
func QSASelectBlockGroups(cfg *Config, lw *LayerWeights, state *QSAState, qIdx *compute.Tensor, positions []int32, blockSize int) ([][]int32, error) {
	if state == nil || state.IdxDim <= 0 || state.R <= 0 {
		return nil, fmt.Errorf("qwen4: invalid QSA state")
	}
	if blockSize < 1 {
		blockSize = 1
	}
	T := len(positions)
	nGroups := state.Groups()
	budget := qsaBudget(cfg, state.R)
	scores := make([]float32, nGroups)
	order := make([]int, nGroups)
	nBlocks := (T + blockSize - 1) / blockSize
	out := make([][]int32, nBlocks)
	for b := 0; b < nBlocks; b++ {
		b0 := b * blockSize
		p0 := int(positions[b0])
		nComplete := p0 / state.R
		if nComplete > nGroups {
			nComplete = nGroups
		}
		qsaScoreGroups(cfg, state, qIdx, b0, nComplete, scores)
		qsaOrder(scores, order, nComplete)
		keep := budget
		if keep > nComplete {
			keep = nComplete
		}
		groups := make([]int32, keep)
		for k := 0; k < keep; k++ {
			groups[k] = int32(order[k])
		}
		out[b] = groups
	}
	return out, nil
}

// AttentionSelected runs attention over the selected absolute positions for
// each query. q is [hd,nHead,T]; kc/vc are [hd,nKV,total]; the result is
// [hd,nHead,T].
func AttentionSelected(q, kc, vc *compute.Tensor, sel [][]int32, nHead, nKV, hd int, scale float32) (*compute.Tensor, error) {
	T := q.Ne(2)
	total := kc.Ne(2)
	out := compute.NewF32(hd, nHead, T)
	for i := 0; i < T; i++ {
		if i >= len(sel) || len(sel[i]) == 0 {
			continue
		}
		idxs := make([]int32, 0, len(sel[i]))
		for _, idx := range sel[i] {
			if idx >= 0 && int(idx) < total {
				idxs = append(idxs, idx)
			}
		}
		if len(idxs) == 0 {
			continue
		}
		nSel := len(idxs)
		kk := compute.NewF32(hd, nKV, nSel)
		vv := compute.NewF32(hd, nKV, nSel)
		for j, idx := range idxs {
			for h := 0; h < nKV; h++ {
				copy(kk.F32[j*hd*nKV+h*hd:j*hd*nKV+(h+1)*hd], kc.F32[int(idx)*hd*nKV+h*hd:int(idx)*hd*nKV+(h+1)*hd])
				copy(vv.F32[j*hd*nKV+h*hd:j*hd*nKV+(h+1)*hd], vc.F32[int(idx)*hd*nKV+h*hd:int(idx)*hd*nKV+(h+1)*hd])
			}
		}
		qq := compute.NewF32(hd, nHead, 1)
		for h := 0; h < nHead; h++ {
			copy(qq.F32[h*hd:(h+1)*hd], q.F32[i*nHead*hd+h*hd:i*nHead*hd+(h+1)*hd])
		}
		attn, err := compute.Attention(qq, kk, vv, nHead, nKV, scale, false)
		if err != nil {
			return nil, err
		}
		copy(out.F32[i*nHead*hd:(i+1)*nHead*hd], attn.F32)
	}
	return out, nil
}

// QSAStateSnapshot is a host-side, checkpointable copy of one QSA layer state.
type QSAStateSnapshot struct {
	IdxDim    int
	R         int
	RawCount  int
	GroupPos  int32
	Raw       []float32
	Pooled    []float32
	PooledPos []int32
}

// Snapshot deep-copies the state for checkpointing or continuation.
func (s *QSAState) Snapshot() QSAStateSnapshot {
	if s == nil {
		return QSAStateSnapshot{}
	}
	return QSAStateSnapshot{
		IdxDim: s.IdxDim, R: s.R, RawCount: s.RawCount, GroupPos: s.GroupPos,
		Raw:       append([]float32(nil), s.Raw...),
		Pooled:    append([]float32(nil), s.Pooled...),
		PooledPos: append([]int32(nil), s.PooledPos...),
	}
}

// RestoreQSAState rebuilds a state from a snapshot.
func RestoreQSAState(d QSAStateSnapshot) *QSAState {
	s := &QSAState{
		IdxDim: d.IdxDim, R: d.R, RawCount: d.RawCount, GroupPos: d.GroupPos,
		Raw:       append([]float32(nil), d.Raw...),
		Pooled:    append([]float32(nil), d.Pooled...),
		PooledPos: append([]int32(nil), d.PooledPos...),
	}
	if s.IdxDim > 0 && s.R > 0 && len(s.Raw) != s.R*s.IdxDim {
		s.Raw = make([]float32, s.R*s.IdxDim)
		s.RawCount = 0
	}
	return s
}

// QSASuperSize returns how many compression groups form one hierarchy
// super-group. QWEN4_QSA_SUPER overrides the default of 64.
func QSASuperSize() int {
	if v := os.Getenv("QWEN4_QSA_SUPER"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 64
}

// QSAHierarchyEnabledFor selects super-group selection. QWEN4_QSA_HIER=1/0
// forces it; by default it activates once enough groups exist for the scan to
// dominate.
func QSAHierarchyEnabledFor(nGroups int) bool {
	switch os.Getenv("QWEN4_QSA_HIER") {
	case "1":
		return true
	case "0":
		return false
	}
	return nGroups > 8192
}

// QSASuperBudget returns how many super-groups a block keeps. The default is
// the minimum needed to cover the group budget.
func QSASuperBudget(budget, superSize int) int {
	if superSize < 1 {
		superSize = 1
	}
	n := (budget + superSize - 1) / superSize
	if n < 1 {
		n = 1
	}
	if v := os.Getenv("QWEN4_QSA_SUPER_BUDGET"); v != "" {
		if k, err := strconv.Atoi(v); err == nil && k > 0 {
			n = k
		}
	}
	return n
}
