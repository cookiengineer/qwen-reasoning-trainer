package qwen4

import (
	"reflect"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

func qsaTestConfig() (*Config, *LayerWeights) {
	cfg := &Config{
		NEmbd: 8, NHead: 2, NHeadKV: 1, HeadDim: 4, NRot: 2,
		IndexerNHead: 2, IndexerDim: 4, IndexerTopK: 4,
		Compress: []int{2}, RmsEps: 1e-6, RopeTheta: 10000,
		NVocab: 16,
	}
	lw := &LayerWeights{
		IndexerQNorm: []float32{1, 1, 1, 1},
		IndexerKNorm: []float32{1, 1, 1, 1},
	}
	return cfg, lw
}

func qsaRand(n int, seed uint32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*1664525 + 1013904223
		out[i] = float32(seed>>9)/float32(1<<23) - 0.5
	}
	return out
}

func qsaSeq(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(i)
	}
	return out
}

func qsaSelectionEqual(a, b [][]int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !reflect.DeepEqual(a[i], b[i]) {
			return false
		}
	}
	return true
}

// TestQSABlockwiseMatchesPerQuery verifies that block size 1 is exactly the
// per-query reference, and that every larger block stays causal and unique.
func TestQSABlockwiseMatchesPerQuery(t *testing.T) {
	cfg, lw := qsaTestConfig()
	const T = 11
	positions := qsaSeq(T)
	qRaw := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T}, F32: qsaRand(cfg.IndexerNHead*cfg.IndexerDim*T, 3)}
	kRaw := &compute.Tensor{Dims: []int{cfg.IndexerDim, T}, F32: qsaRand(cfg.IndexerDim*T, 7)}
	qIdx, err := PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		t.Fatal(err)
	}
	state := NewQSAState(cfg, 0)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	perQuery, err := QSASelectPerQuery(cfg, lw, state, qIdx, positions, 0)
	if err != nil {
		t.Fatal(err)
	}
	block1, err := QSASelectBlockwise(cfg, lw, state, qIdx, positions, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(perQuery, block1) {
		t.Fatalf("block size 1 differs from per-query selection")
	}
	block4, err := QSASelectBlockwise(cfg, lw, state, qIdx, positions, 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, sel := range block4 {
		seen := map[int32]bool{}
		for _, idx := range sel {
			if idx < 0 || int(idx) >= i {
				t.Fatalf("query %d selected non-causal index %d", i, idx)
			}
			if seen[idx] {
				t.Fatalf("query %d selected duplicate index %d", i, idx)
			}
			seen[idx] = true
		}
	}
	// The first query of each block uses the same summary as the per-query
	// selector, so its selection must match exactly.
	for b0 := 0; b0 < T; b0 += 4 {
		if !reflect.DeepEqual(block4[b0], perQuery[b0]) {
			t.Fatalf("block %d first query differs from per-query", b0)
		}
	}
	again, err := QSASelectBlockwise(cfg, lw, state, qIdx, positions, 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(block4, again) {
		t.Fatal("blockwise selection is not deterministic")
	}
}

// TestQSAChunkedState checks that append-only chunking preserves pooled groups
// and selections relative to a single pass.
func TestQSAChunkedState(t *testing.T) {
	cfg, lw := qsaTestConfig()
	const T, C = 11, 5
	positions := qsaSeq(T)
	qRaw := make([]float32, cfg.IndexerNHead*cfg.IndexerDim*T)
	copy(qRaw, qsaRand(len(qRaw), 11))
	kRaw := make([]float32, cfg.IndexerDim*T)
	copy(kRaw, qsaRand(len(kRaw), 13))

	fullState := NewQSAState(cfg, 0)
	fullQ := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T}, F32: qRaw}
	fullK := &compute.Tensor{Dims: []int{cfg.IndexerDim, T}, F32: kRaw}
	if err := fullState.AppendKeys(cfg, lw, fullK, positions); err != nil {
		t.Fatal(err)
	}
	fullQIdx, err := PrepareIndexerQ(cfg, lw, fullQ, positions)
	if err != nil {
		t.Fatal(err)
	}
	fullSel, err := QSASelectPerQuery(cfg, lw, fullState, fullQIdx, positions, 0)
	if err != nil {
		t.Fatal(err)
	}

	firstState := NewQSAState(cfg, 0)
	firstQ := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, C}, F32: qRaw[:C*cfg.IndexerNHead*cfg.IndexerDim]}
	firstK := &compute.Tensor{Dims: []int{cfg.IndexerDim, C}, F32: kRaw[:C*cfg.IndexerDim]}
	if err := firstState.AppendKeys(cfg, lw, firstK, positions[:C]); err != nil {
		t.Fatal(err)
	}
	firstQIdx, err := PrepareIndexerQ(cfg, lw, firstQ, positions[:C])
	if err != nil {
		t.Fatal(err)
	}
	firstSel, err := QSASelectPerQuery(cfg, lw, firstState, firstQIdx, positions[:C], 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(firstSel, fullSel[:C]) {
		t.Fatal("first chunk selection differs from single pass")
	}

	secondState := firstState.Clone()
	secondQ := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T - C}, F32: qRaw[C*cfg.IndexerNHead*cfg.IndexerDim:]}
	secondK := &compute.Tensor{Dims: []int{cfg.IndexerDim, T - C}, F32: kRaw[C*cfg.IndexerDim:]}
	if err := secondState.AppendKeys(cfg, lw, secondK, positions[C:]); err != nil {
		t.Fatal(err)
	}
	secondQIdx, err := PrepareIndexerQ(cfg, lw, secondQ, positions[C:])
	if err != nil {
		t.Fatal(err)
	}
	secondSel, err := QSASelectPerQuery(cfg, lw, secondState, secondQIdx, positions[C:], 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(secondSel, fullSel[C:]) {
		t.Fatal("second chunk selection differs from single pass")
	}
	if !reflect.DeepEqual(secondState.Pooled, fullState.Pooled) {
		t.Fatal("chunked pooled groups differ from single pass")
	}
	if !reflect.DeepEqual(secondState.PooledPos, fullState.PooledPos) {
		t.Fatal("chunked group positions differ from single pass")
	}
}

// TestQSACausality checks that future keys and future queries cannot change an
// earlier selection.
func TestQSABlockwiseCausality(t *testing.T) {
	cfg, lw := qsaTestConfig()
	const T, P = 12, 6
	positions := qsaSeq(T)
	qRaw := make([]float32, cfg.IndexerNHead*cfg.IndexerDim*T)
	copy(qRaw, qsaRand(len(qRaw), 17))
	kRaw := make([]float32, cfg.IndexerDim*T)
	copy(kRaw, qsaRand(len(kRaw), 19))

	state := NewQSAState(cfg, 0)
	prefixK := &compute.Tensor{Dims: []int{cfg.IndexerDim, P}, F32: kRaw[:P*cfg.IndexerDim]}
	if err := state.AppendKeys(cfg, lw, prefixK, positions[:P]); err != nil {
		t.Fatal(err)
	}
	prefixQ := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, P}, F32: qRaw[:P*cfg.IndexerNHead*cfg.IndexerDim]}
	prefixQIdx, err := PrepareIndexerQ(cfg, lw, prefixQ, positions[:P])
	if err != nil {
		t.Fatal(err)
	}
	before, err := QSASelectPerQuery(cfg, lw, state, prefixQIdx, positions[:P], 0)
	if err != nil {
		t.Fatal(err)
	}
	futureK := &compute.Tensor{Dims: []int{cfg.IndexerDim, T - P}, F32: kRaw[P*cfg.IndexerDim:]}
	if err := state.AppendKeys(cfg, lw, futureK, positions[P:]); err != nil {
		t.Fatal(err)
	}
	after, err := QSASelectPerQuery(cfg, lw, state, prefixQIdx, positions[:P], 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(before, after) {
		t.Fatal("appending future keys changed an earlier selection")
	}

	fullState := NewQSAState(cfg, 0)
	fullK := &compute.Tensor{Dims: []int{cfg.IndexerDim, T}, F32: kRaw}
	if err := fullState.AppendKeys(cfg, lw, fullK, positions); err != nil {
		t.Fatal(err)
	}
	fullQIdx, err := PrepareIndexerQ(cfg, lw, &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T}, F32: qRaw}, positions)
	if err != nil {
		t.Fatal(err)
	}
	full, err := QSASelectPerQuery(cfg, lw, fullState, fullQIdx, positions, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !qsaSelectionEqual(before, full[:P]) {
		t.Fatal("prefix selection differs from the full sequence")
	}
}

// TestQSAAttentionChunked checks that the reference attention over a chunk
// equals the corresponding columns of the single-pass output.
func TestQSAAttentionChunked(t *testing.T) {
	cfg, lw := qsaTestConfig()
	const T, C = 10, 4
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	positions := qsaSeq(T)
	qRaw := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T}, F32: qsaRand(cfg.IndexerNHead*cfg.IndexerDim*T, 23)}
	kRaw := &compute.Tensor{Dims: []int{cfg.IndexerDim, T}, F32: qsaRand(cfg.IndexerDim*T, 29)}
	qIdx, err := PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		t.Fatal(err)
	}
	state := NewQSAState(cfg, 0)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	sel, err := QSASelectPerQuery(cfg, lw, state, qIdx, positions, 0)
	if err != nil {
		t.Fatal(err)
	}
	q := &compute.Tensor{Dims: []int{hd, nHead, T}, F32: qsaRand(hd*nHead*T, 31)}
	kc := &compute.Tensor{Dims: []int{hd, nKV, T}, F32: qsaRand(hd*nKV*T, 37)}
	vc := &compute.Tensor{Dims: []int{hd, nKV, T}, F32: qsaRand(hd*nKV*T, 41)}
	full, err := AttentionSelected(q, kc, vc, sel, nHead, nKV, hd, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	chunkQ := &compute.Tensor{Dims: []int{hd, nHead, T - C}, F32: q.F32[C*hd*nHead:]}
	chunk, err := AttentionSelected(chunkQ, kc, vc, sel[C:], nHead, nKV, hd, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	for i := range chunk.F32 {
		if chunk.F32[i] != full.F32[C*hd*nHead+i] {
			t.Fatalf("chunk attention elem %d: %g != %g", i, chunk.F32[i], full.F32[C*hd*nHead+i])
		}
	}
}

// TestQSAStateSnapshot checks that snapshot/restore is lossless across a chunk
// boundary, including a partial compression group.
func TestQSAStateSnapshot(t *testing.T) {
	cfg, lw := qsaTestConfig()
	positions := qsaSeq(12)
	kRaw := &compute.Tensor{Dims: []int{cfg.IndexerDim, 12}, F32: qsaRand(cfg.IndexerDim*12, 71)}
	const split = 5 // mid-group for r=2
	first := &compute.Tensor{Dims: []int{cfg.IndexerDim, split}, F32: kRaw.F32[:split*cfg.IndexerDim]}
	second := &compute.Tensor{Dims: []int{cfg.IndexerDim, 12 - split}, F32: kRaw.F32[split*cfg.IndexerDim:]}

	live := NewQSAState(cfg, 0)
	if err := live.AppendKeys(cfg, lw, first, positions[:split]); err != nil {
		t.Fatal(err)
	}
	snap := live.Snapshot()
	restored := RestoreQSAState(snap)
	if err := live.AppendKeys(cfg, lw, second, positions[split:]); err != nil {
		t.Fatal(err)
	}
	if err := restored.AppendKeys(cfg, lw, second, positions[split:]); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(live.Pooled, restored.Pooled) || !reflect.DeepEqual(live.PooledPos, restored.PooledPos) {
		t.Fatal("restored state differs from the live continuation")
	}
	single := NewQSAState(cfg, 0)
	if err := single.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(single.Pooled, live.Pooled) || !reflect.DeepEqual(single.PooledPos, live.PooledPos) {
		t.Fatal("chunked state differs from single pass")
	}
}
