package train

import (
	"reflect"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func qsaTrainConfig() (*qwen4.Config, *qwen4.LayerWeights, int) {
	cfg := &qwen4.Config{
		NEmbd: 8, NHead: 2, NHeadKV: 1, HeadDim: 4, NRot: 2,
		IndexerNHead: 2, IndexerDim: 4, IndexerTopK: 4,
		Compress: []int{2}, RmsEps: 1e-6, RopeTheta: 10000, NVocab: 16,
	}
	lw := &qwen4.LayerWeights{
		IndexerQNorm: []float32{1, 1, 1, 1},
		IndexerKNorm: []float32{1, 1, 1, 1},
	}
	return cfg, lw, cfg.CompressRatio(0)
}

func qsaTrainRand(n int, seed uint32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*1664525 + 1013904223
		out[i] = float32(seed>>9)/float32(1<<23) - 0.5
	}
	return out
}

func TestQsaSelectForLayerMatchesReference(t *testing.T) {
	cfg, lw, r := qsaTrainConfig()
	const T = 11
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	qRaw := &compute.Tensor{Dims: []int{cfg.IndexerNHead * cfg.IndexerDim, T}, F32: qsaTrainRand(cfg.IndexerNHead*cfg.IndexerDim*T, 43)}
	kRaw := &compute.Tensor{Dims: []int{cfg.IndexerDim, T}, F32: qsaTrainRand(cfg.IndexerDim*T, 47)}

	want, err := qsaSelectForLayer(cfg, lw, r, qRaw, kRaw, positions)
	if err != nil {
		t.Fatal(err)
	}
	state := qwen4.NewQSAStateDims(cfg.IndexerDim, r)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	qIdx, err := qwen4.PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		t.Fatal(err)
	}
	perQuery, err := qwen4.QSASelectPerQuery(cfg, lw, state, qIdx, positions, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(want, perQuery) {
		t.Fatal("training selector differs from the shared per-query reference")
	}
	block1, err := qwen4.QSASelectBlockwise(cfg, lw, state, qIdx, positions, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(want, block1) {
		t.Fatal("block size 1 differs from the training selector")
	}
	block4, err := qwen4.QSASelectBlockwise(cfg, lw, state, qIdx, positions, 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, sel := range block4 {
		seen := map[int32]bool{}
		for _, idx := range sel {
			if idx < 0 || int(idx) >= i {
				t.Fatalf("blockwise query %d selected non-causal %d", i, idx)
			}
			if seen[idx] {
				t.Fatalf("blockwise query %d selected duplicate %d", i, idx)
			}
			seen[idx] = true
		}
	}
}
