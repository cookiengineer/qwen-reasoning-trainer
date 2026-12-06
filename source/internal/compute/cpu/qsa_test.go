package cpu

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func qsaTestDims() (compute.Qwen4QSAConfig, *qwen4.Config, *qwen4.LayerWeights) {
	qc := compute.Qwen4QSAConfig{
		IdxDim: 4, NHead: 2, R: 2, NGroups: 5, SeqLen: 10,
		BlockSize: 1, Budget: 2, RotDims: 2, RopeTheta: 10000, Eps: 1e-6,
	}
	cfg := &qwen4.Config{
		NEmbd: 8, NHead: 2, NHeadKV: 1, HeadDim: 4, NRot: 2,
		IndexerNHead: 2, IndexerDim: 4, IndexerTopK: 4,
		Compress: []int{2}, RmsEps: 1e-6, RopeTheta: 10000, NVocab: 16,
	}
	lw := &qwen4.LayerWeights{
		IndexerQNorm: []float32{1, 1, 1, 1},
		IndexerKNorm: []float32{1, 1, 1, 1},
	}
	return qc, cfg, lw
}

func qsaTestRand(n int, seed uint32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*1664525 + 1013904223
		out[i] = float32(seed>>9)/float32(1<<23) - 0.5
	}
	return out
}

func TestQSAKernelsMatchReference(t *testing.T) {
	qc, cfg, lw := qsaTestDims()
	positions := make([]int32, qc.SeqLen)
	for i := range positions {
		positions[i] = int32(i)
	}
	kRaw := &compute.Tensor{Dims: []int{qc.IdxDim, qc.SeqLen}, F32: qsaTestRand(qc.IdxDim*qc.SeqLen, 3)}
	qRaw := &compute.Tensor{Dims: []int{qc.NHead * qc.IdxDim, qc.SeqLen}, F32: qsaTestRand(qc.NHead*qc.IdxDim*qc.SeqLen, 5)}
	be := New()

	kB, _ := be.Upload(kRaw)
	normB, _ := be.Upload(&compute.Tensor{Dims: []int{qc.IdxDim}, F32: []float32{1, 1, 1, 1}})
	pooledB, _ := be.Upload(compute.NewF32(qc.IdxDim, qc.NGroups))
	pooledPosB, _ := be.Upload(compute.NewF32(qc.NGroups))
	if err := be.QSAPool(kB, normB, pooledB, pooledPosB, positions, qc, 0); err != nil {
		t.Fatal(err)
	}
	pooled, _ := be.Download(pooledB)
	pooledPos, _ := be.Download(pooledPosB)

	state := qwen4.NewQSAStateDims(qc.IdxDim, qc.R)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	for i := range state.Pooled {
		if state.Pooled[i] != pooled.F32[i] {
			t.Fatalf("pooled[%d]: %g != %g", i, pooled.F32[i], state.Pooled[i])
		}
	}
	for i := range state.PooledPos {
		if float32(state.PooledPos[i]) != pooledPos.F32[i] {
			t.Fatalf("pooledPos[%d]: %g != %d", i, pooledPos.F32[i], state.PooledPos[i])
		}
	}

	qRawB, _ := be.Upload(qRaw)
	qNormB, _ := be.Upload(&compute.Tensor{Dims: []int{qc.IdxDim}, F32: []float32{1, 1, 1, 1}})
	qIdxB, _ := be.Upload(compute.NewF32(qc.IdxDim, qc.NHead, qc.SeqLen))
	if err := be.QSAPrepareQ(qRawB, qNormB, qIdxB, positions, qc); err != nil {
		t.Fatal(err)
	}
	qIdx, _ := be.Download(qIdxB)
	refQIdx, err := qwen4.PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		t.Fatal(err)
	}
	for i := range qIdx.F32 {
		if math.Abs(float64(qIdx.F32[i]-refQIdx.F32[i])) > 1e-6 {
			t.Fatalf("qIdx[%d]: %g != %g", i, qIdx.F32[i], refQIdx.F32[i])
		}
	}

	// Reference block groups with the same prepared qIdx.
	refGroups, err := qwen4.QSASelectBlockGroups(cfg, lw, state, refQIdx, positions, qc.BlockSize)
	if err != nil {
		t.Fatal(err)
	}
	scoresB, _ := be.Upload(compute.NewF32((qc.SeqLen+qc.BlockSize-1)/qc.BlockSize, qc.NGroups))
	if err := be.QSAScore(qIdxB, pooledB, scoresB, positions, qc); err != nil {
		t.Fatal(err)
	}
	groupsB, _ := be.Upload(compute.NewF32((qc.SeqLen+qc.BlockSize-1)/qc.BlockSize, qc.Budget))
	countsB, _ := be.Upload(compute.NewF32((qc.SeqLen + qc.BlockSize - 1) / qc.BlockSize))
	if err := be.QSATopK(scoresB, groupsB, countsB, qc); err != nil {
		t.Fatal(err)
	}
	groups, _ := be.Download(groupsB)
	counts, _ := be.Download(countsB)
	for b := range refGroups {
		if int(counts.F32[b]) != len(refGroups[b]) {
			t.Fatalf("block %d count %g want %d", b, counts.F32[b], len(refGroups[b]))
		}
		for k, g := range refGroups[b] {
			if int32(groups.F32[b*qc.Budget+k]) != g {
				t.Fatalf("block %d group %d: %g want %d", b, k, groups.F32[b*qc.Budget+k], g)
			}
		}
	}

	// A larger block also uses the first query as the summary.
	qc4 := qc
	qc4.BlockSize = 4
	ref4, err := qwen4.QSASelectBlockGroups(cfg, lw, state, refQIdx, positions, 4)
	if err != nil {
		t.Fatal(err)
	}
	scores4B, _ := be.Upload(compute.NewF32((qc4.SeqLen+qc4.BlockSize-1)/qc4.BlockSize, qc4.NGroups))
	if err := be.QSAScore(qIdxB, pooledB, scores4B, positions, qc4); err != nil {
		t.Fatal(err)
	}
	groups4B, _ := be.Upload(compute.NewF32((qc4.SeqLen+qc4.BlockSize-1)/qc4.BlockSize, qc4.Budget))
	counts4B, _ := be.Upload(compute.NewF32((qc4.SeqLen + qc4.BlockSize - 1) / qc4.BlockSize))
	if err := be.QSATopK(scores4B, groups4B, counts4B, qc4); err != nil {
		t.Fatal(err)
	}
	groups4, _ := be.Download(groups4B)
	counts4, _ := be.Download(counts4B)
	for b := range ref4 {
		if int(counts4.F32[b]) != len(ref4[b]) {
			t.Fatalf("block4 %d count %g want %d", b, counts4.F32[b], len(ref4[b]))
		}
		for k, g := range ref4[b] {
			if int32(groups4.F32[b*qc4.Budget+k]) != g {
				t.Fatalf("block4 %d group %d: %g want %d", b, k, groups4.F32[b*qc4.Budget+k], g)
			}
		}
	}
}
