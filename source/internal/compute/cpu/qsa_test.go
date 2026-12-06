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

func TestQSASelectedAttention(t *testing.T) {
	const hd, nHead, nKV, T = 4, 2, 1, 5
	sel := [][]int32{{0}, {0, 1}, {1, 2, 3}, {0, 3}, {2, 4}}
	var selIdx []float32
	selOff := make([]float32, T+1)
	for i := range sel {
		selIdx = append(selIdx, float32Slice(sel[i])...)
		selOff[i+1] = float32(len(selIdx))
	}
	total := len(selIdx)
	q := &compute.Tensor{Dims: []int{hd, nHead, T}, F32: qsaTestRand(hd*nHead*T, 51)}
	kc := &compute.Tensor{Dims: []int{hd, nKV, T}, F32: qsaTestRand(hd*nKV*T, 53)}
	vc := &compute.Tensor{Dims: []int{hd, nKV, T}, F32: qsaTestRand(hd*nKV*T, 55)}
	cfg := compute.Qwen4QSAConfig{HeadDim: hd, NHead: nHead, NHeadKV: nKV, SeqLen: T, TotalSel: total, MaxSel: total}
	be := New()
	up := func(tn *compute.Tensor) compute.Buffer {
		b, err := be.Upload(tn)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	qb, kcb, vcb := up(q), up(kc), up(vc)
	idxB, _ := be.Upload(&compute.Tensor{Dims: []int{total}, F32: selIdx})
	offB, _ := be.Upload(&compute.Tensor{Dims: []int{T + 1}, F32: selOff})
	kSelB, _ := be.Upload(compute.NewF32(hd, nKV, total))
	vSelB, _ := be.Upload(compute.NewF32(hd, nKV, total))
	if err := be.QSAGather(kcb, vcb, idxB, offB, kSelB, vSelB, cfg); err != nil {
		t.Fatal(err)
	}
	outB, _ := be.Upload(compute.NewF32(hd, nHead, T))
	if err := be.QSAAttn(qb, kSelB, vSelB, offB, outB, cfg, 0.5); err != nil {
		t.Fatal(err)
	}
	out, _ := be.Download(outB)
	want, err := qwen4.AttentionSelected(q, kc, vc, sel, nHead, nKV, hd, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	for i := range out.F32 {
		if math.Abs(float64(out.F32[i]-want.F32[i])) > 1e-5 {
			t.Fatalf("attn[%d]: %g != %g", i, out.F32[i], want.F32[i])
		}
	}

	dOut := &compute.Tensor{Dims: []int{hd, nHead, T}, F32: qsaTestRand(hd*nHead*T, 57)}
	dOutB := up(dOut)
	dQB, _ := be.Upload(compute.NewF32(hd, nHead, T))
	dKSelB, _ := be.Upload(compute.NewF32(hd, nKV, total))
	dVSelB, _ := be.Upload(compute.NewF32(hd, nKV, total))
	if err := be.QSAAttnBack(qb, kSelB, vSelB, offB, dOutB, dQB, dKSelB, dVSelB, cfg, 0.5); err != nil {
		t.Fatal(err)
	}
	dKB, _ := be.Upload(compute.NewF32(hd, nKV, T))
	dVB, _ := be.Upload(compute.NewF32(hd, nKV, T))
	if err := be.QSAScatter(idxB, offB, dKSelB, dVSelB, dKB, dVB, cfg); err != nil {
		t.Fatal(err)
	}
	dQ, _ := be.Download(dQB)
	dK, _ := be.Download(dKB)
	dV, _ := be.Download(dVB)

	obj := func(qv, kv, vv []float32) float64 {
		qt := &compute.Tensor{Dims: q.Dims, F32: qv}
		kt := &compute.Tensor{Dims: kc.Dims, F32: kv}
		vt := &compute.Tensor{Dims: vc.Dims, F32: vv}
		o, err := qwen4.AttentionSelected(qt, kt, vt, sel, nHead, nKV, hd, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i, v := range o.F32 {
			sum += float64(v) * float64(dOut.F32[i])
		}
		return sum
	}
	eps := float32(1e-3)
	check := func(name string, idx int, analytic float32, base []float32, fn func([]float32) float64) {
		v := append([]float32(nil), base...)
		v[idx] += eps
		fp := fn(v)
		v[idx] = base[idx] - eps
		fm := fn(v)
		num := (fp - fm) / (2 * float64(eps))
		if math.Abs(num-float64(analytic)) > 3e-2*math.Max(1, math.Abs(num)) {
			t.Fatalf("%s[%d]: analytic %g numeric %g", name, idx, analytic, num)
		}
	}
	for _, idx := range []int{0, len(q.F32) / 2, len(q.F32) - 1} {
		check("q", idx, dQ.F32[idx], q.F32, func(v []float32) float64 { return obj(v, kc.F32, vc.F32) })
	}
	for _, idx := range []int{0, len(kc.F32) / 2, len(kc.F32) - 1} {
		check("k", idx, dK.F32[idx], kc.F32, func(v []float32) float64 { return obj(q.F32, v, vc.F32) })
	}
	for _, idx := range []int{0, len(vc.F32) / 2, len(vc.F32) - 1} {
		check("v", idx, dV.F32[idx], vc.F32, func(v []float32) float64 { return obj(q.F32, kc.F32, v) })
	}
}

func float32Slice(v []int32) []float32 {
	out := make([]float32, len(v))
	for i := range v {
		out[i] = float32(v[i])
	}
	return out
}

func TestQSAChunkPool(t *testing.T) {
	qc, cfg, lw := qsaTestDims()
	const T, split = 11, 3
	qc.SeqLen = T
	qc.NGroups = 6
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	kRaw := &compute.Tensor{Dims: []int{qc.IdxDim, T}, F32: qsaTestRand(qc.IdxDim*T, 8)}
	be := New()
	normB, _ := be.Upload(&compute.Tensor{Dims: []int{qc.IdxDim}, F32: []float32{1, 1, 1, 1}})
	rawB, _ := be.Upload(compute.NewF32(qc.IdxDim, qc.R))
	pooledB, _ := be.Upload(compute.NewF32(qc.IdxDim, qc.NGroups))
	posB, _ := be.Upload(compute.NewF32(qc.NGroups))

	c1 := qc
	c1.SeqLen = split
	k1 := &compute.Tensor{Dims: []int{qc.IdxDim, split}, F32: kRaw.F32[:split*qc.IdxDim]}
	k1B, _ := be.Upload(k1)
	nRaw, gPos, err := be.QSAPoolChunk(k1B, normB, rawB, pooledB, posB, positions[:split], c1, 0, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	baseGroups := (0 + split) / qc.R
	if nRaw != split%qc.R || gPos != positions[split-nRaw] {
		t.Fatalf("first chunk raw=%d pos=%d", nRaw, gPos)
	}
	c2 := qc
	c2.SeqLen = T - split
	k2 := &compute.Tensor{Dims: []int{qc.IdxDim, T - split}, F32: kRaw.F32[split*qc.IdxDim:]}
	k2B, _ := be.Upload(k2)
	nRaw, gPos, err = be.QSAPoolChunk(k2B, normB, rawB, pooledB, posB, positions[split:], c2, baseGroups, nRaw, gPos)
	if err != nil {
		t.Fatal(err)
	}
	totalGroups := (split + (T - split)) / qc.R
	if nRaw != T%qc.R || (nRaw > 0 && gPos != positions[T-nRaw]) {
		t.Fatalf("second chunk raw=%d pos=%d", nRaw, gPos)
	}
	pooled, _ := be.Download(pooledB)
	pooledPos, _ := be.Download(posB)
	raw, _ := be.Download(rawB)
	state := qwen4.NewQSAStateDims(qc.IdxDim, qc.R)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		t.Fatal(err)
	}
	if totalGroups != state.Groups() {
		t.Fatalf("groups %d want %d", totalGroups, state.Groups())
	}
	for i := 0; i < totalGroups*qc.IdxDim; i++ {
		if pooled.F32[i] != state.Pooled[i] {
			t.Fatalf("pooled[%d]: %g != %g", i, pooled.F32[i], state.Pooled[i])
		}
	}
	for i := 0; i < totalGroups; i++ {
		if pooledPos.F32[i] != float32(state.PooledPos[i]) {
			t.Fatalf("pooledPos[%d]: %g != %d", i, pooledPos.F32[i], state.PooledPos[i])
		}
	}
	if nRaw > 0 {
		for i := 0; i < nRaw*qc.IdxDim; i++ {
			if raw.F32[i] != state.Raw[i] {
				t.Fatalf("raw[%d]: %g != %g", i, raw.F32[i], state.Raw[i])
			}
		}
	}
}
