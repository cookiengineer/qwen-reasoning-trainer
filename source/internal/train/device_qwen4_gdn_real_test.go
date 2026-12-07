package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func realTestWeight(dims ...int) *qwen38.Weight {
	n := 1
	for _, d := range dims {
		n *= d
	}
	f := make([]float32, n)
	for i := range f {
		f[i] = float32((i%17)-8) * 0.001
	}
	return qwen38.NewWeightF32(dims, f)
}

func TestDeviceQwen4GDNRealDimsChunked(t *testing.T) {
	cfg := &qwen4.Config{
		NEmbd: 2048, HC: 4, DInner: 4096, DtRank: 32, GroupCount: 16,
		DState: 128, DConv: 4, RmsEps: 1e-6,
	}
	convDim := cfg.ConvDim()
	lw := &qwen4.LayerWeights{
		AttnQKVGate:  realTestWeight(cfg.NEmbd, convDim+cfg.ValueDim()),
		SSMOut:       realTestWeight(cfg.ValueDim(), cfg.NEmbd),
		SSMBetaAlpha: realTestWeight(cfg.NEmbd, 2*cfg.DtRank),
		SSMConv1d:    compute.NewF32(cfg.DConv, convDim),
		SSMNorm:      make([]float32, cfg.HeadVDim()),
		SSMA:         make([]float32, cfg.DtRank),
		SSMDt:        make([]float32, cfg.DtRank),
	}
	for i := range lw.SSMNorm {
		lw.SSMNorm[i] = 1
	}
	for i := range lw.SSMA {
		lw.SSMA[i] = 0.5
		lw.SSMDt[i] = -0.2
	}
	for i := range lw.SSMConv1d.F32 {
		lw.SSMConv1d.F32[i] = float32(i%5)*0.01 - 0.02
	}
	const T, split = 64, 32
	x := compute.NewF32(cfg.NEmbd, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%13)*0.01 - 0.06
	}
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	be, err := vulkan.New()
	if err != nil {
		t.Skip(err)
	}
	defer be.Close()
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	full, err := NewDeviceQwen4GDN(be, cfg, lw, lo, 1)
	if err != nil {
		t.Fatal(err)
	}
	xb, _ := be.Upload(x)
	fctx, err := full.Forward(xb, positions)
	if err != nil {
		t.Fatal(err)
	}
	fy, err := be.Download(fctx.y)
	if err != nil {
		t.Fatal(err)
	}
	full.releaseCtx(fctx)
	full.Free()
	be.Free(xb)

	chunk, err := NewDeviceQwen4GDN(be, cfg, lw, lo, 1)
	if err != nil {
		t.Fatal(err)
	}
	chunk.SetChunked(true)
	chunk.ResetChunk()
	a := &compute.Tensor{Dims: []int{cfg.NEmbd, split}, F32: x.F32[:split*cfg.NEmbd]}
	ab, _ := be.Upload(a)
	c1, err := chunk.Forward(ab, positions[:split])
	if err != nil {
		t.Fatal(err)
	}
	chunk.releaseCtx(c1)
	be.Free(ab)
	b := &compute.Tensor{Dims: []int{cfg.NEmbd, T - split}, F32: x.F32[split*cfg.NEmbd:]}
	bb, _ := be.Upload(b)
	c2, err := chunk.Forward(bb, positions[split:])
	if err != nil {
		t.Fatal(err)
	}
	cy, err := be.Download(c2.y)
	if err != nil {
		t.Fatal(err)
	}
	chunk.releaseCtx(c2)
	chunk.Free()
	be.Free(bb)
	var maxErr, maxRef float64
	n := cfg.NEmbd
	for d := 0; d < n; d++ {
		for tok := 0; tok < T-split; tok++ {
			got := float64(cy.F32[d+tok*n])
			want := float64(fy.F32[d+(split+tok)*n])
			e := math.Abs(got - want)
			if e > maxErr {
				maxErr = e
			}
			if math.Abs(want) > maxRef {
				maxRef = math.Abs(want)
			}
		}
	}
	t.Logf("GDN chunked maxErr=%g maxRef=%g", maxErr, maxRef)
	if maxErr > 1e-4*math.Max(1, maxRef) {
		t.Fatalf("GDN chunked mismatch maxErr=%g maxRef=%g", maxErr, maxRef)
	}
}
