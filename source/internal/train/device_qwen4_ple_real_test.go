package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func TestDeviceQwen4PLERealDimsChunked(t *testing.T) {
	cfg := &qwen4.Config{
		NEmbd: 2048, HC: 4, PLELayer: 1, PLENgram: 3, PLEHeadsPerNgram: 8,
		PLEHeadDim: 128, PLEConvKernel: 3, RmsEps: 1e-6,
	}
	hcw := cfg.HCWidth()
	lw := &qwen4.LayerWeights{
		PLEKey:      realTestWeight(cfg.NEmbd, hcw),
		PLEValue:    realTestWeight(cfg.NEmbd, cfg.NEmbd),
		PLEConv1d:   compute.NewF32(cfg.PLEConvKernel, hcw),
		PLENormKey:  make([]float32, hcw),
		PLENormQry:  make([]float32, hcw),
		PLENormConv: make([]float32, hcw),
	}
	for i := range lw.PLENormKey {
		lw.PLENormKey[i] = 1
		lw.PLENormQry[i] = 1
		lw.PLENormConv[i] = 1
	}
	for i := range lw.PLEConv1d.F32 {
		lw.PLEConv1d.F32[i] = float32(i%7)*0.01 - 0.03
	}
	const T, split = 64, 32
	x := compute.NewF32(cfg.NEmbd, cfg.HC, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%11)*0.01 - 0.05
	}
	emb := compute.NewF32(cfg.NEmbd, T)
	for i := range emb.F32 {
		emb.F32[i] = float32(i%9)*0.02 - 0.08
	}
	be, err := vulkan.New()
	if err != nil {
		t.Skip(err)
	}
	defer be.Close()
	full, err := NewDevicePLE(be, cfg, lw, T)
	if err != nil {
		t.Fatal(err)
	}
	fy, err := full.Forward(x, emb)
	if err != nil {
		t.Fatal(err)
	}
	full.Free()

	chunk, err := NewDevicePLE(be, cfg, lw, split)
	if err != nil {
		t.Fatal(err)
	}
	chunk.SetChunked(true)
	chunk.ResetChunk()
	xa := &compute.Tensor{Dims: []int{cfg.NEmbd, cfg.HC, split}, F32: x.F32[:split*cfg.NEmbd*cfg.HC]}
	ea := &compute.Tensor{Dims: []int{cfg.NEmbd, split}, F32: emb.F32[:split*cfg.NEmbd]}
	if _, err := chunk.Forward(xa, ea); err != nil {
		t.Fatal(err)
	}
	xb := &compute.Tensor{Dims: []int{cfg.NEmbd, cfg.HC, T - split}, F32: x.F32[split*cfg.NEmbd*cfg.HC:]}
	eb := &compute.Tensor{Dims: []int{cfg.NEmbd, T - split}, F32: emb.F32[split*cfg.NEmbd:]}
	cy, err := chunk.Forward(xb, eb)
	if err != nil {
		t.Fatal(err)
	}
	chunk.Free()
	var maxErr, maxRef float64
	n, hc := cfg.NEmbd, cfg.HC
	for s := 0; s < hc; s++ {
		for d := 0; d < n; d++ {
			for tok := 0; tok < T-split; tok++ {
				got := float64(cy.F32[d+s*n+tok*n*hc])
				want := float64(fy.F32[d+s*n+(split+tok)*n*hc])
				e := math.Abs(got - want)
				if e > maxErr {
					maxErr = e
				}
				if math.Abs(want) > maxRef {
					maxRef = math.Abs(want)
				}
			}
		}
	}
	t.Logf("PLE chunked maxErr=%g maxRef=%g", maxErr, maxRef)
	if maxErr > 1e-4*math.Max(1, maxRef) {
		t.Fatalf("PLE chunked mismatch maxErr=%g maxRef=%g", maxErr, maxRef)
	}
}
