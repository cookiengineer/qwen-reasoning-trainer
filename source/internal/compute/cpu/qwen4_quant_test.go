package cpu

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// TestMoEGroupedQuantMatchesF32 checks the quantized grouped-MoE reference
// against the F32 grouped kernel for every supported parent type. Both paths
// consume the same quantized bytes, so any difference is summation order only.
func TestMoEGroupedQuantMatchesF32(t *testing.T) {
	const (
		K = 256
		N = 16
		E = 3
		P = 6
	)
	starts := []float32{0, 2, 5}
	counts := []float32{2, 3, 1}
	pairs := []float32{0, 0, 1, 1, 1, 2}

	seed := uint32(9)
	randF := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			seed = seed*1664525 + 1013904223
			out[i] = (float32(seed>>9)/float32(1<<23) - 0.5) * 2
		}
		return out
	}
	parent := compute.NewF32(K, N, E)
	copy(parent.F32, randF(K*N*E))
	x := compute.NewF32(K, P)
	copy(x.F32, randF(K*P))
	dY := compute.NewF32(N, P)
	copy(dY.F32, randF(N*P))

	be := New()
	xb, err := be.Upload(x)
	if err != nil {
		t.Fatal(err)
	}
	dyb, err := be.Upload(dY)
	if err != nil {
		t.Fatal(err)
	}
	sb, err := be.Upload(&compute.Tensor{Dims: []int{E}, F32: starts})
	if err != nil {
		t.Fatal(err)
	}
	cb, err := be.Upload(&compute.Tensor{Dims: []int{E}, F32: counts})
	if err != nil {
		t.Fatal(err)
	}
	pb, err := be.Upload(&compute.Tensor{Dims: []int{P}, F32: pairs})
	if err != nil {
		t.Fatal(err)
	}

	for _, typ := range compute.Qwen4MoEQuantTypes {
		t.Run(typ.String(), func(t *testing.T) {
			raw, err := quant.Quantize(typ, parent.F32)
			if err != nil {
				t.Fatal(err)
			}
			w, err := be.UploadWeight(typ, raw, []int{K, N, E})
			if err != nil {
				t.Fatal(err)
			}
			// Reference: the established F32 grouped kernel over the same
			// quantized bytes, dequantized in full.
			dq, err := quant.Dequant(typ, raw, K*N*E)
			if err != nil {
				t.Fatal(err)
			}
			f32w, err := be.Upload(&compute.Tensor{Dims: []int{K, N, E}, F32: dq})
			if err != nil {
				t.Fatal(err)
			}
			wantFwdB, err := be.MoEGroupedMatMul(f32w, xb, pb, K, N, P)
			if err != nil {
				t.Fatal(err)
			}
			wantFwdTB, err := be.MoEGroupedMatMulT(f32w, dyb, pb, K, N, P)
			if err != nil {
				t.Fatal(err)
			}
			wantFwdT, err := be.Download(wantFwdTB)
			if err != nil {
				t.Fatal(err)
			}
			wantFwd, err := be.Download(wantFwdB)
			if err != nil {
				t.Fatal(err)
			}
			gotB, err := be.MoEGroupedMatMulQuant(w, xb, sb, cb, 4, 3, K, N, P)
			if err != nil {
				t.Fatal(err)
			}
			gotTB, err := be.MoEGroupedMatMulQuantT(w, dyb, sb, cb, 4, 3, K, N, P)
			if err != nil {
				t.Fatal(err)
			}
			gotT, err := be.Download(gotTB)
			if err != nil {
				t.Fatal(err)
			}
			got, err := be.Download(gotB)
			if err != nil {
				t.Fatal(err)
			}
			checkClose(t, "forward", got.F32, wantFwd.F32)
			checkClose(t, "transpose", gotT.F32, wantFwdT.F32)
		})
	}
}

func checkClose(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		scale := math.Max(1, math.Abs(float64(want[i])))
		if diff > 1e-4*scale {
			t.Fatalf("%s: elem %d got %g want %g", name, i, got[i], want[i])
		}
	}
}
