package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
)

func TestDeviceHCMixGrad(t *testing.T) {
	const n, hc, T, lr = 3, 2, 2, 2
	normW := []float32{0.5, 1.1, 0.9, 1.3, 0.7, 1.2}
	down := qwen38.NewWeightF32([]int{n * hc, lr}, []float32{
		0.1, -0.2, 0.3, -0.4, 0.5, -0.6,
		0.7, -0.8, 0.9, -1.0, 1.1, -1.2,
	})
	up := qwen38.NewWeightF32([]int{lr, n * hc}, []float32{
		0.2, -0.3, 0.4, -0.5, 0.6, -0.7,
		0.8, -0.9, 1.0, -1.1, 1.2, -1.3,
	})
	x := compute.NewF32(n, hc, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	be := cpu.New()
	mix, err := NewDeviceHCMix(be, n, hc, T, normW, down, up, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer mix.Free()
	mixed, _, err := mix.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	dm := compute.NewF32(n, T)
	for i := range dm.F32 {
		dm.F32[i] = 1
	}
	dx, err := mix.Backward(dm, nil)
	if err != nil {
		t.Fatal(err)
	}
	eps := float32(1e-3)
	obj := func(v []float32) float64 {
		xx := &compute.Tensor{Dims: []int{n, hc, T}, Type: 0, F32: v}
		m, _, err := mix.Forward(xx)
		if err != nil {
			t.Fatal(err)
		}
		var s float64
		for _, y := range m.F32 {
			s += float64(y)
		}
		return s
	}
	base := append([]float32(nil), x.F32...)
	for i := range base {
		v := append([]float32(nil), base...)
		v[i] += eps
		fp := obj(v)
		v[i] = base[i] - eps
		fm := obj(v)
		num := (fp - fm) / (2 * float64(eps))
		if math.Abs(num-float64(dx.F32[i])) > 2e-2*math.Max(1, math.Abs(num)) {
			t.Fatalf("elem %d: analytic %g numeric %g", i, dx.F32[i], num)
		}
	}
	_ = mixed
}
