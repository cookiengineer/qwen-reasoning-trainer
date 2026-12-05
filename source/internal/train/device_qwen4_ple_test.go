package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func TestDevicePLEGrad(t *testing.T) {
	const n, hc, T = 3, 2, 2
	cfg := &qwen4.Config{NEmbd: n, HC: hc, PLEConvKernel: 2, PLENgram: 2}
	lw := &qwen4.LayerWeights{}
	lw.PLEKey = newF32Weight([]int{n, hc * n}, []float32{
		0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2,
		0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3,
	})
	lw.PLEValue = newF32Weight([]int{n, n}, []float32{0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9, 1.0})
	lw.PLEConv1d = &compute.Tensor{Dims: []int{2, hc * n}, Type: 0, F32: []float32{
		0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.6, -0.6,
		0.7, -0.7, 0.8, -0.8, 0.9, -0.9, 1.0, -1.0, 1.1, -1.1, 1.2, -1.2,
	}}
	lw.PLENormKey = []float32{0.5, 1.1, 0.9, 1.3, 0.7, 1.2}
	lw.PLENormQry = []float32{1.0, 0.8, 1.2, 0.9, 1.1, 0.7}
	lw.PLENormConv = []float32{0.6, 1.3, 0.8, 1.1, 1.0, 0.9}
	x := compute.NewF32(n, hc, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	emb := compute.NewF32(n, T)
	for i := range emb.F32 {
		emb.F32[i] = float32(i%5)*0.2 - 0.4
	}
	be := cpu.New()
	ple, err := NewDevicePLE(be, cfg, lw, T)
	if err != nil {
		t.Fatal(err)
	}
	defer ple.Free()
	out, err := ple.Forward(x, emb)
	if err != nil {
		t.Fatal(err)
	}
	dOut := compute.NewF32(n, hc, T)
	for i := range dOut.F32 {
		dOut.F32[i] = 1
	}
	dx, err := ple.Backward(dOut)
	if err != nil {
		t.Fatal(err)
	}
	_ = out
	eps := float32(1e-3)
	obj := func(v []float32) float64 {
		xx := &compute.Tensor{Dims: []int{n, hc, T}, Type: 0, F32: v}
		m, err := ple.Forward(xx, emb)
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
		if math.Abs(num-float64(dx.F32[i])) > 5e-2*math.Max(1, math.Abs(num)) {
			t.Fatalf("elem %d: analytic %g numeric %g", i, dx.F32[i], num)
		}
	}
}

func newF32Weight(dims []int, data []float32) *qwen4.Weight {
	return &qwen4.Weight{Dims: dims, Typ: 0, Raw: f32ToBytes(data)}
}

func f32ToBytes(v []float32) []byte {
	out := make([]byte, len(v)*4)
	for i, x := range v {
		u := math.Float32bits(x)
		out[i*4] = byte(u)
		out[i*4+1] = byte(u >> 8)
		out[i*4+2] = byte(u >> 16)
		out[i*4+3] = byte(u >> 24)
	}
	return out
}
