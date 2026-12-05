package train

import (
	"bytes"
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

func TestDeviceMoEGrad(t *testing.T) {
	buf := tinyQwen4GGUF(t)
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		t.Fatal(err)
	}
	w, err := qwen4.LoadFromGGUF(g, mc)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := qwen4.FromModelcfg(mc)
	if err != nil {
		t.Fatal(err)
	}
	const T = 1
	lw := &w.Layers[0]
	// Force a stable top-2 route so finite differences do not change the
	// selected experts while perturbing x.
	router := make([]float32, cfg.NEmbd*cfg.NExperts)
	for d := 0; d < cfg.NEmbd; d++ {
		router[d+0*cfg.NEmbd] = 10
		router[d+1*cfg.NEmbd] = 9
		router[d+2*cfg.NEmbd] = -10
		router[d+3*cfg.NEmbd] = -9
	}
	lw.FfnGateInp = newF32Weight([]int{cfg.NEmbd, cfg.NExperts}, router)

	be := cpu.New()
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	moe, err := NewDeviceMoE(be, cfg, lw, T, lo, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer moe.Free()
	x := compute.NewF32(cfg.NEmbd, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	if _, err := moe.Forward(x); err != nil {
		t.Fatal(err)
	}
	dOut := compute.NewF32(cfg.NEmbd, T)
	for i := range dOut.F32 {
		dOut.F32[i] = 1
	}
	dx, _, err := moe.Backward(dOut)
	if err != nil {
		t.Fatal(err)
	}
	eps := float32(1e-3)
	obj := func(v []float32) float64 {
		xx := &compute.Tensor{Dims: []int{cfg.NEmbd, T}, Type: 0, F32: v}
		m, err := moe.Forward(xx)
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
