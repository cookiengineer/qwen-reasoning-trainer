package train

import (
	"bytes"
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func quantWeight(t *testing.T, typ quant.Type, dims []int, data []float32) *qwen4.Weight {
	t.Helper()
	raw, err := quant.Quantize(typ, data)
	if err != nil {
		t.Fatal(err)
	}
	return &qwen4.Weight{Typ: typ, Dims: append([]int(nil), dims...), Raw: raw}
}

func rebuildExpertViews(t *testing.T, lw *qwen4.LayerWeights) {
	t.Helper()
	n := lw.FfnGateExps.ExpertCount()
	lw.FfnGateExpsV = make([]*qwen4.Weight, n)
	lw.FfnUpExpsV = make([]*qwen4.Weight, n)
	lw.FfnDownExpsV = make([]*qwen4.Weight, n)
	for e := 0; e < n; e++ {
		var err error
		if lw.FfnGateExpsV[e], err = lw.FfnGateExps.Expert(e); err != nil {
			t.Fatal(err)
		}
		if lw.FfnUpExpsV[e], err = lw.FfnUpExps.Expert(e); err != nil {
			t.Fatal(err)
		}
		if lw.FfnDownExpsV[e], err = lw.FfnDownExps.Expert(e); err != nil {
			t.Fatal(err)
		}
	}
}

// syntheticMoE builds a block-aligned MoE block so the quantized grouped path
// and the compact adapter arenas are exercised with the real Q4_K layout.
func syntheticMoE(t *testing.T, typ quant.Type) (*qwen4.Config, *qwen4.LayerWeights) {
	t.Helper()
	const n, ff, experts, top = 256, 256, 4, 2
	seed := uint32(3)
	randF := func(count int) []float32 {
		out := make([]float32, count)
		for i := range out {
			seed = seed*1664525 + 1013904223
			out[i] = (float32(seed>>9)/float32(1<<23) - 0.5) * 2
		}
		return out
	}
	cfg := &qwen4.Config{NEmbd: n, NExperts: experts, NExpertsUsed: top, NFfExp: ff, NFfShexp: ff}
	lw := &qwen4.LayerWeights{}
	router := make([]float32, n*experts)
	for d := 0; d < n; d++ {
		router[d+0*n] = 10
		router[d+1*n] = 9
		router[d+2*n] = -10
		router[d+3*n] = -9
	}
	lw.FfnGateInp = newF32Weight([]int{n, experts}, router)
	lw.FfnGateInpShexp = newF32Weight([]int{n}, randF(n))
	lw.FfnGateShexp = newF32Weight([]int{n, ff}, randF(n*ff))
	lw.FfnUpShexp = newF32Weight([]int{n, ff}, randF(n*ff))
	lw.FfnDownShexp = newF32Weight([]int{ff, n}, randF(ff*n))
	lw.FfnGateExps = quantWeight(t, typ, []int{n, ff, experts}, randF(n*ff*experts))
	lw.FfnUpExps = quantWeight(t, typ, []int{n, ff, experts}, randF(n*ff*experts))
	lw.FfnDownExps = quantWeight(t, typ, []int{ff, n, experts}, randF(ff*n*experts))
	rebuildExpertViews(t, lw)
	return cfg, lw
}

func compareDevice(t *testing.T, name string, be compute.Backend, a, b compute.Buffer) {
	t.Helper()
	if a == nil || b == nil {
		if a != b {
			t.Fatalf("%s: one side nil", name)
		}
		return
	}
	ta, err := be.Download(a)
	if err != nil {
		t.Fatal(err)
	}
	tb, err := be.Download(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(ta.F32) != len(tb.F32) {
		t.Fatalf("%s: length %d != %d", name, len(ta.F32), len(tb.F32))
	}
	for i := range ta.F32 {
		diff := math.Abs(float64(ta.F32[i] - tb.F32[i]))
		scale := math.Max(1, math.Abs(float64(tb.F32[i])))
		if diff > 2e-3*scale {
			t.Fatalf("%s[%d]: quant %g fallback %g", name, i, ta.F32[i], tb.F32[i])
		}
	}
}

// TestDeviceMoEQuantGroupedMatchesF32 checks the quantized grouped base path
// against the dequantize+F32 grouped fallback on the same weights and routes.
func TestDeviceMoEQuantGroupedMatchesF32(t *testing.T) {
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()

			cfg, lw := syntheticMoE(t, quant.TypeQ4_K)
			lo := Qwen4LoRA()
			lo.Rank = 2
			lo.Alpha = 4
			const T = 4
			q, err := NewDeviceMoE(be, cfg, lw, T, lo, 5)
			if err != nil {
				t.Fatal(err)
			}
			defer q.Free()
			f, err := NewDeviceMoE(be, cfg, lw, T, lo, 5)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Free()
			if q.qbe == nil || !q.grouped {
				t.Fatal("quantized grouped path not enabled")
			}
			if !f.grouped {
				t.Fatal("fallback grouped path not enabled")
			}
			f.qbe = nil // force dequantize + F32 grouped

			x := compute.NewF32(cfg.NEmbd, T)
			for i := range x.F32 {
				x.F32[i] = float32(i%7)*0.11 - 0.3
			}
			yq, err := q.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			yf, err := f.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			for i := range yq.F32 {
				if math.Abs(float64(yq.F32[i]-yf.F32[i])) > 2e-3 {
					t.Fatalf("forward[%d]: quant %g fallback %g", i, yq.F32[i], yf.F32[i])
				}
			}

			dOut := compute.NewF32(cfg.NEmbd, T)
			for i := range dOut.F32 {
				dOut.F32[i] = float32(i%5)*0.2 - 0.4
			}
			dxq, gq, err := q.Backward(dOut)
			if err != nil {
				t.Fatal(err)
			}
			dxf, gf, err := f.Backward(dOut)
			if err != nil {
				t.Fatal(err)
			}
			for i := range dxq.F32 {
				if math.Abs(float64(dxq.F32[i]-dxf.F32[i])) > 2e-3 {
					t.Fatalf("dX[%d]: quant %g fallback %g", i, dxq.F32[i], dxf.F32[i])
				}
			}

			compareDevice(t, "shared_gate", be, gq.SharedGate.DA, gf.SharedGate.DA)
			compareDevice(t, "shared_gate_b", be, gq.SharedGate.DB, gf.SharedGate.DB)
			compareDevice(t, "shared_up", be, gq.SharedUp.DA, gf.SharedUp.DA)
			compareDevice(t, "shared_up_b", be, gq.SharedUp.DB, gf.SharedUp.DB)
			compareDevice(t, "shared_down", be, gq.SharedDown.DA, gf.SharedDown.DA)
			compareDevice(t, "shared_down_b", be, gq.SharedDown.DB, gf.SharedDown.DB)
			for e := range gq.GateExps {
				compareDevice(t, "gate_a", be, gq.GateExps[e].DA, gf.GateExps[e].DA)
				compareDevice(t, "gate_b", be, gq.GateExps[e].DB, gf.GateExps[e].DB)
				compareDevice(t, "up_a", be, gq.UpExps[e].DA, gf.UpExps[e].DA)
				compareDevice(t, "up_b", be, gq.UpExps[e].DB, gf.UpExps[e].DB)
				compareDevice(t, "down_a", be, gq.DownExps[e].DA, gf.DownExps[e].DA)
				compareDevice(t, "down_b", be, gq.DownExps[e].DB, gf.DownExps[e].DB)
			}
		})
	}
}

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
