package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// TestDeviceQwen4ModelMatchesHost compares one full forward/backward step of
// the device graph against the host Qwen4 autograd graph on the tiny model.
func TestDeviceQwen4ModelMatchesHost(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4

	host := NewQwen4Model(cfg, w, lo, 7)
	be := cpu.New()
	dev, err := NewDeviceQwen4Model(be, cfg, w, 6, lo, 7)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Free()
	dev.SetQSA(false)

	hp, dp := host.Params(), dev.Params()
	if len(hp) != len(dp) {
		t.Fatalf("adapter count: host %d device %d", len(hp), len(dp))
	}
	for i := range hp {
		if len(hp[i].F32) != len(dp[i].F32) {
			t.Fatalf("adapter %d shape: host %d device %d", i, len(hp[i].F32), len(dp[i].F32))
		}
		copy(dp[i].F32, hp[i].F32)
	}
	if err := dev.PushAdapters(); err != nil {
		t.Fatal(err)
	}

	ex := Example{Tokens: []int32{1, 2, 3, 4, 5, 6}, LossMask: []bool{true, true, true, true, true, true}}
	hostLoss, hostGrads, err := host.ForwardBackward(ex)
	if err != nil {
		t.Fatal(err)
	}
	tokens, targets := exampleTargets(ex)
	positions := make([]int32, len(tokens))
	for i := range positions {
		positions[i] = int32(i)
	}
	dev.Checkpoint = true
	devLoss, layerGrads, _, err := dev.ForwardBackward(tokens, targets, positions)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(hostLoss-devLoss)) > 5e-3*math.Max(1, math.Abs(float64(hostLoss))) {
		t.Fatalf("loss: host %g device %g", hostLoss, devLoss)
	}

	grad := map[*devLin]adapterGrad{}
	for i, lg := range layerGrads {
		for _, g := range dev.layers[i].adapterGrads(lg) {
			grad[g.lin] = g
		}
	}
	lins := dev.AdapterLins()
	if len(hostGrads) != 2*len(lins) {
		t.Fatalf("grad count: host %d adapters %d", len(hostGrads), len(lins))
	}
	for i, l := range lins {
		g := grad[l]
		for which, name := range []string{"A", "B"} {
			want := hostGrads[2*i+which]
			if want == nil {
				// The indexer adapters are not exercised by short-context
				// dense attention, so the host graph leaves their grads unset.
				continue
			}
			var got *compute.Tensor
			var buf compute.Buffer
			if which == 0 {
				buf = g.dA
			} else {
				buf = g.dB
			}
			if buf == nil {
				got = compute.NewF32(want.Dims...)
			} else {
				if got, err = be.Download(buf); err != nil {
					t.Fatal(err)
				}
			}
			var maxErr, maxRef float64
			for j := range want.F32 {
				e := math.Abs(float64(got.F32[j] - want.F32[j]))
				if e > maxErr {
					maxErr = e
				}
				if r := math.Abs(float64(want.F32[j])); r > maxRef {
					maxRef = r
				}
			}
			if maxErr > 2e-3*math.Max(1, maxRef) {
				t.Fatalf("adapter %d (%s) grad mismatch: maxErr %g at scale %g", i, name, maxErr, maxRef)
			}
		}
	}
}

// TestDeviceQwen4MTPMatchesHost compares the full trunk+MTP device graph with
// the host autograd graph on the tiny MTP model, including every MTP adapter
// gradient.
func TestDeviceQwen4MTPMatchesHost(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
	// Keep the MTP router deterministic so the host and device choose the same
	// experts despite tiny floating-point differences upstream.
	router := make([]float32, cfg.NEmbd*cfg.NExperts)
	for d := 0; d < cfg.NEmbd; d++ {
		router[d+0*cfg.NEmbd] = 10
		router[d+1*cfg.NEmbd] = 9
		router[d+2*cfg.NEmbd] = -10
		router[d+3*cfg.NEmbd] = -9
	}
	w.MTP.FfnGateInp = newF32Weight([]int{cfg.NEmbd, cfg.NExperts}, router)

	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	const T = 6
	host := NewQwen4Model(cfg, w, lo, 7)
	be := cpu.New()
	dev, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 7)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Free()
	dev.SetQSA(false)

	hp, dp := host.Params(), dev.Params()
	if len(hp) != len(dp) {
		t.Fatalf("adapter count: host %d device %d", len(hp), len(dp))
	}
	for i := range hp {
		if len(hp[i].F32) != len(dp[i].F32) {
			t.Fatalf("adapter %d shape: host %d device %d", i, len(hp[i].F32), len(dp[i].F32))
		}
		copy(dp[i].F32, hp[i].F32)
	}
	if err := dev.PushAdapters(); err != nil {
		t.Fatal(err)
	}

	ex := Example{Tokens: []int32{1, 2, 3, 4, 5, 6}, LossMask: []bool{true, true, true, true, true, true}}
	hostLoss, hostGrads, err := host.ForwardBackward(ex)
	if err != nil {
		t.Fatal(err)
	}
	tokens, targets := exampleTargets(ex)
	positions := make([]int32, len(tokens))
	for i := range positions {
		positions[i] = int32(i)
	}
	dev.Checkpoint = true
	devLoss, layerGrads, mtpGrads, err := dev.ForwardBackward(tokens, targets, positions)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(hostLoss-devLoss)) > 5e-3*math.Max(1, math.Abs(float64(hostLoss))) {
		t.Fatalf("loss: host %g device %g", hostLoss, devLoss)
	}
	grad := map[*devLin]adapterGrad{}
	for i, lg := range layerGrads {
		for _, g := range dev.layers[i].adapterGrads(lg) {
			grad[g.lin] = g
		}
	}
	for _, g := range dev.mtp.adapterGrads(mtpGrads) {
		grad[g.lin] = g
	}
	lins := dev.AdapterLins()
	if len(hostGrads) != 2*len(lins) {
		t.Fatalf("grad count: host %d adapters %d", len(hostGrads), len(lins))
	}
	for i, l := range lins {
		g := grad[l]
		for which, name := range []string{"A", "B"} {
			want := hostGrads[2*i+which]
			if want == nil {
				continue
			}
			if g.lin == nil {
				t.Fatalf("adapter %d %s (%s): missing device gradient", i, name, l.name)
			}
			var got *compute.Tensor
			var buf compute.Buffer
			if which == 0 {
				buf = g.dA
			} else {
				buf = g.dB
			}
			if buf == nil {
				got = compute.NewF32(want.Dims...)
			} else if got, err = be.Download(buf); err != nil {
				t.Fatal(err)
			}
			var maxErr, maxRef float64
			for j := range want.F32 {
				e := math.Abs(float64(got.F32[j] - want.F32[j]))
				if e > maxErr {
					maxErr = e
				}
				if r := math.Abs(float64(want.F32[j])); r > maxRef {
					maxRef = r
				}
			}
			if maxErr > 3e-3*math.Max(1, maxRef) {
				t.Fatalf("adapter %d %s (%s) grad mismatch: maxErr %g at scale %g", i, name, l.name, maxErr, maxRef)
			}
		}
	}
}

// TestDeviceQwen4GroupedAdapterPush guards the grouped-expert adapter storage:
// pushing non-zero LoRA factors must change the grouped forward output. The
// grouped adapters stay pinned to their DeviceMoE arenas instead of the global
// adapter arenas, so the optimizer and the grouped kernels see one copy.
func TestDeviceQwen4GroupedAdapterPush(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	const T = 6
	host := NewQwen4Model(cfg, w, lo, 5)
	be := cpu.New()
	dev, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Free()
	dev.SetQSA(false)
	hp, dp := host.Params(), dev.Params()
	if len(hp) != len(dp) {
		t.Fatalf("param count host %d device %d", len(hp), len(dp))
	}
	for i := range hp {
		for j := range hp[i].F32 {
			v := float32((i*11+j*7)%17-8) * 0.03
			hp[i].F32[j] = v
			dp[i].F32[j] = v
		}
	}
	if err := dev.PushAdapters(); err != nil {
		t.Fatal(err)
	}
	tokens := []int32{1, 2, 3, 4, 5, 6}
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	hl := host.Logits(tokens)
	dl, err := dev.Logits(tokens, positions)
	if err != nil {
		t.Fatal(err)
	}
	for i := range hl.F32 {
		diff := math.Abs(float64(hl.F32[i] - dl.F32[i]))
		scale := math.Max(1, math.Abs(float64(hl.F32[i])))
		if diff > 2e-3*scale {
			t.Fatalf("logit %d: host %g device %g", i, hl.F32[i], dl.F32[i])
		}
	}
}

func TestDeviceQwen4QSAForwardMatchesHost(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  string
	}{
		{name: "host-selector"},
		{name: "device-selector", env: "1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.env != "" {
				t.Setenv("QWEN4_QSA_DEVICE", tc.env)
			}
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 2
			lo.Alpha = 4
			const T = 6
			tokens := []int32{1, 2, 3, 4, 5, 6}
			positions := make([]int32, T)
			for i := range positions {
				positions[i] = int32(i)
			}
			host := qwen4.NewModel(w)
			hr, err := host.Forward(tokens, qwen4.ForwardOptions{LastTokenOnly: true})
			if err != nil {
				t.Fatal(err)
			}
			be := cpu.New()
			dev, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 9)
			if err != nil {
				t.Fatal(err)
			}
			defer dev.Free()
			dev.SetQSA(true)
			dl, err := dev.Logits(tokens, positions)
			if err != nil {
				t.Fatal(err)
			}
			off := (T - 1) * cfg.NVocab
			for i := 0; i < cfg.NVocab; i++ {
				if math.Abs(float64(dl.F32[off+i]-hr.Logits.F32[i])) > 1e-4 {
					t.Fatalf("logit %d: device %g host %g", i, dl.F32[off+i], hr.Logits.F32[i])
				}
			}
		})
	}
}
