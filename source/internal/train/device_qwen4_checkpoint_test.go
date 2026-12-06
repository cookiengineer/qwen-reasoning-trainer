package train

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
)

func TestDeviceQwen4CheckpointResume(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	const T = 6
	data := []Example{{Tokens: []int32{1, 2, 3, 4, 5, 6}, LossMask: []bool{true, true, true, true, true, true}}}

	be := cpu.New()
	m1, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 11)
	if err != nil {
		t.Fatal(err)
	}
	defer m1.Free()
	m1.Checkpoint = true
	m1.SetQSA(false)
	opt1, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m1.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	tr := &DeviceQwen4Trainer{Model: m1, Opt: opt1, Cfg: DeviceTrainerConfig{Steps: 1}}
	if _, err := tr.Run(data, func(int) float32 { return 0.01 }, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "qwen4.ckpt")
	if err := m1.SaveDeviceState(path, opt1); err != nil {
		t.Fatal(err)
	}

	m2, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 99)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Free()
	m2.Checkpoint = true
	m2.SetQSA(false)
	opt2, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m2.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	step, err := m2.LoadDeviceState(path, opt2)
	if err != nil {
		t.Fatal(err)
	}
	if step != 1 || opt2.StepCount() != 1 {
		t.Fatalf("resumed step %d optimizer %d, want 1/1", step, opt2.StepCount())
	}
	p1, p2 := m1.Params(), m2.Params()
	if len(p1) != len(p2) {
		t.Fatalf("param count %d != %d", len(p1), len(p2))
	}
	for i := range p1 {
		for j := range p1[i].F32 {
			if math.Abs(float64(p1[i].F32[j]-p2[i].F32[j])) > 1e-6 {
				t.Fatalf("adapter %d elem %d mismatch: %g != %g", i, j, p1[i].F32[j], p2[i].F32[j])
			}
		}
	}
	l1, err := m1.EvalLoss(data)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := m2.EvalLoss(data)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(l1-l2)) > 1e-4 {
		t.Fatalf("resumed loss %g != %g", l1, l2)
	}
}

func TestDeviceQwen4MTPCheckpointResume(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	const T = 6
	data := []Example{{Tokens: []int32{1, 2, 3, 4, 5, 6}, LossMask: []bool{true, true, true, true, true, true}}}

	be := cpu.New()
	m1, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 11)
	if err != nil {
		t.Fatal(err)
	}
	defer m1.Free()
	m1.Checkpoint = true
	m1.SetQSA(false)
	opt1, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m1.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	tr := &DeviceQwen4Trainer{Model: m1, Opt: opt1, Cfg: DeviceTrainerConfig{Steps: 1}}
	if _, err := tr.Run(data, func(int) float32 { return 0.01 }, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "qwen4-mtp.ckpt")
	if err := m1.SaveDeviceState(path, opt1); err != nil {
		t.Fatal(err)
	}

	m2, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 99)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Free()
	m2.Checkpoint = true
	m2.SetQSA(false)
	opt2, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m2.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	step, err := m2.LoadDeviceState(path, opt2)
	if err != nil {
		t.Fatal(err)
	}
	if step != 1 || opt2.StepCount() != 1 {
		t.Fatalf("resumed step %d optimizer %d, want 1/1", step, opt2.StepCount())
	}
	p1, p2 := m1.Params(), m2.Params()
	if len(p1) != len(p2) {
		t.Fatalf("param count %d != %d", len(p1), len(p2))
	}
	for i := range p1 {
		for j := range p1[i].F32 {
			if math.Abs(float64(p1[i].F32[j]-p2[i].F32[j])) > 1e-6 {
				t.Fatalf("adapter %d elem %d mismatch: %g != %g", i, j, p1[i].F32[j], p2[i].F32[j])
			}
		}
	}
	l1, err := m1.EvalLoss(data)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := m2.EvalLoss(data)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(l1-l2)) > 1e-4 {
		t.Fatalf("resumed loss %g != %g", l1, l2)
	}
}

func TestDeviceQwen4AccumBanks(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	const T = 6
	data := []Example{
		{Tokens: []int32{1, 2, 3, 4, 5, 6}, LossMask: []bool{true, true, true, true, true, true}},
		{Tokens: []int32{2, 3, 4, 5, 6, 7}, LossMask: []bool{true, true, true, true, true, true}},
	}
	be := cpu.New()
	m, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 21)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()
	m.Checkpoint = true
	m.SetQSA(false)
	opt, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	tr := &DeviceQwen4Trainer{Model: m, Opt: opt, Cfg: DeviceTrainerConfig{Steps: 1, Accum: 2, MaxGradNorm: 1}}
	if _, err := tr.Run(data, func(int) float32 { return 0.01 }, nil); err != nil {
		t.Fatal(err)
	}
	if opt.StepCount() != 1 {
		t.Fatalf("step count %d", opt.StepCount())
	}
}
