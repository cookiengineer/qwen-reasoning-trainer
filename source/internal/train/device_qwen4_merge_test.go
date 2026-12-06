package train

import (
	"bytes"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
)

func TestDeviceQwen4MTPOverridesMatchHost(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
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
	hp, dp := host.Params(), dev.Params()
	if len(hp) != len(dp) {
		t.Fatalf("param count host %d device %d", len(hp), len(dp))
	}
	for i := range dp {
		for j := range dp[i].F32 {
			v := float32((i*17+j*13)%19-9) * 0.01
			dp[i].F32[j] = v
			hp[i].F32[j] = v
		}
	}
	if err := dev.PushAdapters(); err != nil {
		t.Fatal(err)
	}
	ho, err := host.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	do, err := dev.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	if len(ho) != len(do) {
		t.Fatalf("override count host %d device %d", len(ho), len(do))
	}
	for name, a := range ho {
		b, ok := do[name]
		if !ok {
			t.Fatalf("device missing override %s", name)
		}
		if a.Type != b.Type {
			t.Fatalf("%s type %v != %v", name, a.Type, b.Type)
		}
		if !bytes.Equal(a.Raw, b.Raw) {
			t.Fatalf("%s bytes differ (%d vs %d)", name, len(a.Raw), len(b.Raw))
		}
	}

	buf := tinyQwen4MTPGGUF(t)
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	set, err := gguf.NewSet([]*gguf.File{g})
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir() + "/merged-device-mtp.gguf"
	if err := dev.WriteMerged(set, out); err != nil {
		t.Fatal(err)
	}
	mg, err := gguf.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer mg.Close()
	for name, want := range do {
		ti, ok := mg.Tensor(name)
		if !ok {
			t.Fatalf("merged tensor %s missing", name)
		}
		got, err := mg.ReadTensor(ti)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want.Raw) {
			t.Fatalf("%s streaming bytes differ from device Overrides", name)
		}
	}
}

func TestDeviceQwen4OverridesMatchHost(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	host := NewQwen4Model(cfg, w, lo, 5)
	be := cpu.New()
	dev, err := NewDeviceQwen4Model(be, cfg, w, 6, lo, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Free()
	hp, dp := host.Params(), dev.Params()
	if len(hp) != len(dp) {
		t.Fatalf("param count host %d device %d", len(hp), len(dp))
	}
	for i := range dp {
		for j := range dp[i].F32 {
			v := float32((i*17+j*13)%19-9) * 0.01
			dp[i].F32[j] = v
			hp[i].F32[j] = v
		}
	}
	if err := dev.PushAdapters(); err != nil {
		t.Fatal(err)
	}
	ho, err := host.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	do, err := dev.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	if len(ho) != len(do) {
		t.Fatalf("override count host %d device %d", len(ho), len(do))
	}
	for name, a := range ho {
		b, ok := do[name]
		if !ok {
			t.Fatalf("device missing override %s", name)
		}
		if a.Type != b.Type {
			t.Fatalf("%s type %v != %v", name, a.Type, b.Type)
		}
		if !bytes.Equal(a.Raw, b.Raw) {
			t.Fatalf("%s bytes differ (%d vs %d)", name, len(a.Raw), len(b.Raw))
		}
	}
}
