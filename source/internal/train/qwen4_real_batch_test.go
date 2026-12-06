package train

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

func TestQwen4RealBatchSequential(t *testing.T) {
	path := os.Getenv("QWEN4_REAL")
	if path == "" {
		t.Skip("set QWEN4_REAL")
	}
	set, err := gguf.OpenSetPath(path)
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	mc, err := modelcfg.FromGGUF(set)
	if err != nil {
		t.Fatal(err)
	}
	w, err := qwen4.LoadFromGGUF(set, mc)
	if err != nil {
		t.Fatal(err)
	}
	m := qwen4.NewModel(w)
	if os.Getenv("QWEN4_REAL_BACKEND") != "" {
		be, err := vulkan.New()
		if err != nil {
			t.Fatal(err)
		}
		defer be.Close()
		m.Backend = be
	}
	st := qwen4.NewState(m.Cfg)
	prompt := []int32{760, 11153, 7489, 364, 6414, 369}
	if _, err := m.Forward(prompt, qwen4.ForwardOptions{State: st, CaptureHidden: true}); err != nil {
		t.Fatal(err)
	}
	pre := []int32{30994, 11, 13849, 494, 279, 18867, 3299, 359}
	pos := int32(len(prompt))
	for _, tok := range pre {
		if _, err := m.Forward([]int32{tok}, qwen4.ForwardOptions{State: st, Positions: []int32{pos}, LastTokenOnly: true}); err != nil {
			t.Fatal(err)
		}
		pos++
	}
	cl := st.Clone()
	batch := []int32{3974, 367, 4282, 271}
	b, err := m.Forward(batch, qwen4.ForwardOptions{State: cl, Positions: []int32{pos, pos + 1, pos + 2, pos + 3}})
	if err != nil {
		t.Fatal(err)
	}
	var a *qwen4.ForwardResult
	seqArgs := make([]int, len(batch))
	for i, tok := range batch {
		a, err = m.Forward([]int32{tok}, qwen4.ForwardOptions{State: st, Positions: []int32{pos + int32(i)}, LastTokenOnly: true})
		if err != nil {
			t.Fatal(err)
		}
		seqArgs[i] = argmax32(a.Logits.F32)
		fmt.Printf("seq after %d: argmax=%d\n", i, seqArgs[i])
	}
	v := m.Cfg.NVocab
	for i := range batch {
		col := b.Logits.F32[i*v : (i+1)*v]
		fmt.Printf("batch col %d: argmax=%d (seq %d)\n", i, argmax32(col), seqArgs[i])
	}
	off := len(b.Logits.F32) - len(a.Logits.F32)
	var maxErr float64
	for i := range a.Logits.F32 {
		e := math.Abs(float64(a.Logits.F32[i] - b.Logits.F32[off+i]))
		if e > maxErr {
			maxErr = e
		}
	}
	fmt.Printf("batch last argmax=%d maxErr=%g\n", argmax32(b.Logits.F32[len(b.Logits.F32)-len(a.Logits.F32):]), maxErr)
}

func argmax32(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}
