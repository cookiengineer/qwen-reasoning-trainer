package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

func TestQwen4StateCloneExact(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	m := qwen4.NewModel(w)
	st := qwen4.NewState(cfg)
	res, err := m.Forward([]int32{1, 2, 3, 4, 5}, qwen4.ForwardOptions{State: st, CaptureHidden: true})
	if err != nil {
		t.Fatal(err)
	}
	_ = res
	for step := 0; step < 4; step++ {
		cl := st.Clone()
		tok := int32(6 + step)
		pos := int32(5 + step)
		a, err := m.Forward([]int32{tok}, qwen4.ForwardOptions{State: st, Positions: []int32{pos}, CaptureHidden: true})
		if err != nil {
			t.Fatal(err)
		}
		b, err := m.Forward([]int32{tok}, qwen4.ForwardOptions{State: cl, Positions: []int32{pos}, CaptureHidden: true})
		if err != nil {
			t.Fatal(err)
		}
		if len(a.Logits.F32) != len(b.Logits.F32) {
			t.Fatal("logit size")
		}
		for i := range a.Logits.F32 {
			if math.Abs(float64(a.Logits.F32[i]-b.Logits.F32[i])) > 1e-5 {
				t.Fatalf("step %d logit %d: original %g clone %g", step, i, a.Logits.F32[i], b.Logits.F32[i])
			}
		}
	}
}

func TestQwen4BatchMatchesSequential(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	m := qwen4.NewModel(w)
	st := qwen4.NewState(cfg)
	if _, err := m.Forward([]int32{1, 2, 3, 4, 5}, qwen4.ForwardOptions{State: st}); err != nil {
		t.Fatal(err)
	}
	cl := st.Clone()
	batch := []int32{6, 7, 8, 9}
	b, err := m.Forward(batch, qwen4.ForwardOptions{State: cl, Positions: []int32{5, 6, 7, 8}})
	if err != nil {
		t.Fatal(err)
	}
	var a *qwen4.ForwardResult
	for i, tok := range batch {
		a, err = m.Forward([]int32{tok}, qwen4.ForwardOptions{State: st, Positions: []int32{int32(5 + i)}, LastTokenOnly: true})
		if err != nil {
			t.Fatal(err)
		}
	}
	last := &struct{ f []float32 }{}
	last.f = b.Logits.F32[len(b.Logits.F32)-len(a.Logits.F32):]
	for i := range a.Logits.F32 {
		if math.Abs(float64(a.Logits.F32[i]-last.f[i])) > 1e-5 {
			t.Fatalf("batch vs sequential logit %d: %g vs %g", i, a.Logits.F32[i], last.f[i])
		}
	}
}
