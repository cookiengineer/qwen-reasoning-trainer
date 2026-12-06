package train

import (
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// TestQwen4QSAChunkedContinuation checks that a prefix+suffix forward with a
// persistent host state matches one full pass, including the QSA pooled keys.
func TestQwen4QSAChunkedContinuation(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	m := qwen4.NewModel(w)
	const T = 12
	tokens := make([]int32, T)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	full, err := m.Forward(tokens, qwen4.ForwardOptions{})
	if err != nil {
		t.Fatal(err)
	}
	vocab := cfg.NVocab
	st := qwen4.NewState(cfg)
	pre, err := m.Forward(tokens[:6], qwen4.ForwardOptions{State: st})
	if err != nil {
		t.Fatal(err)
	}
	positions := []int32{6, 7, 8, 9, 10, 11}
	suf, err := m.Forward(tokens[6:], qwen4.ForwardOptions{State: st, Positions: positions})
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, got *qwen4.ForwardResult, offset int) {
		for tok := 0; tok < 6; tok++ {
			for v := 0; v < vocab; v++ {
				want := full.Logits.F32[v+(offset+tok)*vocab]
				diff := math.Abs(float64(got.Logits.F32[v+tok*vocab] - want))
				scale := math.Max(1, math.Abs(float64(want)))
				if diff > 2e-4*scale {
					t.Fatalf("%s token %d logit %d: chunked %g full %g", name, offset+tok, v, got.Logits.F32[v+tok*vocab], want)
				}
			}
		}
	}
	check("prefix", pre, 0)
	check("suffix", suf, 6)
}
