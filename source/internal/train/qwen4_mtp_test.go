package train

import (
	"bytes"
	"math"
	"reflect"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

// TestQwen4MTPForwardMatchesInference compares the training MTP block with the
// incremental Model.ForwardMTP path. The adapters start at zero (B=0), so the
// training graph reduces to the same base model.
func TestQwen4MTPForwardMatchesInference(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
	if cfg.MTPCount != 1 || cfg.MTPLayer != cfg.NLayer {
		t.Fatalf("MTP config: count=%d layer=%d trunk=%d", cfg.MTPCount, cfg.MTPLayer, cfg.NLayer)
	}
	if w.MTP == nil || w.MTPEhProj == nil || w.MTPHCHeadUp == nil {
		t.Fatal("MTP weights not loaded")
	}
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	m := NewQwen4Model(cfg, w, lo, 7)
	tokens := []int32{1, 2, 3, 4}

	inf := qwen4.NewModel(w)
	res, err := inf.Forward(tokens, qwen4.ForwardOptions{CaptureHidden: true})
	if err != nil {
		t.Fatal(err)
	}
	if res.NextN == nil {
		t.Fatal("trunk did not capture the pre-head residual")
	}
	got := m.MTPLogits(tokens)
	if got == nil {
		t.Fatal("training graph has no MTP logits")
	}
	if len(got.F32) != cfg.NVocab*len(tokens) {
		t.Fatalf("MTP logits [%d]", len(got.F32))
	}

	n, hc := cfg.NEmbd, cfg.HC
	emb0, err := w.TokenEmbd.GetRows([]int32{tokens[0]})
	if err != nil {
		t.Fatal(err)
	}
	st := qwen4.NewState(cfg)
	for pos := 0; pos < len(tokens); pos++ {
		prev := compute.NewF32(n, hc, 1)
		if pos == 0 {
			for s := 0; s < hc; s++ {
				copy(prev.F32[s*n:(s+1)*n], emb0.F32)
			}
		} else {
			copy(prev.F32, res.NextN.F32[(pos-1)*n*hc:pos*n*hc])
		}
		r, err := inf.ForwardMTP(tokens[pos], prev, int32(pos), st)
		if err != nil {
			t.Fatalf("position %d: %v", pos, err)
		}
		for v := 0; v < cfg.NVocab; v++ {
			want := got.F32[v+pos*cfg.NVocab]
			diff := math.Abs(float64(r.Logits.F32[v] - want))
			scale := math.Max(1, math.Abs(float64(want)))
			if diff > 2e-3*scale {
				t.Fatalf("position %d logit %d: incremental %g training %g", pos, v, r.Logits.F32[v], want)
			}
		}
	}
}

func findMTPEntry(t *testing.T, m *Qwen4Model, name string) (int, *qwen4LoraEntry) {
	t.Helper()
	for i, e := range m.entries {
		if e.name == name {
			return i, e
		}
	}
	t.Fatalf("adapter %s not found", name)
	return 0, nil
}

func TestQwen4MTPGradients(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	m := NewQwen4Model(cfg, w, lo, 13)
	ex := Example{Tokens: []int32{1, 2, 3, 4}, LossMask: []bool{true, true, true, true}}

	// B starts at zero, which would make dL/dA zero. Give the tested adapters a
	// deterministic nonzero B so both factors receive a gradient.
	for _, name := range []string{"blk.2.nextn.eh_proj.weight", "blk.2.attn_q.weight"} {
		_, e := findMTPEntry(t, m, name)
		for i := range e.l.B.F32 {
			e.l.B.F32[i] = float32((i%7)-3) * 0.02
		}
	}
	baseLoss, grads, err := m.ForwardBackward(ex)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(baseLoss)) || math.IsInf(float64(baseLoss), 0) {
		t.Fatalf("loss = %g", baseLoss)
	}

	lossAt := func() float32 {
		l, _, err := m.ForwardBackward(ex)
		if err != nil {
			t.Fatal(err)
		}
		return l
	}
	eps := float32(1e-3)
	for _, name := range []string{"blk.2.nextn.eh_proj.weight", "blk.2.attn_q.weight"} {
		idx, e := findMTPEntry(t, m, name)
		for _, factor := range []int{0, 1} {
			param := e.l.A
			grad := grads[2*idx]
			if factor == 1 {
				param = e.l.B
				grad = grads[2*idx+1]
			}
			if grad == nil {
				t.Fatalf("%s factor %d has no gradient", name, factor)
			}
			for _, j := range []int{0, len(param.F32) / 2, len(param.F32) - 1} {
				orig := param.F32[j]
				param.F32[j] = orig + eps
				fp := lossAt()
				param.F32[j] = orig - eps
				fm := lossAt()
				param.F32[j] = orig
				num := float64(fp-fm) / (2 * float64(eps))
				analytic := float64(grad.F32[j])
				if math.Abs(num-analytic) > 2e-2*math.Max(1, math.Abs(num)) {
					t.Fatalf("%s factor %d elem %d: analytic %g numeric %g", name, factor, j, analytic, num)
				}
			}
		}
	}
}

// TestQwen4MTPOverfit checks the auxiliary loss is trainable: a few SGD steps
// on the adapters should reduce the combined trunk+MTP loss on one example.
func TestQwen4MTPOverfit(t *testing.T) {
	cfg, w := tinyQwen4MTPWeights(t)
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	m := NewQwen4Model(cfg, w, lo, 21)
	ex := Example{Tokens: []int32{1, 2, 3, 4}, LossMask: []bool{true, true, true, true}}
	loss0, _, err := m.ForwardBackward(ex)
	if err != nil {
		t.Fatal(err)
	}
	lr := float32(0.05)
	for step := 0; step < 20; step++ {
		_, grads, err := m.ForwardBackward(ex)
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range m.Params() {
			if grads[i] == nil {
				continue
			}
			for j := range p.F32 {
				p.F32[j] -= lr * grads[i].F32[j]
			}
		}
	}
	loss1, _, err := m.ForwardBackward(ex)
	if err != nil {
		t.Fatal(err)
	}
	if !(loss1 < loss0) {
		t.Fatalf("loss did not decrease: %g -> %g", loss0, loss1)
	}
}

// TestQwen4MTPMerge checks the nextn and MTP-block adapters pass through the
// merged override path with their GGUF names.
func TestQwen4MTPMerge(t *testing.T) {
	buf := tinyQwen4MTPGGUF(t)
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	set, err := gguf.NewSet([]*gguf.File{g})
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
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	m := NewQwen4Model(cfg, w, lo, 7)
	if _, _, err := m.ForwardBackward(Example{Tokens: []int32{1, 2, 3, 4}, LossMask: []bool{true, true, true, true}}); err != nil {
		t.Fatal(err)
	}
	ov, err := m.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"blk.2.attn_q.weight",
		"blk.2.ffn_down_shexp.weight",
		"blk.2.ffn_down_exps.weight",
		"blk.2.nextn.eh_proj.weight",
		"blk.2.nextn.hc_head_down.weight",
		"blk.2.nextn.hc_head_up.weight",
	} {
		if _, ok := ov[name]; !ok {
			t.Fatalf("missing override %s", name)
		}
	}
	out := t.TempDir() + "/merged-mtp.gguf"
	if err := m.WriteMerged(set, out); err != nil {
		t.Fatal(err)
	}
	mg, err := gguf.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer mg.Close()
	if len(mg.Tensors) != len(g.Tensors) {
		t.Fatalf("merged tensors %d want %d", len(mg.Tensors), len(g.Tensors))
	}
	for name, want := range ov {
		ti, ok := mg.Tensor(name)
		if !ok {
			t.Fatalf("merged tensor %s missing", name)
		}
		got, err := mg.ReadTensor(ti)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want.Raw) {
			t.Fatalf("%s streaming bytes differ from Overrides", name)
		}
	}
}

// TestQwen4MTPSpeculativeStats checks that speculative generation reports draft
// statistics and still matches plain greedy decoding.
func TestQwen4MTPSpeculativeStats(t *testing.T) {
	_, w := tinyQwen4MTPWeights(t)
	m := qwen4.NewModel(w)
	prompt := []int32{1, 2, 3}
	var stats qwen4.SpecStats
	spec, err := m.Generate(prompt, qwen4.GenerateOptions{
		MaxTokens: 6, Speculative: true, DraftMax: 3, SpecStats: &stats,
	})
	if err != nil {
		t.Fatal(err)
	}
	plain, err := m.Generate(prompt, qwen4.GenerateOptions{MaxTokens: 6})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(spec, plain) {
		t.Fatalf("speculative %v != plain %v", spec, plain)
	}
	if stats.Rounds == 0 || stats.Drafted == 0 {
		t.Fatalf("no speculative drafts: %+v", stats)
	}
	if stats.Accepted < 0 || stats.Accepted > stats.Drafted {
		t.Fatalf("accepted %d outside drafted %d", stats.Accepted, stats.Drafted)
	}
	if stats.Rate() < 0 || stats.Rate() > 1 {
		t.Fatalf("acceptance rate %g", stats.Rate())
	}
}
