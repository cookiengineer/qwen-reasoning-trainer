package train

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func tinyQwen4GGUF(t *testing.T) []byte {
	t.Helper()
	return tinyQwen4GGUFWith(t, false)
}

// tinyQwen4MTPGGUF is the tiny model with a trailing MTP block and nextn
// tensors. It is used by the MTP training tests so the trunk-only tests keep
// their existing adapter layout.
func tinyQwen4MTPGGUF(t *testing.T) []byte {
	t.Helper()
	return tinyQwen4GGUFWith(t, true)
}

// tinyQwen4Q8GGUF is the tiny model with a Q8-compatible headDim (64). The Q8
// K/V kernels require headDim % 64 == 0.
func tinyQwen4Q8GGUF(t *testing.T) []byte {
	t.Helper()
	return tinyQwen4GGUFHead(t, false, 64)
}

func tinyQwen4GGUFWith(t *testing.T, withMTP bool) []byte {
	t.Helper()
	return tinyQwen4GGUFHead(t, withMTP, 4)
}

func tinyQwen4GGUFHead(t *testing.T, withMTP bool, headDim int) []byte {
	t.Helper()
	const (
		nHead   = 2
		nHeadKV = 1
		nRot    = 2
		nVocab  = 16
		nExp    = 4
		nExpUse = 2
		nFfExp  = 4
		nFfSh   = 4
		hc      = 2
		hcLR    = 2
		dConv   = 2
		dState  = 2
		dInner  = 4
		dtRank  = 2
		nGroup  = 2
	)
	nEmbd := nHead * headDim
	convDim := 2*(dState*nGroup) + dInner
	valueDim := dInner
	headVDim := dInner / dtRank
	nBlocks := 2
	if withMTP {
		nBlocks = 3
	}

	seed := uint32(12345)
	randF := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			seed = seed*1664525 + 1013904223
			out[i] = (float32(seed>>8)/float32(1<<24))*0.2 - 0.1
		}
		return out
	}
	var tensors []gguf.WriteTensor
	add := func(name string, dims ...int) {
		n := 1
		for _, d := range dims {
			n *= d
		}
		f := randF(n)
		raw := make([]byte, n*4)
		for i, v := range f {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		tensors = append(tensors, gguf.WriteTensor{Name: name, Dims: func() []uint64 {
			d := make([]uint64, len(dims))
			for i, v := range dims {
				d[i] = uint64(v)
			}
			return d
		}(), Type: quant.TypeF32, Data: raw})
	}
	norm := func(name string, dims ...int) {
		n := 1
		for _, d := range dims {
			n *= d
		}
		f := make([]float32, n)
		for i := range f {
			f[i] = 1
		}
		raw := make([]byte, n*4)
		for i, v := range f {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		tensors = append(tensors, gguf.WriteTensor{Name: name, Dims: func() []uint64 {
			d := make([]uint64, len(dims))
			for i, v := range dims {
				d[i] = uint64(v)
			}
			return d
		}(), Type: quant.TypeF32, Data: raw})
	}

	add("token_embd.weight", nEmbd, nVocab)
	add("output.weight", nEmbd, nVocab)
	norm("output_hc_norm.weight", hc*nEmbd)
	add("output_hc_down.weight", hc*nEmbd, hcLR)
	add("output_hc_up.weight", hcLR, hc*nEmbd)
	add("per_layer_token_embd.weight", nEmbd, 16)

	for il := 0; il < nBlocks; il++ {
		p := func(s string) string { return "blk." + string(rune('0'+il)) + "." + s }
		norm(p("hc_attn_norm.weight"), hc*nEmbd)
		norm(p("hc_ffn_norm.weight"), hc*nEmbd)
		add(p("hc_attn_down_inject.weight"), hc*nEmbd, hcLR+hc)
		add(p("hc_attn_up.weight"), hcLR, hc*nEmbd)
		add(p("hc_ffn_down_inject.weight"), hc*nEmbd, hcLR+hc)
		add(p("hc_ffn_up.weight"), hcLR, hc*nEmbd)
		add(p("ffn_gate_inp.weight"), nEmbd, nExp)
		add(p("ffn_gate_inp_shexp.weight"), nEmbd)
		add(p("ffn_gate_shexp.weight"), nEmbd, nFfSh)
		add(p("ffn_up_shexp.weight"), nEmbd, nFfSh)
		add(p("ffn_down_shexp.weight"), nFfSh, nEmbd)
		add(p("ffn_gate_exps.weight"), nEmbd, nFfExp, nExp)
		add(p("ffn_up_exps.weight"), nEmbd, nFfExp, nExp)
		add(p("ffn_down_exps.weight"), nFfExp, nEmbd, nExp)
		if il == 0 {
			add(p("attn_qkv_gate.weight"), nEmbd, convDim+valueDim)
			add(p("ssm_out.weight"), valueDim, nEmbd)
			add(p("ssm_beta_alpha.weight"), nEmbd, 2*dtRank)
			add(p("ssm_conv1d.weight"), dConv, convDim)
			norm(p("ssm_norm.weight"), headVDim)
			add(p("ssm_a"), dtRank)
			add(p("ssm_dt.bias"), dtRank)
			// PLE layer
			add(p("ple_key.weight"), nEmbd, hc*nEmbd)
			add(p("ple_value.weight"), nEmbd, nEmbd)
			norm(p("ple_norm_key.weight"), hc*nEmbd)
			norm(p("ple_norm_query.weight"), hc*nEmbd)
			norm(p("ple_norm_conv.weight"), hc*nEmbd)
			add(p("ple_conv1d.weight"), 2, hc*nEmbd)
		} else {
			add(p("attn_q.weight"), nEmbd, 2*nHead*headDim)
			add(p("attn_k.weight"), nEmbd, nHeadKV*headDim)
			add(p("attn_v.weight"), nEmbd, nHeadKV*headDim)
			add(p("attn_output.weight"), nHead*headDim, nEmbd)
			norm(p("attn_q_norm.weight"), headDim)
			norm(p("attn_k_norm.weight"), headDim)
			if il == 1 {
				add(p("indexer.q_proj.weight"), nEmbd, 1*2)
				add(p("indexer.k_proj.weight"), nEmbd, 2)
				norm(p("indexer.q_norm.weight"), 2)
				norm(p("indexer.k_norm.weight"), 2)
			}
		}
	}
	if withMTP {
		p := "blk.2.nextn."
		norm(p+"enorm.weight", nEmbd)
		norm(p+"hnorm.weight", hc*nEmbd)
		add(p+"eh_proj.weight", 2*nEmbd, nEmbd)
		norm(p+"hc_head_norm.weight", hc*nEmbd)
		add(p+"hc_head_down.weight", hc*nEmbd, hcLR)
		add(p+"hc_head_up.weight", hcLR, hc*nEmbd)
	}

	u64arr := func(vals ...uint64) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Uint64Value(v)
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	u32arr := func(vals ...uint32) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Uint32Value(v)
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	boolArr := func(vals ...bool) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Value{Type: gguf.ValueTypeBool, Bool: v}
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	toks := make([]string, nVocab)
	for i := range toks {
		toks[i] = string(rune('a' + i))
	}
	compress := []uint32{0, 2}
	recurrent := []bool{true, false}
	if withMTP {
		compress = append(compress, 0)
		recurrent = append(recurrent, false)
	}
	kvs := []gguf.KV{
		{Key: "general.architecture", Value: gguf.StringValue("qwen4exp")},
		{Key: "qwen4exp.block_count", Value: gguf.Uint32Value(uint32(nBlocks))},
		{Key: "qwen4exp.embedding_length", Value: gguf.Uint32Value(uint32(nEmbd))},
		{Key: "qwen4exp.feed_forward_length", Value: gguf.Uint32Value(0)},
		{Key: "qwen4exp.attention.head_count", Value: gguf.Uint32Value(nHead)},
		{Key: "qwen4exp.attention.head_count_kv", Value: gguf.Uint32Value(nHeadKV)},
		{Key: "qwen4exp.attention.key_length", Value: gguf.Uint32Value(uint32(headDim))},
		{Key: "qwen4exp.attention.value_length", Value: gguf.Uint32Value(uint32(headDim))},
		{Key: "qwen4exp.context_length", Value: gguf.Uint32Value(64)},
		{Key: "qwen4exp.rope.freq_base", Value: gguf.Float32Value(10000)},
		{Key: "qwen4exp.rope.dimension_count", Value: gguf.Uint32Value(nRot)},
		{Key: "qwen4exp.attention.layer_norm_rms_epsilon", Value: gguf.Float32Value(1e-6)},
		{Key: "qwen4exp.full_attention_interval", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.ssm.conv_kernel", Value: gguf.Uint32Value(dConv)},
		{Key: "qwen4exp.ssm.inner_size", Value: gguf.Uint32Value(dInner)},
		{Key: "qwen4exp.ssm.state_size", Value: gguf.Uint32Value(dState)},
		{Key: "qwen4exp.ssm.time_step_rank", Value: gguf.Uint32Value(dtRank)},
		{Key: "qwen4exp.ssm.group_count", Value: gguf.Uint32Value(nGroup)},
		{Key: "qwen4exp.expert_count", Value: gguf.Uint32Value(nExp)},
		{Key: "qwen4exp.expert_used_count", Value: gguf.Uint32Value(nExpUse)},
		{Key: "qwen4exp.expert_feed_forward_length", Value: gguf.Uint32Value(nFfExp)},
		{Key: "qwen4exp.expert_shared_feed_forward_length", Value: gguf.Uint32Value(nFfSh)},
		{Key: "qwen4exp.hyper_connection.count", Value: gguf.Uint32Value(hc)},
		{Key: "qwen4exp.hyper_connection.low_rank", Value: gguf.Uint32Value(hcLR)},
		{Key: "qwen4exp.attention.indexer.head_count", Value: gguf.Uint32Value(1)},
		{Key: "qwen4exp.attention.indexer.key_length", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.attention.indexer.top_k", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.attention.compress_ratios", Value: u32arr(compress...)},
		{Key: "qwen4exp.attention.recurrent_layers", Value: boolArr(recurrent...)},
		{Key: "qwen4exp.ple.layers", Value: u32arr(0)},
		{Key: "qwen4exp.ple.ngram_size", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.ple.heads_per_ngram", Value: gguf.Uint32Value(1)},
		{Key: "qwen4exp.ple.conv_kernel", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.embedding_length_per_layer_input", Value: gguf.Uint32Value(uint32(nEmbd))},
		{Key: "qwen4exp.ple.eos_token_id", Value: gguf.Uint32Value(15)},
		{Key: "qwen4exp.ple.image_token_id", Value: gguf.Uint32Value(15)},
		{Key: "qwen4exp.ple.head_offsets", Value: u64arr(0)},
		{Key: "qwen4exp.ple.head_vocab_sizes", Value: u64arr(16)},
		{Key: "qwen4exp.ple.layer_multipliers", Value: u64arr(1, 1)},
		{Key: "tokenizer.ggml.tokens", Value: gguf.StringArray(toks)},
	}
	if withMTP {
		kvs = append(kvs, gguf.KV{Key: "qwen4exp.nextn_predict_layers", Value: gguf.Uint32Value(1)})
	}
	buf, err := gguf.Encode(kvs, tensors)
	if err != nil {
		t.Fatal(err)
	}
	return buf
}

func TestQwen4ForwardBackward(t *testing.T) {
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
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	m := NewQwen4Model(cfg, w, lo, 7)
	loss, grads, err := m.ForwardBackward(Example{
		Tokens:   []int32{1, 2, 3, 4},
		LossMask: []bool{false, true, true, true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
		t.Fatalf("loss = %g", loss)
	}
	if len(grads) != len(m.Params()) {
		t.Fatalf("grads = %d params = %d", len(grads), len(m.Params()))
	}
	nonzero := 0
	for _, g := range grads {
		if g == nil {
			continue
		}
		for _, v := range g.F32 {
			if v != 0 {
				nonzero++
				break
			}
		}
	}
	if nonzero == 0 {
		t.Fatal("no non-zero adapter gradients")
	}
	t.Logf("loss=%g params=%d nonzero_grads=%d", loss, len(m.Params()), nonzero)
}

func TestQwen4Merge(t *testing.T) {
	buf := tinyQwen4GGUF(t)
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
	if _, _, err := m.ForwardBackward(Example{Tokens: []int32{1, 2, 3, 4}, LossMask: []bool{false, true, true, true}}); err != nil {
		t.Fatal(err)
	}
	ov, err := m.Overrides()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ov["blk.0.ffn_down_exps.weight"]; !ok {
		t.Fatal("expert parent override missing")
	}
	if _, ok := ov["blk.0.ffn_down_shexp.weight"]; !ok {
		t.Fatal("shared expert override missing")
	}
	out := t.TempDir() + "/merged.gguf"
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
	// The streaming writer must emit exactly the same bytes as the eager
	// Overrides map.
	for name, want := range ov {
		ti, ok := mg.Tensor(name)
		if !ok {
			t.Fatalf("merged tensor %s missing", name)
		}
		if ti.Type != want.Type {
			t.Fatalf("%s type %v want %v", name, ti.Type, want.Type)
		}
		got, err := mg.ReadTensor(ti)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want.Raw) {
			t.Fatalf("%s streaming bytes differ from Overrides (%d vs %d)", name, len(got), len(want.Raw))
		}
	}
}
