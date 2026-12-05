package qwen4

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func tinyQwen4(t *testing.T) (*Model, []int32) {
	t.Helper()
	const (
		nEmbd   = 8
		nHead   = 2
		nHeadKV = 1
		headDim = 4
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
	convDim := 2*(dState*nGroup) + dInner
	valueDim := dInner
	headVDim := dInner / dtRank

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

	for il := 0; il < 2; il++ {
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
			add(p("indexer.q_proj.weight"), nEmbd, 1*2)
			add(p("indexer.k_proj.weight"), nEmbd, 2)
			norm(p("indexer.q_norm.weight"), 2)
			norm(p("indexer.k_norm.weight"), 2)
		}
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
	kvs := []gguf.KV{
		{Key: "general.architecture", Value: gguf.StringValue("qwen4exp")},
		{Key: "qwen4exp.block_count", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.embedding_length", Value: gguf.Uint32Value(nEmbd)},
		{Key: "qwen4exp.feed_forward_length", Value: gguf.Uint32Value(0)},
		{Key: "qwen4exp.attention.head_count", Value: gguf.Uint32Value(nHead)},
		{Key: "qwen4exp.attention.head_count_kv", Value: gguf.Uint32Value(nHeadKV)},
		{Key: "qwen4exp.attention.key_length", Value: gguf.Uint32Value(headDim)},
		{Key: "qwen4exp.attention.value_length", Value: gguf.Uint32Value(headDim)},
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
		{Key: "qwen4exp.attention.compress_ratios", Value: u32arr(0, 2)},
		{Key: "qwen4exp.attention.recurrent_layers", Value: boolArr(true, false)},
		{Key: "qwen4exp.ple.layers", Value: u32arr(0)},
		{Key: "qwen4exp.ple.ngram_size", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.ple.heads_per_ngram", Value: gguf.Uint32Value(1)},
		{Key: "qwen4exp.ple.conv_kernel", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.embedding_length_per_layer_input", Value: gguf.Uint32Value(nEmbd)},
		{Key: "qwen4exp.ple.eos_token_id", Value: gguf.Uint32Value(15)},
		{Key: "qwen4exp.ple.image_token_id", Value: gguf.Uint32Value(15)},
		{Key: "qwen4exp.ple.head_offsets", Value: u64arr(0)},
		{Key: "qwen4exp.ple.head_vocab_sizes", Value: u64arr(16)},
		{Key: "qwen4exp.ple.layer_multipliers", Value: u64arr(1, 1)},
		{Key: "tokenizer.ggml.tokens", Value: gguf.StringArray(toks)},
	}
	buf, err := gguf.Encode(kvs, tensors)
	if err != nil {
		t.Fatal(err)
	}
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		t.Fatal(err)
	}
	w, err := LoadFromGGUF(g, mc)
	if err != nil {
		t.Fatal(err)
	}
	return NewModel(w), []int32{1, 2, 3}
}

func TestForwardIncremental(t *testing.T) {
	m, tokens := tinyQwen4(t)
	fullState := NewState(m.Cfg)
	full, err := m.Forward(tokens, ForwardOptions{State: fullState, LastTokenOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	st := NewState(m.Cfg)
	if _, err := m.Forward(tokens[:2], ForwardOptions{State: st, LastTokenOnly: true}); err != nil {
		t.Fatal(err)
	}
	inc, err := m.Forward(tokens[2:], ForwardOptions{State: st, LastTokenOnly: true, Positions: []int32{2}})
	if err != nil {
		t.Fatal(err)
	}
	if len(full.Logits.F32) != len(inc.Logits.F32) {
		t.Fatalf("logits length %d vs %d", len(full.Logits.F32), len(inc.Logits.F32))
	}
	for i := range full.Logits.F32 {
		if diff := math.Abs(float64(full.Logits.F32[i] - inc.Logits.F32[i])); diff > 1e-4 {
			t.Fatalf("logit %d: full %g incremental %g diff %g", i, full.Logits.F32[i], inc.Logits.F32[i], diff)
		}
	}
}

func TestForwardIncrementalHidden(t *testing.T) {
	m, tokens := tinyQwen4(t)
	fullState := NewState(m.Cfg)
	full, err := m.Forward(tokens, ForwardOptions{State: fullState, RecordHidden: true})
	if err != nil {
		t.Fatal(err)
	}
	st := NewState(m.Cfg)
	pre, err := m.Forward(tokens[:2], ForwardOptions{State: st, RecordHidden: true})
	if err != nil {
		t.Fatal(err)
	}
	inc, err := m.Forward(tokens[2:], ForwardOptions{State: st, RecordHidden: true, Positions: []int32{2}})
	if err != nil {
		t.Fatal(err)
	}
	n := m.Cfg.NEmbd
	for k := 0; k < len(full.Hidden); k++ {
		lastFull := full.Hidden[k].F32[2*n:]
		lastInc := inc.Hidden[k].F32[0:n]
		var maxDiff float64
		for i := 0; i < n; i++ {
			d := math.Abs(float64(lastFull[i] - lastInc[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		t.Logf("block %d full-vs-incremental max diff %g", k, maxDiff)
		if k >= 1 {
			lastPre := pre.Hidden[k].F32[n : 2*n]
			fullMid := full.Hidden[k].F32[n : 2*n]
			var midDiff float64
			for i := 0; i < n; i++ {
				d := math.Abs(float64(lastPre[i] - fullMid[i]))
				if d > midDiff {
					midDiff = d
				}
			}
			t.Logf("block %d prefill-vs-full-token1 max diff %g", k, midDiff)
		}
	}
}

func TestForwardPrefixCausality(t *testing.T) {
	m, tokens := tinyQwen4(t)
	n := m.Cfg.NEmbd
	fullState := NewState(m.Cfg)
	full, err := m.Forward(tokens, ForwardOptions{State: fullState, RecordHidden: true})
	if err != nil {
		t.Fatal(err)
	}
	for length := 1; length <= len(tokens); length++ {
		st := NewState(m.Cfg)
		pre, err := m.Forward(tokens[:length], ForwardOptions{State: st, RecordHidden: true})
		if err != nil {
			t.Fatal(err)
		}
		for k := 1; k < len(full.Hidden); k++ {
			for pos := 0; pos < length; pos++ {
				var maxDiff float64
				for d := 0; d < n; d++ {
					a := pre.Hidden[k].F32[d+pos*n]
					b := full.Hidden[k].F32[d+pos*n]
					if diff := math.Abs(float64(a - b)); diff > maxDiff {
						maxDiff = diff
					}
				}
				if maxDiff > 1e-5 {
					t.Logf("length %d block %d token %d prefix diff %g", length, k, pos, maxDiff)
				}
			}
		}
	}
}

func TestLayer0Stages(t *testing.T) {
	m, tokens := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	run := func(length int) (*compute.Tensor, *compute.Tensor, *compute.Tensor, *compute.Tensor, *compute.Tensor) {
		st := NewState(cfg)
		emb, err := m.W.TokenEmbd.GetRows(tokens[:length])
		if err != nil {
			t.Fatal(err)
		}
		x := compute.NewF32(cfg.NEmbd, cfg.HC, length)
		for t := 0; t < length; t++ {
			for s := 0; s < cfg.HC; s++ {
				copy(x.F32[s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC:(s+1)*cfg.NEmbd+t*cfg.NEmbd*cfg.HC], emb.F32[t*cfg.NEmbd:(t+1)*cfg.NEmbd])
			}
		}
		if err := m.pleLayer(lw, x, tokens[:length], st); err != nil {
			t.Fatal(err)
		}
		xPle := x.Clone()
		mixed, inject, err := m.hcMix(x, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
		if err != nil {
			t.Fatal(err)
		}
		attn, err := m.linearAttn(lw, mixed, st, 0)
		if err != nil {
			t.Fatal(err)
		}
		hcCombine(x, attn, inject, cfg)
		mixed, inject, err = m.hcMix(x, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject)
		if err != nil {
			t.Fatal(err)
		}
		ffn, err := m.moe(lw, mixed)
		if err != nil {
			t.Fatal(err)
		}
		hcCombine(x, ffn, inject, cfg)
		return xPle, mixed, attn, ffn, x
	}
	compare := func(name string, a, b *compute.Tensor, n int) {
		var max float64
		for i := 0; i < n; i++ {
			if d := math.Abs(float64(a.F32[i] - b.F32[i])); d > max {
				max = d
			}
		}
		t.Logf("%s max diff %g", name, max)
	}
	p1, m1, a1, f1, x1 := run(1)
	p2, m2, a2, f2, x2 := run(2)
	p3, m3, a3, f3, x3 := run(3)
	n := cfg.NEmbd
	compare("ple token0 len1-vs-len3", &compute.Tensor{F32: p1.F32[0:n]}, &compute.Tensor{F32: p3.F32[0:n]}, n)
	compare("ple token0 len2-vs-len3", &compute.Tensor{F32: p2.F32[0:n]}, &compute.Tensor{F32: p3.F32[0:n]}, n)
	compare("ple token1 len2-vs-len3", &compute.Tensor{F32: p2.F32[n : 2*n]}, &compute.Tensor{F32: p3.F32[n : 2*n]}, n)
	compare("mixed token0 len1-vs-len3", &compute.Tensor{F32: m1.F32[0:n]}, &compute.Tensor{F32: m3.F32[0:n]}, n)
	compare("mixed token0 len2-vs-len3", &compute.Tensor{F32: m2.F32[0:n]}, &compute.Tensor{F32: m3.F32[0:n]}, n)
	compare("mixed token1 len2-vs-len3", &compute.Tensor{F32: m2.F32[n : 2*n]}, &compute.Tensor{F32: m3.F32[n : 2*n]}, n)
	compare("attn token0 len1-vs-len3", &compute.Tensor{F32: a1.F32[0:n]}, &compute.Tensor{F32: a3.F32[0:n]}, n)
	compare("attn token0 len2-vs-len3", &compute.Tensor{F32: a2.F32[0:n]}, &compute.Tensor{F32: a3.F32[0:n]}, n)
	compare("attn token1 len2-vs-len3", &compute.Tensor{F32: a2.F32[n : 2*n]}, &compute.Tensor{F32: a3.F32[n : 2*n]}, n)
	compare("ffn token0 len1-vs-len3", &compute.Tensor{F32: f1.F32[0:n]}, &compute.Tensor{F32: f3.F32[0:n]}, n)
	compare("ffn token0 len2-vs-len3", &compute.Tensor{F32: f2.F32[0:n]}, &compute.Tensor{F32: f3.F32[0:n]}, n)
	compare("ffn token1 len2-vs-len3", &compute.Tensor{F32: f2.F32[n : 2*n]}, &compute.Tensor{F32: f3.F32[n : 2*n]}, n)
	compare("x token0 len1-vs-len3", &compute.Tensor{F32: x1.F32[0:n]}, &compute.Tensor{F32: x3.F32[0:n]}, n)
	compare("x token0 len2-vs-len3", &compute.Tensor{F32: x2.F32[0:n]}, &compute.Tensor{F32: x3.F32[0:n]}, n)
	compare("x token1 len2-vs-len3", &compute.Tensor{F32: x2.F32[n : 2*n]}, &compute.Tensor{F32: x3.F32[n : 2*n]}, n)
}

func TestGatedDeltaNetCausality(t *testing.T) {
	sv, h, T := 2, 2, 3
	q := compute.NewF32(sv, h, T)
	k := compute.NewF32(sv, h, T)
	v := compute.NewF32(sv, h, T)
	g := compute.NewF32(1, h, T)
	b := compute.NewF32(1, h, T)
	for i := range q.F32 {
		q.F32[i] = float32(i%7) * 0.1
		k.F32[i] = float32(i%5) * 0.2
		v.F32[i] = float32(i%3) * 0.3
	}
	for i := range g.F32 {
		g.F32[i] = -0.1
		b.F32[i] = 0.5
	}
	state := compute.NewF32(sv, sv, h)
	out3, _, err := compute.GatedDeltaNet(q, k, v, g, b, state)
	if err != nil {
		t.Fatal(err)
	}
	q1 := &compute.Tensor{Dims: []int{sv, h, 1}, F32: q.F32[:sv*h]}
	k1 := &compute.Tensor{Dims: []int{sv, h, 1}, F32: k.F32[:sv*h]}
	v1 := &compute.Tensor{Dims: []int{sv, h, 1}, F32: v.F32[:sv*h]}
	g1 := &compute.Tensor{Dims: []int{1, h, 1}, F32: g.F32[:h]}
	b1 := &compute.Tensor{Dims: []int{1, h, 1}, F32: b.F32[:h]}
	out1, _, err := compute.GatedDeltaNet(q1, k1, v1, g1, b1, state)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < sv*h; i++ {
		if d := math.Abs(float64(out3.F32[i] - out1.F32[i])); d > 1e-9 {
			t.Fatalf("token0 element %d: T=3 %g T=1 %g diff %g", i, out3.F32[i], out1.F32[i], d)
		}
	}
}

func TestLinearAttnCausality(t *testing.T) {
	m, _ := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	h1 := compute.NewF32(cfg.NEmbd, 1)
	h3 := compute.NewF32(cfg.NEmbd, 3)
	for d := 0; d < cfg.NEmbd; d++ {
		h1.F32[d] = float32(d%5) * 0.1
		h3.F32[d] = h1.F32[d]
	}
	for d := 0; d < cfg.NEmbd; d++ {
		h3.F32[d+cfg.NEmbd] = 0.7
		h3.F32[d+2*cfg.NEmbd] = -0.3
	}
	o1, err := m.linearAttn(lw, h1, NewState(cfg), 0)
	if err != nil {
		t.Fatal(err)
	}
	h2 := compute.NewF32(cfg.NEmbd, 2)
	copy(h2.F32, h3.F32[:2*cfg.NEmbd])
	o2, err := m.linearAttn(lw, h2, NewState(cfg), 0)
	if err != nil {
		t.Fatal(err)
	}
	o3, err := m.linearAttn(lw, h3, NewState(cfg), 0)
	if err != nil {
		t.Fatal(err)
	}
	var max, max1 float64
	for d := 0; d < cfg.NEmbd; d++ {
		if diff := math.Abs(float64(o1.F32[d] - o3.F32[d])); diff > max {
			max = diff
		}
		if diff := math.Abs(float64(o2.F32[cfg.NEmbd+d] - o3.F32[cfg.NEmbd+d])); diff > max1 {
			max1 = diff
		}
	}
	t.Logf("linearAttn token0 T1-vs-T3 max diff %g; token1 T2-vs-T3 max diff %g", max, max1)
	if max > 1e-9 || max1 > 1e-9 {
		t.Fatalf("linearAttn is not causal: token0 %g token1 %g", max, max1)
	}
}

func TestSSMConvCausality(t *testing.T) {
	dConv, convDim := 2, 12
	sx1 := compute.NewF32(dConv, convDim, 1)
	sx3 := compute.NewF32(dConv+2, convDim, 1)
	for c := 0; c < convDim; c++ {
		for i := 0; i < dConv; i++ {
			v := float32(c*10+i) * 0.01
			sx1.F32[i+c*dConv] = v
			sx3.F32[i+c*(dConv+2)] = v
		}
	}
	for c := 0; c < convDim; c++ {
		sx3.F32[2+c*(dConv+2)] = 0.5
		sx3.F32[3+c*(dConv+2)] = -0.5
	}
	cw := compute.NewF32(dConv, convDim)
	for i := range cw.F32 {
		cw.F32[i] = float32(i%3) * 0.1
	}
	o1, err := compute.SSMConv(sx1, cw)
	if err != nil {
		t.Fatal(err)
	}
	o3, err := compute.SSMConv(sx3, cw)
	if err != nil {
		t.Fatal(err)
	}
	var max float64
	for c := 0; c < convDim; c++ {
		if diff := math.Abs(float64(o1.F32[c] - o3.F32[c])); diff > max {
			max = diff
		}
	}
	t.Logf("SSMConv token0 max diff %g", max)
	if max > 1e-9 {
		t.Fatalf("SSMConv is not causal: %g", max)
	}
}

func TestLinearAttnNoConvCausality(t *testing.T) {
	m, _ := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	oldDConv := cfg.DConv
	oldConv := lw.SSMConv1d
	cfg.DConv = 1
	lw.SSMConv1d = compute.NewF32(1, cfg.ConvDim())
	h1 := compute.NewF32(cfg.NEmbd, 1)
	h3 := compute.NewF32(cfg.NEmbd, 3)
	for d := 0; d < cfg.NEmbd; d++ {
		h1.F32[d] = float32(d%5) * 0.1
		h3.F32[d] = h1.F32[d]
		h3.F32[d+cfg.NEmbd] = 0.7
		h3.F32[d+2*cfg.NEmbd] = -0.3
	}
	o1, err := m.linearAttn(lw, h1, NewState(cfg), 0)
	if err != nil {
		t.Fatal(err)
	}
	o3, err := m.linearAttn(lw, h3, NewState(cfg), 0)
	if err != nil {
		t.Fatal(err)
	}
	cfg.DConv = oldDConv
	lw.SSMConv1d = oldConv
	var max float64
	for d := 0; d < cfg.NEmbd; d++ {
		if diff := math.Abs(float64(o1.F32[d] - o3.F32[d])); diff > max {
			max = diff
		}
	}
	t.Logf("linearAttn no-conv token0 T1-vs-T3 max diff %g", max)
}

func TestLinearAttnConvStage(t *testing.T) {
	m, _ := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	h1 := compute.NewF32(cfg.NEmbd, 1)
	h3 := compute.NewF32(cfg.NEmbd, 3)
	for d := 0; d < cfg.NEmbd; d++ {
		h1.F32[d] = float32(d%5) * 0.1
		h3.F32[d] = h1.F32[d]
		h3.F32[d+cfg.NEmbd] = 0.7
		h3.F32[d+2*cfg.NEmbd] = -0.3
	}
	qkv1, err := m.mm(lw.AttnQKVGate, h1)
	if err != nil {
		t.Fatal(err)
	}
	qkv3, err := m.mm(lw.AttnQKVGate, h3)
	if err != nil {
		t.Fatal(err)
	}
	convDim := cfg.ConvDim()
	var qkvDiff float64
	for ch := 0; ch < convDim; ch++ {
		if diff := math.Abs(float64(qkv1.F32[ch] - qkv3.F32[ch])); diff > qkvDiff {
			qkvDiff = diff
		}
	}
	t.Logf("qkv token0 diff %g", qkvDiff)
	build := func(qkv *compute.Tensor, T int) *compute.Tensor {
		ncs := cfg.DConv - 1 + T
		in := compute.NewF32(ncs, convDim, 1)
		for t := 0; t < T; t++ {
			for ch := 0; ch < convDim; ch++ {
				in.F32[(cfg.DConv-1+t)+ch*ncs] = qkv.F32[ch+t*convDim]
			}
		}
		return in
	}
	in1 := build(qkv1, 1)
	in3 := build(qkv3, 3)
	o1, err := compute.SSMConv(in1, lw.SSMConv1d)
	if err != nil {
		t.Fatal(err)
	}
	o3, err := compute.SSMConv(in3, lw.SSMConv1d)
	if err != nil {
		t.Fatal(err)
	}
	var convDiff float64
	for ch := 0; ch < convDim; ch++ {
		if diff := math.Abs(float64(o1.F32[ch] - o3.F32[ch])); diff > convDiff {
			convDiff = diff
		}
		if math.Abs(float64(in1.F32[ch*2]-in3.F32[ch*4])) > 1e-9 || math.Abs(float64(in1.F32[ch*2+1]-in3.F32[ch*4+1])) > 1e-9 {
			t.Logf("conv input ch %d differs: %g %g / %g %g", ch, in1.F32[ch*2], in1.F32[ch*2+1], in3.F32[ch*4], in3.F32[ch*4+1])
		}
	}
	t.Logf("conv token0 diff %g", convDiff)
}

func TestHCMixCausality(t *testing.T) {
	m, _ := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	mk := func(T int) *compute.Tensor {
		x := compute.NewF32(cfg.NEmbd, cfg.HC, T)
		for s := 0; s < cfg.HC; s++ {
			for t := 0; t < T; t++ {
				for d := 0; d < cfg.NEmbd; d++ {
					x.F32[d+s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC] = float32(d%5+t) * 0.1
				}
			}
		}
		return x
	}
	x2 := mk(2)
	x3 := mk(3)
	m2, i2, err := m.hcMix(x2, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
	if err != nil {
		t.Fatal(err)
	}
	m3, i3, err := m.hcMix(x3, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
	if err != nil {
		t.Fatal(err)
	}
	var md, id float64
	for d := 0; d < cfg.NEmbd; d++ {
		if diff := math.Abs(float64(m2.F32[cfg.NEmbd+d] - m3.F32[cfg.NEmbd+d])); diff > md {
			md = diff
		}
	}
	for s := 0; s < cfg.HC; s++ {
		if diff := math.Abs(float64(i2.F32[s+cfg.HC] - i3.F32[s+cfg.HC])); diff > id {
			id = diff
		}
	}
	t.Logf("hcMix token1 T2-vs-T3 mixed diff %g inject diff %g", md, id)
}

func TestPLECausality(t *testing.T) {
	m, tokens := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	mk := func(T int) *compute.Tensor {
		emb, err := m.W.TokenEmbd.GetRows(tokens[:T])
		if err != nil {
			t.Fatal(err)
		}
		x := compute.NewF32(cfg.NEmbd, cfg.HC, T)
		for t := 0; t < T; t++ {
			for s := 0; s < cfg.HC; s++ {
				copy(x.F32[s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC:(s+1)*cfg.NEmbd+t*cfg.NEmbd*cfg.HC], emb.F32[t*cfg.NEmbd:(t+1)*cfg.NEmbd])
			}
		}
		return x
	}
	x2 := mk(2)
	x3 := mk(3)
	st2, st3 := NewState(cfg), NewState(cfg)
	if err := m.pleLayer(lw, x2, tokens[:2], st2); err != nil {
		t.Fatal(err)
	}
	if err := m.pleLayer(lw, x3, tokens[:3], st3); err != nil {
		t.Fatal(err)
	}
	n := cfg.NEmbd
	for s := 0; s < cfg.HC; s++ {
		var max float64
		for d := 0; d < n; d++ {
			i2 := d + s*n + n*cfg.HC
			i3 := d + s*n + n*cfg.HC
			if diff := math.Abs(float64(x2.F32[i2] - x3.F32[i3])); diff > max {
				max = diff
			}
		}
		t.Logf("PLE token1 stream %d T2-vs-T3 max diff %g", s, max)
	}
}

func TestPLEStages(t *testing.T) {
	m, tokens := tinyQwen4(t)
	cfg := m.Cfg
	lw := &m.W.Layers[0]
	type stage struct {
		key, value, query, gated, normed, conv, hidden *compute.Tensor
	}
	run := func(T int) stage {
		st := NewState(cfg)
		emb, err := m.W.TokenEmbd.GetRows(tokens[:T])
		if err != nil {
			t.Fatal(err)
		}
		h := compute.NewF32(cfg.NEmbd, cfg.HC, T)
		for t := 0; t < T; t++ {
			for s := 0; s < cfg.HC; s++ {
				copy(h.F32[s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC:(s+1)*cfg.NEmbd+t*cfg.NEmbd*cfg.HC], emb.F32[t*cfg.NEmbd:(t+1)*cfg.NEmbd])
			}
		}
		ids, err := m.pleIndices(tokens[:T], st)
		if err != nil {
			t.Fatal(err)
		}
		pe, err := m.W.PLETableGather(ids)
		if err != nil {
			t.Fatal(err)
		}
		pe = &compute.Tensor{Dims: []int{cfg.NEmbd, T}, F32: pe.F32}
		key, err := m.mm(lw.PLEKey, pe)
		if err != nil {
			t.Fatal(err)
		}
		value, err := m.mm(lw.PLEValue, pe)
		if err != nil {
			t.Fatal(err)
		}
		key = groupNorm(reshapeHC(key, cfg, T), lw.PLENormKey, cfg)
		query := groupNorm(h, lw.PLENormQry, cfg)
		gated := compute.NewF32(cfg.NEmbd, cfg.HC, T)
		for tt := 0; tt < T; tt++ {
			for s := 0; s < cfg.HC; s++ {
				var dot float32
				for d := 0; d < cfg.NEmbd; d++ {
					idx := d + s*cfg.NEmbd + tt*cfg.NEmbd*cfg.HC
					dot += key.F32[idx] * query.F32[idx]
				}
				dot /= float32(math.Sqrt(float64(cfg.NEmbd)))
				mag := float32(math.Sqrt(math.Max(math.Abs(float64(dot)), 1e-6)))
				g := compute.Sigmoid(float32(math.Copysign(float64(mag), float64(dot))))
				for d := 0; d < cfg.NEmbd; d++ {
					idx := d + s*cfg.NEmbd + tt*cfg.NEmbd*cfg.HC
					gated.F32[idx] = value.F32[d+tt*cfg.NEmbd] * g
				}
			}
		}
		normed := groupNorm(gated, lw.PLENormConv, cfg)
		hist := (cfg.PLEConvKernel - 1) * cfg.PLENgram
		hcWidth := cfg.HCWidth()
		padded := compute.NewF32(hist+T, hcWidth)
		for tt := 0; tt < T; tt++ {
			for c := 0; c < hcWidth; c++ {
				padded.F32[(hist+tt)*hcWidth+c] = normed.F32[tt*hcWidth+c]
			}
		}
		conv := compute.NewF32(hcWidth, T)
		for tt := 0; tt < T; tt++ {
			for c := 0; c < hcWidth; c++ {
				var sum float32
				for i := 0; i < cfg.PLEConvKernel; i++ {
					src := hist + tt - (cfg.PLEConvKernel-1-i)*cfg.PLENgram
					if src < 0 {
						continue
					}
					sum += padded.F32[src*hcWidth+c] * lw.PLEConv1d.F32[c*cfg.PLEConvKernel+i]
				}
				conv.F32[c+tt*hcWidth] = sum
			}
		}
		siluInto(conv)
		out := h.Clone()
		for i := range out.F32 {
			out.F32[i] += gated.F32[i] + conv.F32[i]
		}
		return stage{key, value, query, gated, normed, conv, out}
	}
	a := run(2)
	b := run(3)
	idx := cfg.NEmbd + 1*cfg.NEmbd + 1*cfg.NEmbd*cfg.HC // stream1 token1
	// key/value are already grouped; use flat token1 stream1 index
	cmp := func(name string, x, y *compute.Tensor) {
		var max float64
		for i := range x.F32 {
			_ = i
		}
		// compare the whole token1 stream1 block
		base := cfg.NEmbd + 1*cfg.NEmbd*cfg.HC
		if len(x.F32) < base+cfg.NEmbd || len(y.F32) < base+cfg.NEmbd {
			// [NEmbd,T] stages use token1 offset NEmbd
			base = cfg.NEmbd
		}
		for i := 0; i < cfg.NEmbd; i++ {
			if d := math.Abs(float64(x.F32[base+i] - y.F32[base+i])); d > max {
				max = d
			}
		}
		t.Logf("%s token1 max diff %g (base %d)", name, max, base)
	}
	_ = idx
	cmp("key", a.key, b.key)
	cmp("value", a.value, b.value)
	cmp("query", a.query, b.query)
	cmp("gated", a.gated, b.gated)
	cmp("normed", a.normed, b.normed)
	cmp("conv", a.conv, b.conv)
	cmp("hidden", a.hidden, b.hidden)
}

func TestQSACausality(t *testing.T) {
	m, tokens := tinyQwen4(t)
	m.Cfg.IndexerTopK = 2 // one group of budget; forces selection for T > 3
	toks := append(append([]int32{}, tokens...), 4, 5, 6)
	fullState := NewState(m.Cfg)
	full, err := m.Forward(toks, ForwardOptions{State: fullState, LastTokenOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	st := NewState(m.Cfg)
	if _, err := m.Forward(toks[:3], ForwardOptions{State: st, LastTokenOnly: true}); err != nil {
		t.Fatal(err)
	}
	inc, err := m.Forward(toks[3:], ForwardOptions{State: st, LastTokenOnly: true, Positions: []int32{3, 4, 5}})
	if err != nil {
		t.Fatal(err)
	}
	for i := range full.Logits.F32 {
		if d := math.Abs(float64(full.Logits.F32[i] - inc.Logits.F32[i])); d > 1e-4 {
			t.Fatalf("logit %d: full %g incremental %g diff %g", i, full.Logits.F32[i], inc.Logits.F32[i], d)
		}
	}
}

func TestQSAMatchesDenseWhenAllGroupsFit(t *testing.T) {
	m, tokens := tinyQwen4(t)
	toks := append(append([]int32{}, tokens...), 4, 5, 6)
	states := make([]*compute.Tensor, 2)
	for k, topK := range []int{100, 4} {
		m.Cfg.IndexerTopK = topK
		st := NewState(m.Cfg)
		res, err := m.Forward(toks, ForwardOptions{State: st, LastTokenOnly: true})
		if err != nil {
			t.Fatal(err)
		}
		states[k] = res.Logits
	}
	for i := range states[0].F32 {
		if d := math.Abs(float64(states[0].F32[i] - states[1].F32[i])); d > 1e-3 {
			t.Fatalf("logit %d: dense %g qsa %g diff %g", i, states[0].F32[i], states[1].F32[i], d)
		}
	}
}
