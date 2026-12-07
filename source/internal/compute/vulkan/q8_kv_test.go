package vulkan_test

import (
	"bytes"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/autograd"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func q8TestCache(t *testing.T, b compute.Backend, hd, nKV, tokens int, raw []byte) compute.Buffer {
	t.Helper()
	kv := b.(compute.Qwen4KVBackend)
	cache, err := kv.AllocKV(hd, nKV, tokens, quant.TypeQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { b.Free(cache) })
	if err := kv.WriteKV(cache, 0, raw); err != nil {
		t.Fatal(err)
	}
	return cache
}

// TestVulkanKVAppendQ8 checks that the append shader emits the same Q8_0 bytes
// as the host encoder and leaves the preceding prefix untouched.
func TestVulkanKVAppendQ8(t *testing.T) {
	c, v := newBackends(t)
	const hd, nKV, prefix, chunk = 128, 4, 3, 5
	src := qsaRandV(hd*nKV*chunk, 181)
	per := (hd / 32) * 34
	want := make([]byte, chunk*nKV*per)
	if err := quant.EncodeQ8_0KV(src, want); err != nil {
		t.Fatal(err)
	}
	mk := func(b compute.Backend) compute.Buffer {
		cache, err := b.(compute.Qwen4KVBackend).AllocKV(hd, nKV, prefix+chunk, quant.TypeQ8_0)
		if err != nil {
			t.Fatal(err)
		}
		return cache
	}
	cb, vb := mk(c), mk(v)
	if err := c.(compute.Qwen4KVBackend).KVAppend(cb, up(t, c, []int{hd, nKV, chunk}, src), hd, nKV, prefix, chunk); err != nil {
		t.Fatal(err)
	}
	if err := v.(compute.Qwen4KVBackend).KVAppend(vb, up(t, v, []int{hd, nKV, chunk}, src), hd, nKV, prefix, chunk); err != nil {
		t.Fatal(err)
	}
	off := prefix * nKV * per
	vraw, err := v.(compute.Qwen4KVBackend).ReadKV(vb, off, len(want))
	if err != nil {
		t.Fatal(err)
	}
	craw, err := c.(compute.Qwen4KVBackend).ReadKV(cb, off, len(want))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(vraw, want) {
		for i := range want {
			if vraw[i] != want[i] {
				t.Fatalf("vulkan append bytes differ at %d: got %#x want %#x (word %d)", i, vraw[i], want[i], i/4)
			}
		}
		t.Fatal("vulkan append bytes differ from the host encoder")
	}
	if !bytes.Equal(craw, want) {
		t.Fatal("cpu append bytes differ from the host encoder")
	}
	zero, err := v.(compute.Qwen4KVBackend).ReadKV(vb, 0, off)
	if err != nil {
		t.Fatal(err)
	}
	for i, b := range zero {
		if b != 0 {
			t.Fatalf("prefix byte %d = %#x, want 0", i, b)
		}
	}
}

// TestVulkanChunkAttentionQ8 compares dense chunk forward/backward over a
// token-major Q8_0 cache against the dequantized CPU reference.
func TestVulkanChunkAttentionQ8(t *testing.T) {
	c, v := newBackends(t)
	const hd, nHead, nHeadKV, nQ, nTokens = 128, 4, 4, 3, 8
	scale := float32(1 / float64(hd))
	q := autograd.Random(201, 1.0, hd, nHead, nQ)
	k := autograd.Random(202, 1.0, hd, nHeadKV, nTokens)
	vv := autograd.Random(203, 1.0, hd, nHeadKV, nTokens)
	dOut := autograd.Random(204, 1.0, hd, nHead, nQ)
	rawK := make([]byte, hd*nHeadKV*nTokens/32*34)
	rawV := make([]byte, hd*nHeadKV*nTokens/32*34)
	if err := quant.EncodeQ8_0KV(k.F32, rawK); err != nil {
		t.Fatal(err)
	}
	if err := quant.EncodeQ8_0KV(vv.F32, rawV); err != nil {
		t.Fatal(err)
	}
	type grads struct {
		out, dq, dk, dv []float32
	}
	run := func(b compute.Backend) grads {
		kc := q8TestCache(t, b, hd, nHeadKV, nTokens, rawK)
		vc := q8TestCache(t, b, hd, nHeadKV, nTokens, rawV)
		view := b.(compute.WeightViewBackend)
		kv, err := view.WeightView(kc, 0, []int{hd, nHeadKV, nTokens})
		if err != nil {
			t.Fatal(err)
		}
		vvw, err := view.WeightView(vc, 0, []int{hd, nHeadKV, nTokens})
		if err != nil {
			t.Fatal(err)
		}
		chunk := b.(compute.Qwen4ChunkAttnBackend)
		out, err := chunk.AttentionChunk(up(t, b, q.Dims, q.F32), kv, vvw, nHead, nHeadKV, scale)
		if err != nil {
			t.Fatal(err)
		}
		dQ, dK, dV, err := chunk.AttentionBackwardChunk(up(t, b, q.Dims, q.F32), kv, vvw,
			up(t, b, dOut.Dims, dOut.F32), nHead, nHeadKV, scale)
		if err != nil {
			t.Fatal(err)
		}
		return grads{down(t, b, out), down(t, b, dQ), down(t, b, dK), down(t, b, dV)}
	}
	co, vo := run(c), run(v)
	compare(t, "chunk-q8-out", vo.out, co.out)
	compare(t, "chunk-q8-dq", vo.dq, co.dq)
	compare(t, "chunk-q8-dk", vo.dk, co.dk)
	compare(t, "chunk-q8-dv", vo.dv, co.dv)
}

// TestVulkanQSAIndexedQ8 compares indexed selected attention and backward over
// a Q8_0 cache against the dequantized CPU reference.
func TestVulkanQSAIndexedQ8(t *testing.T) {
	c, v := newBackends(t)
	if !v.Capabilities().Float32Atomics {
		t.Skip("vulkan device lacks float32 atomics")
	}
	const hd, nHead, nKV, seq, kvLen = 128, 4, 4, 3, 8
	q := autograd.Random(211, 1.0, hd, nHead, seq)
	k := autograd.Random(212, 1.0, hd, nKV, kvLen)
	vv := autograd.Random(213, 1.0, hd, nKV, kvLen)
	dOut := autograd.Random(214, 1.0, hd, nHead, seq)
	rawK := make([]byte, hd*nKV*kvLen/32*34)
	rawV := make([]byte, hd*nKV*kvLen/32*34)
	if err := quant.EncodeQ8_0KV(k.F32, rawK); err != nil {
		t.Fatal(err)
	}
	if err := quant.EncodeQ8_0KV(vv.F32, rawV); err != nil {
		t.Fatal(err)
	}
	sel := [][]int32{{0, 1, 4}, {1, 2, 4, 5}, {2, 3, 5, 6}}
	idx := make([]float32, 0)
	off := make([]float32, seq+1)
	for i, list := range sel {
		for _, tok := range list {
			idx = append(idx, float32(tok))
		}
		off[i+1] = float32(len(idx))
	}
	cfg := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: nHead, NHeadKV: nKV, SeqLen: seq, KVCacheLen: kvLen,
		TotalSel: len(idx), MaxSel: 4,
	}
	type grads struct {
		out, dq, dk, dv []float32
	}
	run := func(b compute.Backend) grads {
		kc := q8TestCache(t, b, hd, nKV, kvLen, rawK)
		vc := q8TestCache(t, b, hd, nKV, kvLen, rawV)
		view := b.(compute.WeightViewBackend)
		kvw, err := view.WeightView(kc, 0, []int{hd, nKV, kvLen})
		if err != nil {
			t.Fatal(err)
		}
		vvw, err := view.WeightView(vc, 0, []int{hd, nKV, kvLen})
		if err != nil {
			t.Fatal(err)
		}
		out := up(t, b, []int{hd, nHead, seq}, make([]float32, hd*nHead*seq))
		dq := up(t, b, []int{hd, nHead, seq}, make([]float32, hd*nHead*seq))
		dk := up(t, b, []int{hd, nKV, seq}, make([]float32, hd*nKV*seq))
		dv := up(t, b, []int{hd, nKV, seq}, make([]float32, hd*nKV*seq))
		qsa := b.(compute.Qwen4QSABackend)
		if err := qsa.QSAAttnIndexed(up(t, b, q.Dims, q.F32), kvw, vvw,
			up(t, b, []int{len(idx)}, idx), up(t, b, []int{seq + 1}, off), out, cfg, 0.5); err != nil {
			t.Fatal(err)
		}
		if err := qsa.QSAAttnBackIndexed(up(t, b, q.Dims, q.F32), kvw, vvw,
			up(t, b, []int{len(idx)}, idx), up(t, b, []int{seq + 1}, off),
			up(t, b, dOut.Dims, dOut.F32), dq, dk, dv, cfg, 0.5); err != nil {
			t.Fatal(err)
		}
		return grads{down(t, b, out), down(t, b, dq), down(t, b, dk), down(t, b, dv)}
	}
	co, vo := run(c), run(v)
	compare(t, "idx-q8-out", vo.out, co.out)
	compare(t, "idx-q8-dq", vo.dq, co.dq)
	compare(t, "idx-q8-dk", vo.dk, co.dk)
	compare(t, "idx-q8-dv", vo.dv, co.dv)
}

// TestVulkanQSACompactQ8 compares the compact shared-union attention path
// against the CPU reference.
func TestVulkanQSACompactQ8(t *testing.T) {
	c, v := newBackends(t)
	if !v.Capabilities().Float32Atomics {
		t.Skip("vulkan device lacks float32 atomics")
	}
	const hd, nHead, nKV, seq, union = 128, 4, 4, 3, 5
	q := autograd.Random(221, 1.0, hd, nHead, seq)
	k := autograd.Random(222, 1.0, hd, nKV, union)
	vv := autograd.Random(223, 1.0, hd, nKV, union)
	dOut := autograd.Random(224, 1.0, hd, nHead, seq)
	rawK := make([]byte, hd*nKV*union/32*34)
	rawV := make([]byte, hd*nKV*union/32*34)
	if err := quant.EncodeQ8_0KV(k.F32, rawK); err != nil {
		t.Fatal(err)
	}
	if err := quant.EncodeQ8_0KV(vv.F32, rawV); err != nil {
		t.Fatal(err)
	}
	// All queries share the union; each sees a growing prefix.
	start := []float32{0, 0, 0}
	count := []float32{3, 4, 5}
	absTok := []float32{0, 1, 4, 5, 6}
	cfg := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: nHead, NHeadKV: nKV, SeqLen: seq, TotalSel: union, MaxSel: 5,
	}
	type grads struct {
		out, dq, dk, dv []float32
	}
	run := func(b compute.Backend) grads {
		kc := q8TestCache(t, b, hd, nKV, union, rawK)
		vc := q8TestCache(t, b, hd, nKV, union, rawV)
		view := b.(compute.WeightViewBackend)
		kvw, err := view.WeightView(kc, 0, []int{hd, nKV, union})
		if err != nil {
			t.Fatal(err)
		}
		vvw, err := view.WeightView(vc, 0, []int{hd, nKV, union})
		if err != nil {
			t.Fatal(err)
		}
		out := up(t, b, []int{hd, nHead, seq}, make([]float32, hd*nHead*seq))
		dq := up(t, b, []int{hd, nHead, seq}, make([]float32, hd*nHead*seq))
		dk := up(t, b, []int{hd, nKV, seq}, make([]float32, hd*nKV*seq))
		dv := up(t, b, []int{hd, nKV, seq}, make([]float32, hd*nKV*seq))
		qsa := b.(compute.Qwen4QSABackend)
		sb := up(t, b, []int{seq}, start)
		cb := up(t, b, []int{seq}, count)
		if err := qsa.QSAAttnCompact(up(t, b, q.Dims, q.F32), kvw, vvw, sb, cb, out, cfg, 0.5); err != nil {
			t.Fatal(err)
		}
		if err := qsa.QSAAttnBackCompact(up(t, b, q.Dims, q.F32), kvw, vvw, sb, cb,
			up(t, b, []int{union}, absTok), up(t, b, dOut.Dims, dOut.F32), dq, dk, dv, cfg, union, 0.5); err != nil {
			t.Fatal(err)
		}
		return grads{down(t, b, out), down(t, b, dq), down(t, b, dk), down(t, b, dv)}
	}
	co, vo := run(c), run(v)
	compare(t, "compact-q8-out", vo.out, co.out)
	compare(t, "compact-q8-dq", vo.dq, co.dq)
	compare(t, "compact-q8-dk", vo.dk, co.dk)
	compare(t, "compact-q8-dv", vo.dv, co.dv)
}
