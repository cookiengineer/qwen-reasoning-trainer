package cpu

import (
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

var _ compute.Qwen4KVBackend = (*Backend)(nil)

func kvTestRand(n int, seed uint32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*1664525 + 1013904223
		out[i] = float32(seed>>9)/float32(1<<23) - 0.5
	}
	return out
}

func kvUpload(t *testing.T, b compute.Backend, dims []int, vals []float32) compute.Buffer {
	t.Helper()
	buf, err := b.Upload(&compute.Tensor{Dims: dims, F32: vals})
	if err != nil {
		t.Fatal(err)
	}
	return buf
}

// TestCPUQ8KVAppend checks that appending into a Q8_0 cache produces the same
// bytes as a whole-buffer encode and that the logical values are dequantized.
func TestCPUQ8KVAppend(t *testing.T) {
	b := New()
	kv := compute.Qwen4KVBackend(b)
	const hd, nKV, cap, first, second = 128, 4, 8, 3, 2
	row := hd * nKV
	all := kvTestRand(row*(first+second), 11)
	k, err := kv.AllocKV(hd, nKV, cap, quant.TypeQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	v, err := kv.AllocKV(hd, nKV, cap, quant.TypeQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	// Append in two chunks so the byte offset and prefix path are covered.
	b1 := kvUpload(t, b, []int{hd, nKV, first}, all[:row*first])
	b2 := kvUpload(t, b, []int{hd, nKV, second}, all[row*first:row*(first+second)])
	if err := kv.KVAppend(k, b1, hd, nKV, 0, first); err != nil {
		t.Fatal(err)
	}
	if err := kv.KVAppend(k, b2, hd, nKV, first, second); err != nil {
		t.Fatal(err)
	}
	if err := kv.KVAppend(v, b2, hd, nKV, 0, second); err != nil {
		t.Fatal(err)
	}

	per := (hd * nKV / 32) * 34
	want := make([]byte, (first+second)*per)
	if err := quant.EncodeQ8_0KV(all, want); err != nil {
		t.Fatal(err)
	}
	got, err := kv.ReadKV(k, 0, len(want))
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("byte %d: got %#x want %#x", i, got[i], want[i])
		}
	}

	tensor, err := b.Download(k)
	if err != nil {
		t.Fatal(err)
	}
	deq := make([]float32, row*(first+second))
	if err := quant.DecodeQ8_0KV(want, deq); err != nil {
		t.Fatal(err)
	}
	for i := range deq {
		if tensor.F32[i] != deq[i] {
			t.Fatalf("logical %d: got %g want %g", i, tensor.F32[i], deq[i])
		}
	}
}

// TestCPUQ8KVWrite checks the raw staging path used by host uploads.
func TestCPUQ8KVWrite(t *testing.T) {
	b := New()
	kv := compute.Qwen4KVBackend(b)
	const hd, nKV, cap = 64, 2, 3
	row := hd * nKV
	src := kvTestRand(row*cap, 13)
	want := make([]byte, 0)
	for tok := 0; tok < cap; tok++ {
		raw := make([]byte, (hd*nKV/32)*34)
		if err := quant.EncodeQ8_0KV(src[tok*row:(tok+1)*row], raw); err != nil {
			t.Fatal(err)
		}
		want = append(want, raw...)
	}
	k, err := kv.AllocKV(hd, nKV, cap, quant.TypeQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	if err := kv.WriteKV(k, 0, want); err != nil {
		t.Fatal(err)
	}
	got, err := kv.ReadKV(k, 0, len(want))
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("byte %d: got %#x want %#x", i, got[i], want[i])
		}
	}
	tensor, err := b.Download(k)
	if err != nil {
		t.Fatal(err)
	}
	deq := make([]float32, row*cap)
	if err := quant.DecodeQ8_0KV(want, deq); err != nil {
		t.Fatal(err)
	}
	for i := range deq {
		if tensor.F32[i] != deq[i] {
			t.Fatalf("logical %d: got %g want %g", i, tensor.F32[i], deq[i])
		}
	}
}
