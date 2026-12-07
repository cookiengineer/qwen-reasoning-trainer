package quant

import (
	"math"
	"testing"
)

func kvTestRand(n int, seed uint32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*1664525 + 1013904223
		out[i] = float32(seed>>9)/float32(1<<23) - 0.5
	}
	return out
}

// TestEncodeQ8_0KVMatchesDequant checks that the cache encoder and decoder are
// inverses at the dequantized level and use the shader's rounding.
func TestEncodeQ8_0KVMatchesDequant(t *testing.T) {
	const n = 32 * 5
	src := kvTestRand(n, 7)
	raw := make([]byte, n/32*34)
	if err := EncodeQ8_0KV(src, raw); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, n)
	if err := DecodeQ8_0KV(raw, got); err != nil {
		t.Fatal(err)
	}
	want, err := Dequant(TypeQ8_0, raw, n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("element %d: decode %g, Dequant %g", i, got[i], want[i])
		}
	}
	if err := EncodeQ8_0KV(src, raw[:len(raw)-1]); err == nil {
		t.Fatal("short destination accepted")
	}
	if err := EncodeQ8_0KV(src[:n-1], raw); err == nil {
		t.Fatal("non-block-aligned source accepted")
	}
}

// TestEncodeQ8_0KVRoundHalfUp pins the shader's floor(x+0.5) rounding.
func TestEncodeQ8_0KVRoundHalfUp(t *testing.T) {
	src := make([]float32, 32)
	src[0] = 127
	src[1] = 0.5
	src[2] = -0.5
	src[3] = 1.5
	raw := make([]byte, 34)
	if err := EncodeQ8_0KV(src, raw); err != nil {
		t.Fatal(err)
	}
	// d = 1, so the int8 payload is the rounded value.
	var dec [32]float32
	if err := DecodeQ8_0KV(raw, dec[:]); err != nil {
		t.Fatal(err)
	}
	if dec[0] != 127 || dec[1] != 1 || dec[2] != 0 || dec[3] != 2 {
		t.Fatalf("rounding: got %v", dec[:4])
	}
}

func TestEncodeQ8_0KVZeroBlock(t *testing.T) {
	src := make([]float32, 32)
	raw := make([]byte, 34)
	if err := EncodeQ8_0KV(src, raw); err != nil {
		t.Fatal(err)
	}
	for _, b := range raw[2:] {
		if b != 0 {
			t.Fatalf("zero block payload = %v", raw[2:])
		}
	}
	var dec [32]float32
	if err := DecodeQ8_0KV(raw, dec[:]); err != nil {
		t.Fatal(err)
	}
	for i, v := range dec {
		if v != 0 || math.IsNaN(float64(v)) {
			t.Fatalf("zero block element %d = %g", i, v)
		}
	}
}
