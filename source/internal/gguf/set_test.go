package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func shardBytes(t *testing.T, no, count int, names []string, kvs []KV) []byte {
	t.Helper()
	all := append([]KV{
		{Key: "general.architecture", Value: StringValue("qwen4exp")},
		{Key: "general.alignment", Value: Uint32Value(32)},
		{Key: "split.no", Value: Uint32Value(uint32(no))},
		{Key: "split.count", Value: Uint32Value(uint32(count))},
		{Key: "split.tensors.count", Value: Uint32Value(uint32(len(names)))},
	}, kvs...)
	tensors := make([]WriteTensor, len(names))
	for i, name := range names {
		data := make([]byte, 16)
		for j := 0; j < 4; j++ {
			binary.LittleEndian.PutUint32(data[j*4:], math.Float32bits(float32(i*10+j)))
		}
		tensors[i] = WriteTensor{Name: name, Dims: []uint64{4}, Type: quant.TypeF32, Data: data}
	}
	buf, err := Encode(all, tensors)
	if err != nil {
		t.Fatal(err)
	}
	return buf
}

func openShard(t *testing.T, data []byte) *File {
	t.Helper()
	g, err := ReadFrom(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestSetReadAndMerge(t *testing.T) {
	a := openShard(t, shardBytes(t, 0, 2, []string{"a.weight", "b.weight"}, nil))
	b := openShard(t, shardBytes(t, 1, 2, []string{"c.weight"}, nil))
	s, err := NewSet([]*File{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Tensors) != 3 || len(s.Files) != 2 {
		t.Fatalf("set has %d tensors, %d files", len(s.Tensors), len(s.Files))
	}
	ti, ok := s.Tensor("c.weight")
	if !ok {
		t.Fatal("c.weight not found")
	}
	raw, err := s.ReadTensor(ti)
	if err != nil {
		t.Fatal(err)
	}
	f32, err := s.ReadTensorF32(ti)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != 16 || len(f32) != 4 || f32[3] != 3 {
		t.Fatalf("raw=%d f32=%v", len(raw), f32)
	}

	out := filepath.Join(t.TempDir(), "merged.gguf")
	if err := s.MergeToFile(out, nil); err != nil {
		t.Fatal(err)
	}
	g, err := Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if len(g.Tensors) != 3 {
		t.Fatalf("merged tensors = %d, want 3", len(g.Tensors))
	}
	for _, key := range []string{"split.no", "split.count", "split.tensors.count"} {
		if _, ok := g.Get(key); ok {
			t.Errorf("merged file still has %s", key)
		}
	}
	ti, ok = g.Tensor("c.weight")
	if !ok {
		t.Fatal("merged c.weight missing")
	}
	got, err := g.ReadTensorF32(ti)
	if err != nil {
		t.Fatal(err)
	}
	if got[3] != 3 {
		t.Fatalf("merged value = %v", got)
	}
}

func TestOpenSetPathDiscoversShards(t *testing.T) {
	dir := t.TempDir()
	for i := 1; i <= 2; i++ {
		name := filepath.Join(dir, "model-0000"+string(rune('0'+i))+"-of-00002.gguf")
		names := []string{"a.weight"}
		if i == 2 {
			names = []string{"c.weight"}
		}
		if err := os.WriteFile(name, shardBytes(t, i-1, 2, names, nil), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	s, err := OpenSetPath(filepath.Join(dir, "model-00001-of-00002.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if len(s.Tensors) != 2 {
		t.Fatalf("tensors = %d, want 2", len(s.Tensors))
	}
}
