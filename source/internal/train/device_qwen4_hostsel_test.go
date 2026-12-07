package train

import (
	"reflect"
	"testing"
)

func TestQSAHostUnionShared(t *testing.T) {
	sel := [][]int32{
		{0, 1},
		{0, 1, 2},
		{0, 1, 2, 3},
		{0, 1, 2, 3, 4},
	}
	start, count, abs, maxCount, err := qsaHostUnion(sel, 2)
	if err != nil {
		t.Fatal(err)
	}
	if maxCount != 5 {
		t.Fatalf("maxCount %d, want 5", maxCount)
	}
	if !reflect.DeepEqual(abs, []int32{0, 1, 2, 0, 1, 2, 3, 4}) {
		t.Fatalf("abs = %v", abs)
	}
	wantStart := []float32{0, 0, 3, 3}
	wantCount := []float32{2, 3, 4, 5}
	if !reflect.DeepEqual(start, wantStart) || !reflect.DeepEqual(count, wantCount) {
		t.Fatalf("start/count = %v/%v, want %v/%v", start, count, wantStart, wantCount)
	}
}

func TestQSAHostUnionFallback(t *testing.T) {
	// The second query is not a prefix of the first, so the block falls back
	// to contiguous per-query copies.
	sel := [][]int32{{5, 6}, {0, 1}, {2}}
	start, count, abs, _, err := qsaHostUnion(sel, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(abs, []int32{5, 6, 0, 1, 2}) {
		t.Fatalf("abs = %v", abs)
	}
	wantStart := []float32{0, 2, 4}
	wantCount := []float32{2, 2, 1}
	if !reflect.DeepEqual(start, wantStart) || !reflect.DeepEqual(count, wantCount) {
		t.Fatalf("start/count = %v/%v, want %v/%v", start, count, wantStart, wantCount)
	}
}
