package autograd

import (
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

func checkOp(t *testing.T, inputs []*compute.Tensor, build func([]*Value) *Value) {
	t.Helper()
	vals := make([]*Value, len(inputs))
	for i, in := range inputs {
		vals[i] = Param(in)
	}
	out := build(vals)
	loss := VSum(out)
	loss.Backward()
	analytic := make([]*compute.Tensor, len(inputs))
	for i, v := range vals {
		analytic[i] = v.Grad
		if analytic[i] == nil {
			analytic[i] = compute.NewF32(inputs[i].Dims...)
		}
	}
	obj := func(xs []*compute.Tensor) float64 {
		vs := make([]*Value, len(xs))
		for i, x := range xs {
			vs[i] = Const(x)
		}
		o := build(vs)
		var sum float64
		for _, f := range o.Data.F32 {
			sum += float64(f)
		}
		return sum
	}
	if err := GradCheckTol(inputs, analytic, obj, 1e-3, 2e-2); err != nil {
		t.Fatal(err)
	}
}

func TestGroupNormGrad(t *testing.T) {
	x := Random(1, 1, 3, 2, 2)
	w := []float32{0.5, 1.1, 0.9, 1.3, 0.7, 1.2}
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		return VGroupNorm(v[0], w, 2, 1e-6)
	})
}

func TestHCGrads(t *testing.T) {
	x := Random(2, 1, 4, 2, 2)
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		return VMeanStreams(v[0], 2)
	})
	y := Random(3, 1, 4, 2)
	checkOp(t, []*compute.Tensor{y}, func(v []*Value) *Value {
		return VExpandStreams(v[0], 2)
	})
	res := Random(4, 1, 4, 2, 2)
	block := Random(5, 1, 4, 2)
	inject := Random(6, 1, 2, 2)
	checkOp(t, []*compute.Tensor{res, block, inject}, func(v []*Value) *Value {
		return VHCCombine(v[0], v[1], v[2], 2)
	})
	a := Random(7, 1, 4, 2, 2)
	b := Random(8, 1, 4, 2, 2)
	checkOp(t, []*compute.Tensor{a, b}, func(v []*Value) *Value {
		return VDotStreams(v[0], v[1], 2)
	})
}

func TestSignedSqrtGrad(t *testing.T) {
	x := Random(9, 0.5, 3, 2)
	for i := range x.F32 {
		if x.F32[i] >= -0.05 && x.F32[i] <= 0.05 {
			x.F32[i] += 0.2
		}
	}
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		return VSignedSqrt(v[0])
	})
}

func TestConvInputDilatedGrad(t *testing.T) {
	x := Random(10, 1, 3, 4)
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		return VConvInputDilated(v[0], 2, 2, 3, 4)
	})
}

func TestSplitAndColumnsGrad(t *testing.T) {
	x := Random(11, 1, 5, 3)
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		a, b := VSplitMergedRows(v[0], 2, 3, 3)
		return VAdd(VSum(a), VSum(b))
	})
	y := Random(12, 1, 4, 3)
	checkOp(t, []*compute.Tensor{y}, func(v []*Value) *Value {
		c0 := VColumn(v[0], 0, 4)
		c1 := VColumn(v[0], 1, 4)
		c2 := VColumn(v[0], 2, 4)
		return VStackColumns([]*Value{c0, c1, c2}, 4, 3)
	})
}

func TestBroadcastGrads(t *testing.T) {
	g := Random(13, 1, 1, 3)
	checkOp(t, []*compute.Tensor{g}, func(v []*Value) *Value {
		return VBroadcastRows1(v[0], 4)
	})
	h := Random(14, 1, 2, 3)
	checkOp(t, []*compute.Tensor{h}, func(v []*Value) *Value {
		return VReplicateFeatures(v[0], 2, 4)
	})
}

func TestDilatedConvGrad(t *testing.T) {
	x := Random(15, 1, 3, 5)
	w := make([]float32, 2*3)
	for i := range w {
		w[i] = float32(i%5) * 0.1
	}
	checkOp(t, []*compute.Tensor{x}, func(v []*Value) *Value {
		return VDilatedConv(v[0], w, 2, 2, 3, 5)
	})
}
