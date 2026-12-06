package autograd

import (
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// VGroupNorm is the Qwen4 folded RMSNorm with one gamma per hyper-connection
// stream. x is [n,hc,T]; weight is [hc*n] in stream-major order. The weights are
// frozen in the QLoRA setup.
func VGroupNorm(x *Value, weight []float32, hc int, eps float32) *Value {
	n := x.Data.Ne(0)
	T := x.Data.Ne(2)
	norm := compute.RMSNorm(x.Data, nil, eps)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				idx := d + s*n + t*n*hc
				out.F32[idx] = norm.F32[idx] * weight[s*n+d]
			}
		}
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		scaled := compute.NewF32(g.Dims...)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				for d := 0; d < n; d++ {
					idx := d + s*n + t*n*hc
					scaled.F32[idx] = g.F32[idx] * weight[s*n+d]
				}
			}
		}
		dx, _ := RMSNormBackward(x.Data, scaled, nil, eps)
		x.AddToGrad(dx)
	})
}

// VMeanStreams collapses the hc residual streams by their mean.
func VMeanStreams(x *Value, hc int) *Value {
	n := x.Data.Ne(0)
	T := x.Data.Ne(2)
	out := compute.NewF32(n, T)
	inv := 1 / float32(hc)
	for t := 0; t < T; t++ {
		for d := 0; d < n; d++ {
			var sum float32
			for s := 0; s < hc; s++ {
				sum += x.Data.F32[d+s*n+t*n*hc]
			}
			out.F32[d+t*n] = sum * inv
		}
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				v := g.F32[d+t*n] * inv
				for s := 0; s < hc; s++ {
					dx.F32[d+s*n+t*n*hc] = v
				}
			}
		}
		x.AddToGrad(dx)
	})
}

// VExpandStreams replicates a [n,T] tensor into hc residual streams.
func VExpandStreams(x *Value, hc int) *Value {
	n := x.Data.Ne(0)
	T := x.Data.Ne(1)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = x.Data.F32[d+t*n]
			}
		}
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				for d := 0; d < n; d++ {
					dx.F32[d+t*n] += g.F32[d+s*n+t*n*hc]
				}
			}
		}
		x.AddToGrad(dx)
	})
}

// VHCCombine adds a block output to every residual stream, scaled by the
// per-stream injection weights.
func VHCCombine(residual, block, inject *Value, hc int) *Value {
	n := residual.Data.Ne(0)
	T := residual.Data.Ne(2)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			w := inject.Data.F32[s+t*hc]
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = residual.Data.F32[d+s*n+t*n*hc] + block.Data.F32[d+t*n]*w
			}
		}
	}
	return newVal(out, []*Value{residual, block, inject}, func(g *compute.Tensor) {
		dRes := compute.NewF32(residual.Data.Dims...)
		dBlock := compute.NewF32(block.Data.Dims...)
		dInj := compute.NewF32(inject.Data.Dims...)
		copy(dRes.F32, g.F32)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				w := inject.Data.F32[s+t*hc]
				for d := 0; d < n; d++ {
					gv := g.F32[d+s*n+t*n*hc]
					dBlock.F32[d+t*n] += gv * w
					dInj.F32[s+t*hc] += gv * block.Data.F32[d+t*n]
				}
			}
		}
		residual.AddToGrad(dRes)
		block.AddToGrad(dBlock)
		inject.AddToGrad(dInj)
	})
}

// VDotStreams computes the per-stream dot product over the feature dimension.
// a and b are [n,hc,T]; the result is [hc,T].
func VDotStreams(a, b *Value, hc int) *Value {
	n := a.Data.Ne(0)
	T := a.Data.Ne(2)
	out := compute.NewF32(hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			var sum float32
			for d := 0; d < n; d++ {
				idx := d + s*n + t*n*hc
				sum += a.Data.F32[idx] * b.Data.F32[idx]
			}
			out.F32[s+t*hc] = sum
		}
	}
	return newVal(out, []*Value{a, b}, func(g *compute.Tensor) {
		da := compute.NewF32(a.Data.Dims...)
		db := compute.NewF32(b.Data.Dims...)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				gv := g.F32[s+t*hc]
				for d := 0; d < n; d++ {
					idx := d + s*n + t*n*hc
					da.F32[idx] = gv * b.Data.F32[idx]
					db.F32[idx] = gv * a.Data.F32[idx]
				}
			}
		}
		a.AddToGrad(da)
		b.AddToGrad(db)
	})
}

// VSignedSqrt computes sign(x)*sqrt(max(|x|,1e-6)), as used by the PLE gate.
func VSignedSqrt(x *Value) *Value {
	out := compute.NewF32(x.Data.Dims...)
	for i, v := range x.Data.F32 {
		mag := math.Sqrt(math.Max(math.Abs(float64(v)), 1e-6))
		out.F32[i] = float32(math.Copysign(mag, float64(v)))
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for i, v := range x.Data.F32 {
			if v == 0 {
				continue
			}
			deriv := 0.5 / math.Sqrt(math.Max(math.Abs(float64(v)), 1e-6))
			dx.F32[i] = g.F32[i] * float32(deriv)
		}
		x.AddToGrad(dx)
	})
}

// VConvInputDilated builds the causal input for a depthwise conv with
// dilation. x is [channels,T]; the result is [hist+T,channels,1], where
// hist=(kernel-1)*dilation. It feeds VSSMConv with a frozen conv weight.
func VConvInputDilated(x *Value, kernel, dilation, channels, T int) *Value {
	hist := (kernel - 1) * dilation
	ncs := hist + T
	out := compute.NewF32(ncs, channels, 1)
	for t := 0; t < T; t++ {
		for ch := 0; ch < channels; ch++ {
			out.F32[(hist+t)+ch*ncs] = x.Data.F32[ch+t*channels]
		}
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for t := 0; t < T; t++ {
			for ch := 0; ch < channels; ch++ {
				dx.F32[ch+t*channels] += g.F32[(hist+t)+ch*ncs]
			}
		}
		x.AddToGrad(dx)
	})
}

// VSplitMergedRows splits [first|second] per token, as in Qwen4's merged
// attn_qkv_gate and ssm_beta_alpha projections.
func VSplitMergedRows(x *Value, first, second, T int) (*Value, *Value) {
	a := compute.NewF32(first, T)
	b := compute.NewF32(second, T)
	stride := first + second
	for t := 0; t < T; t++ {
		copy(a.F32[t*first:(t+1)*first], x.Data.F32[t*stride:t*stride+first])
		copy(b.F32[t*second:(t+1)*second], x.Data.F32[t*stride+first:t*stride+stride])
	}
	av := newVal(a, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for t := 0; t < T; t++ {
			copy(dx.F32[t*stride:t*stride+first], g.F32[t*first:(t+1)*first])
		}
		x.AddToGrad(dx)
	})
	bv := newVal(b, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for t := 0; t < T; t++ {
			copy(dx.F32[t*stride+first:t*stride+stride], g.F32[t*second:(t+1)*second])
		}
		x.AddToGrad(dx)
	})
	return av, bv
}

// VColumn returns a single token column [n,1].
func VColumn(x *Value, t, n int) *Value {
	out := compute.NewF32(n, 1)
	copy(out.F32, x.Data.F32[t*n:(t+1)*n])
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		copy(dx.F32[t*n:(t+1)*n], g.F32)
		x.AddToGrad(dx)
	})
}

// VStackColumns assembles [n,1] columns into [n,T].
func VStackColumns(cols []*Value, n, T int) *Value {
	out := compute.NewF32(n, T)
	for t, c := range cols {
		for d := 0; d < n; d++ {
			out.F32[d+t*n] = c.Data.F32[d]
		}
	}
	prev := append([]*Value(nil), cols...)
	return newVal(out, prev, func(g *compute.Tensor) {
		for t, c := range cols {
			dc := compute.NewF32(n, 1)
			for d := 0; d < n; d++ {
				dc.F32[d] = g.F32[d+t*n]
			}
			c.AddToGrad(dc)
		}
	})
}

// VConcatEH builds the MTP fusion input: per hyper-connection stream, the
// normalized token embedding followed by that stream's normalized hidden.
// eNorm is [n,T], hNorm is [n,hc,T], and the result is [2n,hc,T].
func VConcatEH(eNorm, hNorm *Value, n, hc int) *Value {
	T := eNorm.Data.Ne(1)
	width := 2 * n
	out := compute.NewF32(width, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			base := s*width + t*width*hc
			copy(out.F32[base:base+n], eNorm.Data.F32[t*n:(t+1)*n])
			hb := s * n
			copy(out.F32[base+n:base+width], hNorm.Data.F32[hb+t*n*hc:hb+t*n*hc+n])
		}
	}
	return newVal(out, []*Value{eNorm, hNorm}, func(g *compute.Tensor) {
		de := compute.NewF32(eNorm.Data.Dims...)
		dh := compute.NewF32(hNorm.Data.Dims...)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				base := s*width + t*width*hc
				for d := 0; d < n; d++ {
					de.F32[d+t*n] += g.F32[base+d]
					dh.F32[d+s*n+t*n*hc] = g.F32[base+n+d]
				}
			}
		}
		eNorm.AddToGrad(de)
		hNorm.AddToGrad(dh)
	})
}

// VStreamShift shifts the hyper-connection residual by one token. The first
// output column is `first` ([n,hc,1]); column t>0 is x[:,:,t-1]. It builds the
// MTP previous-hidden input without changing the trunk graph layout.
func VStreamShift(x, first *Value, n, hc int) *Value {
	T := x.Data.Ne(2)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		copy(out.F32[s*n:s*n+n], first.Data.F32[s*n:s*n+n])
		for t := 1; t < T; t++ {
			dst := s*n + t*n*hc
			src := s*n + (t-1)*n*hc
			copy(out.F32[dst:dst+n], x.Data.F32[src:src+n])
		}
	}
	return newVal(out, []*Value{x, first}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		df := compute.NewF32(first.Data.Dims...)
		for s := 0; s < hc; s++ {
			copy(df.F32[s*n:s*n+n], g.F32[s*n:s*n+n])
			for t := 1; t < T; t++ {
				dst := s*n + (t-1)*n*hc
				src := s*n + t*n*hc
				copy(dx.F32[dst:dst+n], g.F32[src:src+n])
			}
		}
		x.AddToGrad(dx)
		first.AddToGrad(df)
	})
}

// VConstant returns a frozen Value for a small constant tensor.
func VConstant(t *compute.Tensor) *Value { return Const(t) }

// VBroadcastRows1 repeats a single-row [1,T] tensor to [n,T]. It is used for
// scalar (per-token) gates such as the shared-expert gate.
func VBroadcastRows1(g *Value, n int) *Value {
	T := g.Data.Ne(1)
	out := compute.NewF32(n, T)
	for t := 0; t < T; t++ {
		v := g.Data.F32[t]
		for d := 0; d < n; d++ {
			out.F32[d+t*n] = v
		}
	}
	return newVal(out, []*Value{g}, func(dOut *compute.Tensor) {
		dg := compute.NewF32(g.Data.Dims...)
		for t := 0; t < T; t++ {
			var sum float32
			for d := 0; d < n; d++ {
				sum += dOut.F32[d+t*n]
			}
			dg.F32[t] = sum
		}
		g.AddToGrad(dg)
	})
}

// VReplicateFeatures repeats a per-stream [hc,T] gate across the feature
// dimension, producing [n,hc,T]. It is used by the PLE value gate.
func VReplicateFeatures(g *Value, hc, n int) *Value {
	T := g.Data.Ne(1)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			v := g.Data.F32[s+t*hc]
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = v
			}
		}
	}
	return newVal(out, []*Value{g}, func(dOut *compute.Tensor) {
		dg := compute.NewF32(g.Data.Dims...)
		for s := 0; s < hc; s++ {
			for t := 0; t < T; t++ {
				var sum float32
				for d := 0; d < n; d++ {
					sum += dOut.F32[d+s*n+t*n*hc]
				}
				dg.F32[s+t*hc] = sum
			}
		}
		g.AddToGrad(dg)
	})
}

// VDilatedConv is a causal depthwise conv with dilation and a frozen weight.
// x is [channels,T] and weight is [kernel,channels] (kernel contiguous), as
// stored by Qwen4's ple_conv1d. Only the input gradient is needed.
func VDilatedConv(x *Value, weight []float32, kernel, dilation, channels, T int) *Value {
	out := compute.NewF32(channels, T)
	for t := 0; t < T; t++ {
		for c := 0; c < channels; c++ {
			var sum float32
			for i := 0; i < kernel; i++ {
				src := t - (kernel-1-i)*dilation
				if src < 0 {
					continue
				}
				sum += x.Data.F32[c+src*channels] * weight[c*kernel+i]
			}
			out.F32[c+t*channels] = sum
		}
	}
	return newVal(out, []*Value{x}, func(g *compute.Tensor) {
		dx := compute.NewF32(x.Data.Dims...)
		for t := 0; t < T; t++ {
			for c := 0; c < channels; c++ {
				gv := g.F32[c+t*channels]
				for i := 0; i < kernel; i++ {
					src := t - (kernel-1-i)*dilation
					if src < 0 {
						continue
					}
					dx.F32[c+src*channels] += gv * weight[c*kernel+i]
				}
			}
		}
		x.AddToGrad(dx)
	})
}
