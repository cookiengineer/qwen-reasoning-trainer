package cpu

import (
	"fmt"
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// StreamGamma implements compute.Qwen4HCBackend.
func (b *Backend) StreamGamma(x, gamma compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, err
	}
	tg, err := tensor(gamma)
	if err != nil {
		return nil, err
	}
	if len(tx.F32) != n*hc*T || len(tg.F32) < hc*n {
		return nil, fmt.Errorf("cpu: stream_gamma shape")
	}
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				i := d + s*n + t*n*hc
				out.F32[i] = tx.F32[i] * tg.F32[s*n+d]
			}
		}
	}
	return wrap(out), nil
}

// MeanStreams implements compute.Qwen4HCBackend.
func (b *Backend) MeanStreams(x compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, err
	}
	if len(tx.F32) != n*hc*T {
		return nil, fmt.Errorf("cpu: mean_streams shape")
	}
	out := compute.NewF32(n, T)
	inv := 1 / float32(hc)
	for t := 0; t < T; t++ {
		for d := 0; d < n; d++ {
			var sum float32
			for s := 0; s < hc; s++ {
				sum += tx.F32[d+s*n+t*n*hc]
			}
			out.F32[d+t*n] = sum * inv
		}
	}
	return wrap(out), nil
}

// MeanStreamsBack implements compute.Qwen4HCBackend.
func (b *Backend) MeanStreamsBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*T {
		return nil, fmt.Errorf("cpu: mean_streams_back shape")
	}
	out := compute.NewF32(n, hc, T)
	inv := 1 / float32(hc)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = tg.F32[d+t*n] * inv
			}
		}
	}
	return wrap(out), nil
}

// HCCombine implements compute.Qwen4HCBackend.
func (b *Backend) HCCombine(residual, block, inject compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tr, err := tensor(residual)
	if err != nil {
		return nil, err
	}
	tb, err := tensor(block)
	if err != nil {
		return nil, err
	}
	ti, err := tensor(inject)
	if err != nil {
		return nil, err
	}
	if len(tr.F32) != n*hc*T || len(tb.F32) != n*T || len(ti.F32) != hc*T {
		return nil, fmt.Errorf("cpu: hc_combine shape")
	}
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			w := ti.F32[s+t*hc]
			for d := 0; d < n; d++ {
				i := d + s*n + t*n*hc
				out.F32[i] = tr.F32[i] + tb.F32[d+t*n]*w
			}
		}
	}
	return wrap(out), nil
}

// HCCombineBackBlock implements compute.Qwen4HCBackend.
func (b *Backend) HCCombineBackBlock(g, inject compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	ti, err := tensor(inject)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*hc*T || len(ti.F32) != hc*T {
		return nil, fmt.Errorf("cpu: hc_combine_back_block shape")
	}
	out := compute.NewF32(n, T)
	for t := 0; t < T; t++ {
		for d := 0; d < n; d++ {
			var sum float32
			for s := 0; s < hc; s++ {
				sum += tg.F32[d+s*n+t*n*hc] * ti.F32[s+t*hc]
			}
			out.F32[d+t*n] = sum
		}
	}
	return wrap(out), nil
}

// HCCombineBackInject implements compute.Qwen4HCBackend.
func (b *Backend) HCCombineBackInject(g, block compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	tb, err := tensor(block)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*hc*T || len(tb.F32) != n*T {
		return nil, fmt.Errorf("cpu: hc_combine_back_inject shape")
	}
	out := compute.NewF32(hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			var sum float32
			for d := 0; d < n; d++ {
				sum += tg.F32[d+s*n+t*n*hc] * tb.F32[d+t*n]
			}
			out.F32[s+t*hc] = sum
		}
	}
	return wrap(out), nil
}

// DotStreams implements compute.Qwen4HCBackend.
func (b *Backend) DotStreams(a, bb compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	ta, err := tensor(a)
	if err != nil {
		return nil, err
	}
	tb, err := tensor(bb)
	if err != nil {
		return nil, err
	}
	if len(ta.F32) != n*hc*T || len(tb.F32) != n*hc*T {
		return nil, fmt.Errorf("cpu: dot_streams shape")
	}
	out := compute.NewF32(hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			var sum float32
			for d := 0; d < n; d++ {
				i := d + s*n + t*n*hc
				sum += ta.F32[i] * tb.F32[i]
			}
			out.F32[s+t*hc] = sum
		}
	}
	return wrap(out), nil
}

// DotStreamsBackB implements compute.Qwen4HCBackend.
func (b *Backend) DotStreamsBackB(g, a compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	ta, err := tensor(a)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != hc*T || len(ta.F32) != n*hc*T {
		return nil, fmt.Errorf("cpu: dot_streams_back_b shape")
	}
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			gv := tg.F32[s+t*hc]
			for d := 0; d < n; d++ {
				i := d + s*n + t*n*hc
				out.F32[i] = gv * ta.F32[i]
			}
		}
	}
	return wrap(out), nil
}

// ReplicateFeatures implements compute.Qwen4HCBackend.
func (b *Backend) ReplicateFeatures(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != hc*T {
		return nil, fmt.Errorf("cpu: replicate_features shape")
	}
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			v := tg.F32[s+t*hc]
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = v
			}
		}
	}
	return wrap(out), nil
}

// ReplicateFeaturesBack implements compute.Qwen4HCBackend.
func (b *Backend) ReplicateFeaturesBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*hc*T {
		return nil, fmt.Errorf("cpu: replicate_features_back shape")
	}
	out := compute.NewF32(hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			var sum float32
			for d := 0; d < n; d++ {
				sum += tg.F32[d+s*n+t*n*hc]
			}
			out.F32[s+t*hc] = sum
		}
	}
	return wrap(out), nil
}

// SignedSqrt implements compute.Qwen4HCBackend.
func (b *Backend) SignedSqrt(a compute.Buffer) (compute.Buffer, error) {
	ta, err := tensor(a)
	if err != nil {
		return nil, err
	}
	out := compute.NewF32(ta.Dims...)
	for i, v := range ta.F32 {
		mag := float32(math.Sqrt(math.Max(math.Abs(float64(v)), 1e-6)))
		out.F32[i] = float32(math.Copysign(float64(mag), float64(v)))
	}
	return wrap(out), nil
}

// SignedSqrtBack implements compute.Qwen4HCBackend.
func (b *Backend) SignedSqrtBack(x, dOut compute.Buffer) (compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, err
	}
	td, err := tensor(dOut)
	if err != nil {
		return nil, err
	}
	if len(tx.F32) != len(td.F32) {
		return nil, fmt.Errorf("cpu: signed_sqrt_back shape")
	}
	out := compute.NewF32(tx.Dims...)
	for i, v := range tx.F32 {
		if v == 0 {
			continue
		}
		out.F32[i] = td.F32[i] * float32(0.5/math.Sqrt(math.Max(math.Abs(float64(v)), 1e-6)))
	}
	return wrap(out), nil
}

// DilatedConv implements compute.Qwen4HCBackend.
func (b *Backend) DilatedConv(x, w compute.Buffer, kernel, dilation, channels, T int) (compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, err
	}
	tw, err := tensor(w)
	if err != nil {
		return nil, err
	}
	if len(tx.F32) != channels*T || len(tw.F32) < kernel*channels {
		return nil, fmt.Errorf("cpu: dilated_conv shape")
	}
	out := compute.NewF32(channels, T)
	for t := 0; t < T; t++ {
		for c := 0; c < channels; c++ {
			var sum float32
			for k := 0; k < kernel; k++ {
				src := t - (kernel-1-k)*dilation
				if src < 0 {
					continue
				}
				sum += tx.F32[c+src*channels] * tw.F32[c*kernel+k]
			}
			out.F32[c+t*channels] = sum
		}
	}
	return wrap(out), nil
}

// DilatedConvBack implements compute.Qwen4HCBackend.
func (b *Backend) DilatedConvBack(dOut, w compute.Buffer, kernel, dilation, channels, T int) (compute.Buffer, error) {
	tg, err := tensor(dOut)
	if err != nil {
		return nil, err
	}
	tw, err := tensor(w)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != channels*T || len(tw.F32) < kernel*channels {
		return nil, fmt.Errorf("cpu: dilated_conv_back shape")
	}
	out := compute.NewF32(channels, T)
	for t := 0; t < T; t++ {
		for c := 0; c < channels; c++ {
			var sum float32
			for k := 0; k < kernel; k++ {
				to := t + (kernel-1-k)*dilation
				if to >= T {
					continue
				}
				sum += tg.F32[c+to*channels] * tw.F32[c*kernel+k]
			}
			out.F32[c+t*channels] = sum
		}
	}
	return wrap(out), nil
}

// ExpandStreams implements compute.Qwen4HCBackend.
func (b *Backend) ExpandStreams(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*T {
		return nil, fmt.Errorf("cpu: expand_streams shape")
	}
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = tg.F32[d+t*n]
			}
		}
	}
	return wrap(out), nil
}

// ExpandStreamsBack implements compute.Qwen4HCBackend.
func (b *Backend) ExpandStreamsBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*hc*T {
		return nil, fmt.Errorf("cpu: expand_streams_back shape")
	}
	out := compute.NewF32(n, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < n; d++ {
				out.F32[d+t*n] += tg.F32[d+s*n+t*n*hc]
			}
		}
	}
	return wrap(out), nil
}

// ScaleCols implements compute.Qwen4MoEBackend.
func (b *Backend) ScaleCols(x, weights compute.Buffer, n, count int) (compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, err
	}
	tw, err := tensor(weights)
	if err != nil {
		return nil, err
	}
	if len(tx.F32) != n*count || len(tw.F32) < count {
		return nil, fmt.Errorf("cpu: scale_cols shape")
	}
	out := compute.NewF32(n, count)
	for j := 0; j < count; j++ {
		w := tw.F32[j]
		for d := 0; d < n; d++ {
			out.F32[d+j*n] = tx.F32[d+j*n] * w
		}
	}
	return wrap(out), nil
}

// ScatterAddCols implements compute.Qwen4MoEBackend.
func (b *Backend) ScatterAddCols(dst, src, weights, indices compute.Buffer, n, count, T int) error {
	td, err := tensor(dst)
	if err != nil {
		return err
	}
	ts, err := tensor(src)
	if err != nil {
		return err
	}
	tw, err := tensor(weights)
	if err != nil {
		return err
	}
	ti, err := tensor(indices)
	if err != nil {
		return err
	}
	if len(td.F32) != n*T || len(ts.F32) != n*count || len(tw.F32) < count || len(ti.F32) < count {
		return fmt.Errorf("cpu: scatter_add_cols shape")
	}
	for j := 0; j < count; j++ {
		tok := int(ti.F32[j])
		if tok < 0 || tok >= T {
			continue
		}
		w := tw.F32[j]
		for d := 0; d < n; d++ {
			td.F32[d+tok*n] += ts.F32[d+j*n] * w
		}
	}
	return nil
}

// BroadcastRow1 implements compute.Qwen4MoEBackend.
func (b *Backend) BroadcastRow1(g compute.Buffer, n, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != T {
		return nil, fmt.Errorf("cpu: broadcast_row1 shape")
	}
	out := compute.NewF32(n, T)
	for t := 0; t < T; t++ {
		for d := 0; d < n; d++ {
			out.F32[d+t*n] = tg.F32[t]
		}
	}
	return wrap(out), nil
}

// BroadcastRow1Back implements compute.Qwen4MoEBackend.
func (b *Backend) BroadcastRow1Back(g compute.Buffer, n, T int) (compute.Buffer, error) {
	tg, err := tensor(g)
	if err != nil {
		return nil, err
	}
	if len(tg.F32) != n*T {
		return nil, fmt.Errorf("cpu: broadcast_row1_back shape")
	}
	out := compute.NewF32(T)
	for t := 0; t < T; t++ {
		for d := 0; d < n; d++ {
			out.F32[t] += tg.F32[d+t*n]
		}
	}
	return wrap(out), nil
}

// SplitMergedRows implements compute.Qwen4SplitBackend.
func (b *Backend) SplitMergedRows(x compute.Buffer, first, second, T int) (compute.Buffer, compute.Buffer, error) {
	tx, err := tensor(x)
	if err != nil {
		return nil, nil, err
	}
	stride := first + second
	if len(tx.F32) != stride*T {
		return nil, nil, fmt.Errorf("cpu: split_merged_rows shape")
	}
	a := compute.NewF32(first, T)
	bv := compute.NewF32(second, T)
	for t := 0; t < T; t++ {
		copy(a.F32[t*first:(t+1)*first], tx.F32[t*stride:t*stride+first])
		copy(bv.F32[t*second:(t+1)*second], tx.F32[t*stride+first:t*stride+stride])
	}
	return wrap(a), wrap(bv), nil
}

// SplitMergedRowsBack implements compute.Qwen4SplitBackend.
func (b *Backend) SplitMergedRowsBack(da, db compute.Buffer, first, second, T int) (compute.Buffer, error) {
	ta, err := tensor(da)
	if err != nil {
		return nil, err
	}
	tb, err := tensor(db)
	if err != nil {
		return nil, err
	}
	stride := first + second
	if len(ta.F32) != first*T || len(tb.F32) != second*T {
		return nil, fmt.Errorf("cpu: split_merged_rows_back shape")
	}
	out := compute.NewF32(stride, T)
	for t := 0; t < T; t++ {
		copy(out.F32[t*stride:t*stride+first], ta.F32[t*first:(t+1)*first])
		copy(out.F32[t*stride+first:t*stride+stride], tb.F32[t*second:(t+1)*second])
	}
	return wrap(out), nil
}
