package cpu

import (
	"fmt"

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
