package vulkan

import (
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// StreamGamma implements compute.Qwen4HCBackend.
func (b *Backend) StreamGamma(x, gamma compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	gb, err := asBuffer(gamma)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("stream_gamma", []*buffer{xb, gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MeanStreams implements compute.Qwen4HCBackend.
func (b *Backend) MeanStreams(x compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * T)
	if err := b.dispatch1D("mean_streams", []*buffer{xb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MeanStreamsBack implements compute.Qwen4HCBackend.
func (b *Backend) MeanStreamsBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("mean_streams_back", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// HCCombine implements compute.Qwen4HCBackend.
func (b *Backend) HCCombine(residual, block, inject compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	rb, err := asBuffer(residual)
	if err != nil {
		return nil, err
	}
	bb, err := asBuffer(block)
	if err != nil {
		return nil, err
	}
	ib, err := asBuffer(inject)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("hc_combine", []*buffer{rb, bb, ib, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// HCCombineBackBlock implements compute.Qwen4HCBackend.
func (b *Backend) HCCombineBackBlock(g, inject compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	ib, err := asBuffer(inject)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * T)
	if err := b.dispatch1D("hc_combine_back_block", []*buffer{gb, ib, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// HCCombineBackInject implements compute.Qwen4HCBackend.
func (b *Backend) HCCombineBackInject(g, block compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	bb, err := asBuffer(block)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(hc * T)
	if err := b.dispatch1D("hc_combine_back_inject", []*buffer{gb, bb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}
