package vulkan

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// moeQuantWShaders maps a parent type to its grouped expert GEMM (forward).
var moeQuantWShaders = map[quant.Type]string{
	quant.TypeF16:    "moe_mm_f16",
	quant.TypeQ8_0:   "moe_mm_q8_0",
	quant.TypeQ4_K:   "moe_mm_q4_k",
	quant.TypeQ5_K:   "moe_mm_q5_k",
	quant.TypeQ6_K:   "moe_mm_q6_k",
	quant.TypeQ3_K:   "moe_mm_q3_k",
	quant.TypeIQ4_NL: "moe_mm_iq4_nl",
	quant.TypeIQ4_XS: "moe_mm_iq4_xs",
	quant.TypeIQ3_S:  "moe_mm_iq3_s",
}

// moeQuantTWShaders maps a parent type to its grouped expert transposed GEMM.
var moeQuantTWShaders = map[quant.Type]string{
	quant.TypeF16:    "moe_mm_t_f16",
	quant.TypeQ8_0:   "moe_mm_t_q8_0",
	quant.TypeQ4_K:   "moe_mm_t_q4_k",
	quant.TypeQ5_K:   "moe_mm_t_q5_k",
	quant.TypeQ6_K:   "moe_mm_t_q6_k",
	quant.TypeQ3_K:   "moe_mm_t_q3_k",
	quant.TypeIQ4_NL: "moe_mm_t_iq4_nl",
	quant.TypeIQ4_XS: "moe_mm_t_iq4_xs",
	quant.TypeIQ3_S:  "moe_mm_t_iq3_s",
}

// moeQuantCheck validates the common grouping inputs.
func (b *Backend) moeQuantCheck(wb *buffer, name string, tileCols, totalTiles, K, N, P int) (int, error) {
	if name == "" {
		return 0, fmt.Errorf("vulkan: no grouped MoE shader for %s", wb.typ)
	}
	if !compute.Qwen4MoEQuantSupported(wb.typ) {
		return 0, fmt.Errorf("vulkan: grouped MoE type %s is not supported", wb.typ)
	}
	if wb.Ne0() != K || dimOr1(wb.dims, 1) != N {
		return 0, compute.ErrShape
	}
	e := dimOr1(wb.dims, 2)
	if e <= 0 {
		return 0, compute.ErrShape
	}
	if bs := wb.typ.BlockSize(); bs > 1 && K%bs != 0 {
		return 0, fmt.Errorf("vulkan: grouped MoE row length %d is not a multiple of block %d", K, bs)
	}
	if tileCols < 4 || tileCols > 32 || tileCols%4 != 0 {
		return 0, fmt.Errorf("vulkan: grouped MoE tileCols %d out of range", tileCols)
	}
	if K <= 0 || N <= 0 || P <= 0 || totalTiles <= 0 {
		return 0, compute.ErrShape
	}
	return e, nil
}

// MoEGroupedMatMulQuant implements compute.Qwen4GroupedMoEQuantBackend.
func (b *Backend) MoEGroupedMatMulQuant(w, x, starts, counts compute.Buffer, tileCols, totalTiles, K, N, P int) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	sb, err := asBuffer(starts)
	if err != nil {
		return nil, err
	}
	cb, err := asBuffer(counts)
	if err != nil {
		return nil, err
	}
	name := moeQuantWShaders[wb.typ]
	e, err := b.moeQuantCheck(wb, name, tileCols, totalTiles, K, N, P)
	if err != nil {
		return nil, err
	}
	if xb.Ne0() != K || dimOr1(xb.dims, 1) != P {
		return nil, compute.ErrShape
	}
	if sb.NumElements() != e || cb.NumElements() != e {
		return nil, compute.ErrShape
	}
	gx := ceilDiv(uint32(N), 64)
	if gx > maxWorkGroups || uint32(totalTiles) > maxWorkGroups {
		return nil, fmt.Errorf("vulkan: grouped MoE dispatch too large")
	}
	out, err := b.newF32Buffer(N, P)
	if err != nil {
		return nil, err
	}
	if err := b.dispatch(name, []*buffer{wb, xb, sb, cb, out},
		push(uint32(K), uint32(N), uint32(P), uint32(e), uint32(tileCols), uint32(0)),
		[3]uint32{gx, uint32(totalTiles), 1}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MoEGroupedMatMulQuantT implements compute.Qwen4GroupedMoEQuantBackend.
func (b *Backend) MoEGroupedMatMulQuantT(w, dY, starts, counts compute.Buffer, tileCols, totalTiles, K, N, P int) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	db, err := asBuffer(dY)
	if err != nil {
		return nil, err
	}
	sb, err := asBuffer(starts)
	if err != nil {
		return nil, err
	}
	cb, err := asBuffer(counts)
	if err != nil {
		return nil, err
	}
	name := moeQuantTWShaders[wb.typ]
	e, err := b.moeQuantCheck(wb, name, tileCols, totalTiles, K, N, P)
	if err != nil {
		return nil, err
	}
	if db.Ne0() != N || dimOr1(db.dims, 1) != P {
		return nil, compute.ErrShape
	}
	if sb.NumElements() != e || cb.NumElements() != e {
		return nil, compute.ErrShape
	}
	gx := ceilDiv(uint32(K), 64)
	if gx > maxWorkGroups || uint32(totalTiles) > maxWorkGroups {
		return nil, fmt.Errorf("vulkan: grouped MoE dispatch too large")
	}
	out, err := b.newF32Buffer(K, P)
	if err != nil {
		return nil, err
	}
	if err := b.dispatch(name, []*buffer{wb, db, sb, cb, out},
		push(uint32(K), uint32(N), uint32(P), uint32(e), uint32(tileCols), uint32(0)),
		[3]uint32{gx, uint32(totalTiles), 1}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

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

// DotStreams implements compute.Qwen4HCBackend.
func (b *Backend) DotStreams(a, bb compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	ab, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	bbuf, err := asBuffer(bb)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(hc * T)
	if err := b.dispatch1D("dot_streams", []*buffer{ab, bbuf, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// DotStreamsBackB implements compute.Qwen4HCBackend.
func (b *Backend) DotStreamsBackB(g, a compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	ab, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("dot_streams_back_b", []*buffer{gb, ab, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ReplicateFeatures implements compute.Qwen4HCBackend.
func (b *Backend) ReplicateFeatures(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("replicate_features", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ReplicateFeaturesBack implements compute.Qwen4HCBackend.
func (b *Backend) ReplicateFeaturesBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(hc * T)
	if err := b.dispatch1D("replicate_features_back", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// SignedSqrt implements compute.Qwen4HCBackend.
func (b *Backend) SignedSqrt(a compute.Buffer) (compute.Buffer, error) {
	ab, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(ab.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(ab.NumElements())
	if err := b.dispatch1D("signed_sqrt", []*buffer{ab, out}, n, func(base uint32) []byte {
		return push(n, base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// SignedSqrtBack implements compute.Qwen4HCBackend.
func (b *Backend) SignedSqrtBack(x, dOut compute.Buffer) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(xb.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(xb.NumElements())
	if err := b.dispatch1D("signed_sqrt_back", []*buffer{xb, db, out}, n, func(base uint32) []byte {
		return push(n, base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// DilatedConv implements compute.Qwen4HCBackend.
func (b *Backend) DilatedConv(x, w compute.Buffer, kernel, dilation, channels, T int) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(channels, T)
	if err != nil {
		return nil, err
	}
	total := uint32(channels * T)
	if err := b.dispatch1D("dilated_conv", []*buffer{xb, wb, out}, total, func(base uint32) []byte {
		return push(uint32(channels), uint32(T), uint32(kernel), uint32(dilation), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// DilatedConvBack implements compute.Qwen4HCBackend.
func (b *Backend) DilatedConvBack(dOut, w compute.Buffer, kernel, dilation, channels, T int) (compute.Buffer, error) {
	db, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(channels, T)
	if err != nil {
		return nil, err
	}
	total := uint32(channels * T)
	if err := b.dispatch1D("dilated_conv_back", []*buffer{db, wb, out}, total, func(base uint32) []byte {
		return push(uint32(channels), uint32(T), uint32(kernel), uint32(dilation), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ExpandStreams implements compute.Qwen4HCBackend.
func (b *Backend) ExpandStreams(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, hc, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * hc * T)
	if err := b.dispatch1D("expand_streams", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ExpandStreamsBack implements compute.Qwen4HCBackend.
func (b *Backend) ExpandStreamsBack(g compute.Buffer, n, hc, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * T)
	if err := b.dispatch1D("expand_streams_back", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(hc), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ScaleCols implements compute.Qwen4MoEBackend.
func (b *Backend) ScaleCols(x, weights compute.Buffer, n, count int) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	wb, err := asBuffer(weights)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, count)
	if err != nil {
		return nil, err
	}
	total := uint32(n * count)
	if err := b.dispatch1D("scale_cols", []*buffer{xb, wb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(count), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ScatterAddCols implements compute.Qwen4MoEBackend.
func (b *Backend) ScatterAddCols(dst, src, weights, indices compute.Buffer, n, count, T int) error {
	db, err := asBuffer(dst)
	if err != nil {
		return err
	}
	sb, err := asBuffer(src)
	if err != nil {
		return err
	}
	wb, err := asBuffer(weights)
	if err != nil {
		return err
	}
	ib, err := asBuffer(indices)
	if err != nil {
		return err
	}
	total := uint32(n * count)
	return b.dispatch1D("scatter_add_cols", []*buffer{db, sb, wb, ib}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(count), uint32(T), base)
	})
}

// BroadcastRow1 implements compute.Qwen4MoEBackend.
func (b *Backend) BroadcastRow1(g compute.Buffer, n, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(n, T)
	if err != nil {
		return nil, err
	}
	total := uint32(n * T)
	if err := b.dispatch1D("broadcast_row1", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// BroadcastRow1Back implements compute.Qwen4MoEBackend.
func (b *Backend) BroadcastRow1Back(g compute.Buffer, n, T int) (compute.Buffer, error) {
	gb, err := asBuffer(g)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(1, T)
	if err != nil {
		return nil, err
	}
	total := uint32(T)
	if err := b.dispatch1D("broadcast_row1_back", []*buffer{gb, out}, total, func(base uint32) []byte {
		return push(uint32(n), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// SplitMergedRows implements compute.Qwen4SplitBackend.
func (b *Backend) SplitMergedRows(x compute.Buffer, first, second, T int) (compute.Buffer, compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, nil, err
	}
	a, err := b.newF32Buffer(first, T)
	if err != nil {
		return nil, nil, err
	}
	bv, err := b.newF32Buffer(second, T)
	if err != nil {
		b.Free(a)
		return nil, nil, err
	}
	total := uint32((first + second) * T)
	if err := b.dispatch1D("split_merged_rows", []*buffer{xb, a, bv}, total, func(base uint32) []byte {
		return push(uint32(first), uint32(second), uint32(T), base)
	}); err != nil {
		b.Free(a)
		b.Free(bv)
		return nil, nil, err
	}
	return a, bv, nil
}

// SplitMergedRowsBack implements compute.Qwen4SplitBackend.
func (b *Backend) SplitMergedRowsBack(da, db compute.Buffer, first, second, T int) (compute.Buffer, error) {
	ab, err := asBuffer(da)
	if err != nil {
		return nil, err
	}
	bb, err := asBuffer(db)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(first+second, T)
	if err != nil {
		return nil, err
	}
	total := uint32((first + second) * T)
	if err := b.dispatch1D("split_merged_rows_back", []*buffer{ab, bb, out}, total, func(base uint32) []byte {
		return push(uint32(first), uint32(second), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

func (b *Backend) moeBuffers(w, x, pair compute.Buffer) (*buffer, *buffer, *buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, nil, nil, err
	}
	xb, err := asBuffer(x)
	if err != nil {
		return nil, nil, nil, err
	}
	pb, err := asBuffer(pair)
	if err != nil {
		return nil, nil, nil, err
	}
	return wb, xb, pb, nil
}

// MoEGroupedMatMul implements compute.Qwen4GroupedMoEBackend.
func (b *Backend) MoEGroupedMatMul(w, x, pairExp compute.Buffer, K, N, P int) (compute.Buffer, error) {
	wb, xb, pb, err := b.moeBuffers(w, x, pairExp)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(N, P)
	if err != nil {
		return nil, err
	}
	total := uint32(N * P)
	if err := b.dispatch1D("moe_mm", []*buffer{wb, xb, pb, out}, total, func(base uint32) []byte {
		return push(uint32(K), uint32(N), uint32(P), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MoEGroupedMatMulT implements compute.Qwen4GroupedMoEBackend.
func (b *Backend) MoEGroupedMatMulT(w, dY, pairExp compute.Buffer, K, N, P int) (compute.Buffer, error) {
	wb, xb, pb, err := b.moeBuffers(w, dY, pairExp)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(K, P)
	if err != nil {
		return nil, err
	}
	total := uint32(K * P)
	if err := b.dispatch1D("moe_mm_t", []*buffer{wb, xb, pb, out}, total, func(base uint32) []byte {
		return push(uint32(K), uint32(N), uint32(P), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MoEGroupedLoRAMT implements compute.Qwen4GroupedMoEBackend.
func (b *Backend) MoEGroupedLoRAMT(m, x, pairExp compute.Buffer, O, R, P, so, sj int) (compute.Buffer, error) {
	mb, xb, pb, err := b.moeBuffers(m, x, pairExp)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(R, P)
	if err != nil {
		return nil, err
	}
	total := uint32(R * P)
	if err := b.dispatch1D("moe_lora_mt", []*buffer{mb, xb, pb, out}, total, func(base uint32) []byte {
		return push(uint32(O), uint32(R), uint32(P), uint32(so), uint32(sj), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MoEGroupedLoRAMM implements compute.Qwen4GroupedMoEBackend.
func (b *Backend) MoEGroupedLoRAMM(m, u, pairExp compute.Buffer, O, R, P, so, sj int) (compute.Buffer, error) {
	mb, ub, pb, err := b.moeBuffers(m, u, pairExp)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(O, P)
	if err != nil {
		return nil, err
	}
	total := uint32(O * P)
	if err := b.dispatch1D("moe_lora_mm", []*buffer{mb, ub, pb, out}, total, func(base uint32) []byte {
		return push(uint32(O), uint32(R), uint32(P), uint32(so), uint32(sj), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MoEGroupedLoRAGrad implements compute.Qwen4GroupedMoEBackend.
func (b *Backend) MoEGroupedLoRAGrad(x, u, starts, counts compute.Buffer, E, O, R, P, so, sj int) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	ub, err := asBuffer(u)
	if err != nil {
		return nil, err
	}
	sb, err := asBuffer(starts)
	if err != nil {
		return nil, err
	}
	cb, err := asBuffer(counts)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(O*R, E)
	if err != nil {
		return nil, err
	}
	total := uint32(E * O * R)
	if err := b.dispatch1D("moe_lora_grad", []*buffer{xb, ub, sb, cb, out}, total, func(base uint32) []byte {
		return push(uint32(E), uint32(O), uint32(R), uint32(P), uint32(so), uint32(sj), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}
