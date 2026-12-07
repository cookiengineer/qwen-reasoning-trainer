package vulkan

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"unsafe"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// errNoGemv reports that no fused dequant+GEMV shader exists for a type.
var errNoGemv = errors.New("vulkan: no fused gemv shader")

// gemvShaders maps a quantized type to its fused dequantize+GEMV shader.
var gemvShaders = map[quant.Type]string{
	quant.TypeF16:    "gemv_f16",
	quant.TypeQ8_0:   "gemv_q8_0",
	quant.TypeQ4_K:   "gemv_q4_k",
	quant.TypeQ5_K:   "gemv_q5_k_fast",
	quant.TypeQ6_K:   "gemv_q6_k_fast",
	quant.TypeQ3_K:   "gemv_q3_k",
	quant.TypeIQ4_XS: "gemv_iq4_xs_shared2",
	quant.TypeIQ4_NL: "gemv_iq4_nl",
	quant.TypeIQ3_S:  "gemv_iq3_s",
}

// gemvRowShaders maps a quantized type to its row-cooperative GEMV shader.
// These use one workgroup per output row so lanes read contiguous weight bytes,
// instead of one invocation per row with strided reads.
var gemvRowShaders = map[quant.Type]string{
	quant.TypeQ8_0: "gemv_row_q8_0",
	quant.TypeQ4_K: "gemv_row_q4_k",
	// Q5_K currently stays on the row-per-thread fast path: the cooperative
	// shader is slower than the legacy kernel at the model's projection shapes.
	quant.TypeQ6_K:   "gemv_row_q6_k",
	quant.TypeIQ4_XS: "gemv_row_iq4_xs",
}

// gemvMultiShaders are the multi-row/multi-token kernels used for speculative
// verification (2..8 activations per weight read).
var gemvMultiShaders = map[quant.Type]string{
	quant.TypeQ8_0:   "gemv_multi_q8_0",
	quant.TypeQ4_K:   "gemv_multi_q4_k",
	quant.TypeQ6_K:   "gemv_multi_q6_k",
	quant.TypeQ5_K:   "gemv_multi_q5_k",
	quant.TypeIQ4_XS: "gemv_multi_iq4_xs",
}

// legacyGEMV disables the row-cooperative GEMV paths for A/B benchmarking.
var legacyGEMV = os.Getenv("QWEN38_LEGACY_GEMV") == "1"

func envInt(key string, def int) int {
	if value := os.Getenv(key); value != "" {
		if n, err := strconv.Atoi(value); err == nil && n > 0 {
			return n
		}
	}
	return def
}

// Split-plan tuning knobs, overridable for benchmarks.
var (
	splitTargetWorkGroups = envInt("QWEN38_SPLIT_TARGET", 256)
	splitMinKeysPerSplit  = envInt("QWEN38_SPLIT_MIN_KEYS", 256)
)

// matmulWShaders maps a quantized type to its fused dequantize+GEMM shader
// (C = W x). It removes the float32 scratch of MatMulWeight for m > 1.
var matmulWShaders = map[quant.Type]string{
	quant.TypeF16:    "matmul_wq_f16",
	quant.TypeQ8_0:   "matmul_wq_q8_0",
	quant.TypeQ4_K:   "matmul_wq_q4_k",
	quant.TypeQ5_K:   "matmul_wq_q5_k",
	quant.TypeQ6_K:   "matmul_wq_q6_k",
	quant.TypeQ3_K:   "matmul_wq_q3_k",
	quant.TypeIQ4_XS: "matmul_wq_iq4_xs",
	quant.TypeIQ4_NL: "matmul_wq_iq4_nl",
	quant.TypeIQ3_S:  "matmul_wq_iq3_s",
}

// matmulTWShaders maps a quantized type to its fused dequantize+transposed GEMM
// shader (dX = W^T dY), the backward counterpart of matmulWShaders.
var matmulTWShaders = map[quant.Type]string{
	quant.TypeF16:    "matmul_t_wq_f16",
	quant.TypeQ8_0:   "matmul_t_wq_q8_0",
	quant.TypeQ4_K:   "matmul_t_wq_q4_k",
	quant.TypeQ5_K:   "matmul_t_wq_q5_k",
	quant.TypeQ6_K:   "matmul_t_wq_q6_k",
	quant.TypeQ3_K:   "matmul_t_wq_q3_k",
	quant.TypeIQ4_XS: "matmul_t_wq_iq4_xs",
	quant.TypeIQ4_NL: "matmul_t_wq_iq4_nl",
	quant.TypeIQ3_S:  "matmul_t_wq_iq3_s",
}

// Capabilities implements compute.Backend.
func (b *Backend) Capabilities() compute.Capabilities { return b.caps }

// Run serializes a complete operation group against other backend users. The
// callback must not call Run re-entrantly.
func (b *Backend) Run(fn func() error) error {
	b.execMu.Lock()
	defer b.execMu.Unlock()
	return fn()
}

// SetFlashAttention selects the packed tiled FlashAttention prefill kernel.
// It is enabled by default for headDim 256; disabling it selects the older
// blocked cached-attention fallback.
func (b *Backend) SetFlashAttention(enabled bool) { b.flashAttention = enabled }

func (b *Backend) newF32Buffer(dims ...int) (*buffer, error) {
	n := 1
	for _, d := range dims {
		n *= d
	}
	if buf, ok := b.scratchAlloc(uint64(n)*4, dims, quant.TypeF32); ok {
		return buf, nil
	}
	buf, err := b.allocBuffer(uint64(n)*4, vkBufferUsageStorage|vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
	if err != nil {
		return nil, err
	}
	buf.dims = dims
	buf.typ = quant.TypeF32
	return buf, nil
}

func asBuffer(buf compute.Buffer) (*buffer, error) {
	x, ok := buf.(*buffer)
	if !ok {
		return nil, fmt.Errorf("vulkan: foreign buffer")
	}
	return x, nil
}

// Alloc implements compute.Backend.
func (b *Backend) Alloc(dims []int, t quant.Type) (compute.Buffer, error) {
	buf, err := b.newF32Buffer(dims...)
	if err != nil {
		return nil, err
	}
	buf.typ = t
	return buf, nil
}

// Upload implements compute.Backend.
func (b *Backend) Upload(t *compute.Tensor) (compute.Buffer, error) {
	if len(t.F32) == 0 {
		return b.newF32Buffer(1)
	}
	return b.uploadTensor(t)
}

// Download implements compute.Backend.
func (b *Backend) Download(buf compute.Buffer) (*compute.Tensor, error) {
	x, err := asBuffer(buf)
	if err != nil {
		return nil, err
	}
	if err := b.flush(); err != nil {
		return nil, err
	}
	return b.downloadBuffer(x)
}

// Free implements compute.Backend. Buffers freed while commands are being
// recorded are destroyed after the next flush.
func (b *Backend) Free(buf compute.Buffer) {
	x, ok := buf.(*buffer)
	if !ok || x == nil || x.shared {
		return
	}
	if os.Getenv("QWEN4_TRACE_FREE") != "" {
		if x.freed {
			fmt.Fprintf(os.Stderr, "double free: buf=%p size=%d dims=%v\n", x, x.size, x.dims)
			panic("double free")
		}
		x.freed = true
	}
	// Drop the buffer from its allocation-scope log so EndScope does not free a
	// buffer the owning op already released.
	if x.scopeIdx >= 0 && x.scopeIdx < len(b.scopeLog) && b.scopeLog[x.scopeIdx] == x {
		b.scopeLog[x.scopeIdx] = nil
	}
	x.scopeIdx = -1
	if b.recording {
		b.pending = append(b.pending, x)
		return
	}
	b.destroyBuffer(x)
}

// destroyBuffer releases a buffer back to the pool, or frees it when the pool
// is disabled or full. Non-owning views are ignored.
func (b *Backend) destroyBuffer(x *buffer) {
	if x.shared {
		return
	}
	if !b.closed && b.poolPut(x) {
		return
	}
	b.freeBuffer(x)
}

// freeBuffer unmaps and destroys a buffer's Vulkan resources.
func (b *Backend) freeBuffer(x *buffer) {
	if x.mapped != nil {
		vkCall(b.vk.UnmapMemory, b.device, x.mem)
		x.mapped = nil
	}
	vkCall(b.vk.DestroyBuffer, b.device, x.buf, 0)
	vkCall(b.vk.FreeMemory, b.device, x.mem, 0)
	if b.deviceBytes >= x.size {
		b.deviceBytes -= x.size
	}
}

// drainPool frees every pooled buffer.
func (b *Backend) drainPool() {
	for key, list := range b.pool {
		for _, buf := range list {
			b.freeBuffer(buf)
		}
		delete(b.pool, key)
	}
	b.poolBytes = 0
}

// Sync implements compute.Backend.
func (b *Backend) Sync() error {
	return b.flush()
}

// Close implements compute.Backend.
func (b *Backend) Close() error {
	if b.closed {
		return nil
	}
	if b.recording {
		b.flush()
	}
	b.closed = true
	b.drainPool()
	if b.dummy != nil {
		b.freeBuffer(b.dummy)
		b.dummy = nil
	}
	if b.device != 0 {
		vkCall(b.vk.DeviceWaitIdle, b.device)
		if b.queryPool != 0 {
			vkCall(b.vk.DestroyQueryPool, b.device, b.queryPool, 0)
			b.queryPool = 0
		}
		vkCall(b.vk.DestroyDevice, b.device, 0)
	}
	if b.instance != 0 {
		vkCall(b.vk.DestroyInstance, b.instance, 0)
	}
	return nil
}

func (b *Backend) uploadInt32(vals []int32) (*buffer, error) {
	size := uint64(len(vals)) * 4
	src := unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), int(size))
	if buf, ok := b.scratchAlloc(size, []int{len(vals)}, quant.TypeF32); ok {
		if err := b.writeBytes(buf, src); err != nil {
			return nil, err
		}
		return buf, nil
	}
	buf, err := b.allocBuffer(size, vkBufferUsageStorage|vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
	if err != nil {
		return nil, err
	}
	buf.dims = []int{len(vals)}
	if err := b.writeBytes(buf, src); err != nil {
		b.destroyBuffer(buf)
		return nil, err
	}
	return buf, nil
}

// Unary implements compute.Backend.
func (b *Backend) Unary(op compute.UnaryOp, a compute.Buffer) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(x.NumElements())
	if err := b.dispatch1D("unary", []*buffer{x, out}, n, func(base uint32) []byte {
		return push(n, uint32(op), float32(0), base)
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// Scale implements compute.Backend.
func (b *Backend) Scale(a compute.Buffer, s float32) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(x.NumElements())
	if err := b.dispatch1D("unary", []*buffer{x, out}, n, func(base uint32) []byte {
		return push(n, uint32(9), s, base)
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// AdamWStep implements compute.Backend.
func (b *Backend) AdamWStep(param, grad, m, v compute.Buffer, p compute.AdamWParams) error {
	x, err := asBuffer(param)
	if err != nil {
		return err
	}
	g, err := asBuffer(grad)
	if err != nil {
		return err
	}
	gm, err := asBuffer(m)
	if err != nil {
		return err
	}
	gv, err := asBuffer(v)
	if err != nil {
		return err
	}
	n := uint32(x.NumElements())
	if g.NumElements() != int(n) || gm.NumElements() != int(n) || gv.NumElements() != int(n) {
		return compute.ErrShape
	}
	groups := [3]uint32{ceilDiv(n, 64), 1, 1}
	return b.dispatch("opt_step_adamw", []*buffer{x, g, gm, gv},
		push(n, p.Alpha, p.Beta1, p.Beta2, p.Eps, p.WeightDecay, p.Beta1Hat, p.Beta2Hat), groups)
}

// SumSquares implements compute.Backend.
func (b *Backend) SumSquares(dst, src compute.Buffer) error {
	d, err := asBuffer(dst)
	if err != nil {
		return err
	}
	s, err := asBuffer(src)
	if err != nil {
		return err
	}
	if d.NumElements() < 1 {
		return compute.ErrShape
	}
	n := uint32(s.NumElements())
	groups := [3]uint32{ceilDiv(n, 256), 1, 1}
	if groups[0] == 0 {
		groups[0] = 1
	}
	return b.dispatch("sum_squares", []*buffer{s, d}, push(n, uint32(0)), groups)
}

// FillZero implements compute.GradAddBackend.
func (b *Backend) FillZero(dst compute.Buffer) error {
	d, err := asBuffer(dst)
	if err != nil {
		return err
	}
	if d.typ != quant.TypeF32 {
		return compute.ErrShape
	}
	n := uint32(d.NumElements())
	return b.dispatch1D("fill_zero", []*buffer{d}, n, func(base uint32) []byte {
		return push(n, base)
	})
}

// AddInto implements compute.GradAddBackend via the in-place binary shader.
func (b *Backend) AddInto(dst, src compute.Buffer) error {
	d, err := asBuffer(dst)
	if err != nil {
		return err
	}
	s, err := asBuffer(src)
	if err != nil {
		return err
	}
	if d.typ != quant.TypeF32 || s.typ != quant.TypeF32 || d.NumElements() != s.NumElements() {
		return compute.ErrShape
	}
	n := uint32(d.NumElements())
	return b.dispatch1D("binary", []*buffer{d, s, d}, n, func(base uint32) []byte {
		return push(n, uint32(compute.BinaryAdd), base)
	})
}

// Binary implements compute.Backend.
func (b *Backend) Binary(op compute.BinaryOp, a, c compute.Buffer) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	y, err := asBuffer(c)
	if err != nil {
		return nil, err
	}
	if x.NumElements() != y.NumElements() {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(x.NumElements())
	if err := b.dispatch1D("binary", []*buffer{x, y, out}, n, func(base uint32) []byte {
		return push(n, uint32(op), base)
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// MatMul implements compute.Backend.
func (b *Backend) MatMul(a, c compute.Buffer) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	y, err := asBuffer(c)
	if err != nil {
		return nil, err
	}
	k := x.Ne0()
	n := dimOr1(x.dims, 1)
	m := dimOr1(y.dims, 1)
	if y.Ne0() != k {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(n, m)
	if err != nil {
		return nil, err
	}
	// Tiled GEMM: one 64x64 workgroup tile per output block.
	gx := ceilDiv(uint32(n), 64)
	gy := ceilDiv(uint32(m), 64)
	if gx > 65535 || gy > 65535 {
		b.Free(out)
		return nil, fmt.Errorf("vulkan: matmul dimensions too large (%d x %d)", n, m)
	}
	groups := [3]uint32{gx, gy, 1}
	if err := b.dispatch("matmul", []*buffer{x, y, out}, push(uint32(k), uint32(n), uint32(m), uint32(0)), groups); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// WeightView implements compute.WeightViewBackend.
func (b *Backend) WeightView(w compute.Buffer, byteOffset int64, dims []int) (compute.Buffer, error) {
	src, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	n := 1
	for _, d := range dims {
		n *= d
	}
	size, err := src.typ.Size(int64(n))
	if err != nil {
		return nil, err
	}
	if byteOffset < 0 || byteOffset%256 != 0 || uint64(byteOffset)+uint64(size) > src.size {
		return nil, compute.ErrShape
	}
	return &buffer{
		b: b, buf: src.buf, mem: src.mem, mapped: src.mapped,
		hostVisible: src.hostVisible, usage: src.usage, staging: src.staging,
		scopeIdx: -1, size: uint64(size), offset: src.offset + uint64(byteOffset),
		dims: append([]int(nil), dims...), typ: src.typ, shared: true,
	}, nil
}

// MatMulTranspose implements compute.Backend.
func (b *Backend) MatMulTranspose(w, x compute.Buffer) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	k := wb.Ne0()
	n := dimOr1(wb.dims, 1)
	if xb.Ne0() != n {
		return nil, compute.ErrShape
	}
	m := dimOr1(xb.dims, 1)
	out, err := b.newF32Buffer(k, m)
	if err != nil {
		return nil, err
	}
	total := uint32(k * m)
	if err := b.dispatch1D("matmul_transpose", []*buffer{wb, xb, out}, total, func(base uint32) []byte {
		return push(uint32(k), uint32(n), uint32(m), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// RMSNorm implements compute.Backend.
func (b *Backend) RMSNorm(a, w compute.Buffer, eps float32) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	var wb *buffer
	hasW := uint32(0)
	if w != nil {
		wb, err = asBuffer(w)
		if err != nil {
			return nil, err
		}
		hasW = 1
	}
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("rms_norm", []*buffer{x, wb, out}, push(uint32(rowLen), uint32(rows), eps, hasW), groups); err != nil {
		return nil, err
	}
	return out, nil
}

// RMSNormAdd computes sum = a+b and norm = RMSNorm(sum, w) in one dispatch.
func (b *Backend) RMSNormAdd(a, add, w compute.Buffer, eps float32) (compute.Buffer, compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, nil, err
	}
	r, err := asBuffer(add)
	if err != nil {
		return nil, nil, err
	}
	if len(x.dims) != len(r.dims) {
		return nil, nil, compute.ErrShape
	}
	for i := range x.dims {
		if x.dims[i] != r.dims[i] {
			return nil, nil, compute.ErrShape
		}
	}
	sum, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		b.Free(sum)
		return nil, nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	var wb *buffer
	hasW := uint32(0)
	if w != nil {
		wb, err = asBuffer(w)
		if err != nil {
			b.Free(sum)
			b.Free(out)
			return nil, nil, err
		}
		hasW = 1
	}
	if err := b.dispatch("rms_norm_add", []*buffer{x, r, wb, sum, out},
		push(uint32(rowLen), uint32(rows), eps, hasW), [3]uint32{uint32(rows), 1, 1}); err != nil {
		b.Free(sum)
		b.Free(out)
		return nil, nil, err
	}
	return sum, out, nil
}

// RMSNormBack implements compute.Backend.
func (b *Backend) RMSNormBack(a, w, dOut compute.Buffer, eps float32) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	d, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	var wb *buffer
	hasW := uint32(0)
	if w != nil {
		wb, err = asBuffer(w)
		if err != nil {
			return nil, err
		}
		hasW = 1
	}
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("rms_norm_back", []*buffer{x, wb, d, out}, push(uint32(rowLen), uint32(rows), eps, hasW), groups); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// SiluBack implements compute.Backend.
func (b *Backend) SiluBack(x, dOut compute.Buffer) (compute.Buffer, error) {
	xa, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	da, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(xa.dims...)
	if err != nil {
		return nil, err
	}
	n := uint32(xa.NumElements())
	if err := b.dispatch1D("silu_back", []*buffer{xa, da, out}, n, func(base uint32) []byte {
		return push(n, base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// L2Norm implements compute.Backend.
func (b *Backend) L2Norm(a compute.Buffer, eps float32) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("l2_norm", []*buffer{x, out}, push(uint32(rowLen), uint32(rows), eps, uint32(0)), groups); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// L2NormBack implements compute.Backend.
func (b *Backend) L2NormBack(a, dOut compute.Buffer, eps float32) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	d, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("l2_norm_back", []*buffer{x, d, out}, push(uint32(rowLen), uint32(rows), eps, uint32(0)), groups); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// Softmax implements compute.Backend.
func (b *Backend) Softmax(a compute.Buffer) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := x.Ne0()
	rows := x.NumElements() / rowLen
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("softmax", []*buffer{x, out}, push(uint32(rowLen), uint32(rows)), groups); err != nil {
		return nil, err
	}
	return out, nil
}

// SoftmaxBack implements compute.Backend.
func (b *Backend) SoftmaxBack(out, dOut compute.Buffer) (compute.Buffer, error) {
	o, err := asBuffer(out)
	if err != nil {
		return nil, err
	}
	d, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	dx, err := b.newF32Buffer(o.dims...)
	if err != nil {
		return nil, err
	}
	rowLen := o.Ne0()
	rows := o.NumElements() / rowLen
	groups := [3]uint32{uint32(rows), 1, 1}
	if err := b.dispatch("soft_max_back", []*buffer{o, d, dx}, push(uint32(rowLen), uint32(rows)), groups); err != nil {
		b.Free(dx)
		return nil, err
	}
	return dx, nil
}

// CrossEntropy implements compute.Backend.
func (b *Backend) CrossEntropy(logits compute.Buffer, targets []int32, ignoreIndex int) (compute.Buffer, compute.Buffer, error) {
	t, err := asBuffer(logits)
	if err != nil {
		return nil, nil, err
	}
	V := t.Ne0()
	T := dimOr1(t.dims, 1)
	if len(targets) != T {
		return nil, nil, compute.ErrShape
	}
	lb, err := b.newZeroF32Buffer(1)
	if err != nil {
		return nil, nil, err
	}
	dl, err := b.newZeroF32Buffer(V, T)
	if err != nil {
		b.Free(lb)
		return nil, nil, err
	}
	count := 0
	for _, tg := range targets {
		if int(tg) != ignoreIndex {
			count++
		}
	}
	inv := float32(0)
	if count > 0 {
		inv = 1 / float32(count)
	}
	idx, err := b.uploadInt32(targets)
	if err != nil {
		b.Free(lb)
		b.Free(dl)
		return nil, nil, err
	}
	defer b.Free(idx)
	pc := push(uint32(V), uint32(T), inv, ignoreIndex)
	if err := b.dispatch("cross_entropy", []*buffer{t, idx, lb, dl}, pc, [3]uint32{uint32(T), 1, 1}); err != nil {
		b.Free(lb)
		b.Free(dl)
		return nil, nil, err
	}
	return lb, dl, nil
}

// SplitQG implements compute.Backend.
func (b *Backend) SplitQG(qg compute.Buffer, hd, nHead, T int) (compute.Buffer, compute.Buffer, error) {
	return b.splitQG(qg, hd, nHead, T, false)
}

// SplitQGSigmoid splits Q+gate and applies sigmoid to the gate half in the same
// dispatch.
func (b *Backend) SplitQGSigmoid(qg compute.Buffer, hd, nHead, T int) (compute.Buffer, compute.Buffer, error) {
	return b.splitQG(qg, hd, nHead, T, true)
}

func (b *Backend) splitQG(qg compute.Buffer, hd, nHead, T int, sigmoid bool) (compute.Buffer, compute.Buffer, error) {
	x, err := asBuffer(qg)
	if err != nil {
		return nil, nil, err
	}
	q, err := b.newF32Buffer(hd, nHead, T)
	if err != nil {
		return nil, nil, err
	}
	gate, err := b.newF32Buffer(nHead*hd, T)
	if err != nil {
		b.Free(q)
		return nil, nil, err
	}
	sig := uint32(0)
	if sigmoid {
		sig = 1
	}
	total := uint32(hd * nHead * T)
	if err := b.dispatch1D("qg_split", []*buffer{x, q, gate}, total, func(base uint32) []byte {
		return push(uint32(hd), uint32(nHead), uint32(T), base, sig)
	}); err != nil {
		b.Free(q)
		b.Free(gate)
		return nil, nil, err
	}
	return q, gate, nil
}

// GatedSilu computes silu(gate) * up in one dispatch.
func (b *Backend) GatedSilu(gate, up compute.Buffer) (compute.Buffer, error) {
	g, err := asBuffer(gate)
	if err != nil {
		return nil, err
	}
	u, err := asBuffer(up)
	if err != nil {
		return nil, err
	}
	if g.NumElements() != u.NumElements() {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(g.dims...)
	if err != nil {
		return nil, err
	}
	total := uint32(g.NumElements())
	if err := b.dispatch1D("gated_silu", []*buffer{g, u, out}, total, func(base uint32) []byte {
		return push(total, base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GDNGate computes softplus(alpha+dt)*a with dt/a broadcast over T.
func (b *Backend) GDNGate(alpha, dt, a compute.Buffer, nV, T int) (compute.Buffer, error) {
	x, err := asBuffer(alpha)
	if err != nil {
		return nil, err
	}
	d, err := asBuffer(dt)
	if err != nil {
		return nil, err
	}
	av, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	if nV <= 0 || T <= 0 || x.NumElements() != nV*T {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(1, nV, T)
	if err != nil {
		return nil, err
	}
	total := uint32(nV * T)
	if err := b.dispatch1D("gdn_gate", []*buffer{x, d, av, out}, total, func(base uint32) []byte {
		return push(uint32(nV), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GDNGateBeta computes softplus(alpha+dt)*a and sigmoid(betaRaw) in one
// dispatch. dt/a are broadcast over T.
func (b *Backend) GDNGateBeta(alpha, betaRaw, dt, a compute.Buffer, nV, T int) (compute.Buffer, compute.Buffer, error) {
	x, err := asBuffer(alpha)
	if err != nil {
		return nil, nil, err
	}
	br, err := asBuffer(betaRaw)
	if err != nil {
		return nil, nil, err
	}
	d, err := asBuffer(dt)
	if err != nil {
		return nil, nil, err
	}
	av, err := asBuffer(a)
	if err != nil {
		return nil, nil, err
	}
	if nV <= 0 || T <= 0 || x.NumElements() != nV*T || br.NumElements() != nV*T {
		return nil, nil, compute.ErrShape
	}
	gate, err := b.newF32Buffer(1, nV, T)
	if err != nil {
		return nil, nil, err
	}
	beta, err := b.newF32Buffer(1, nV, T)
	if err != nil {
		b.Free(gate)
		return nil, nil, err
	}
	total := uint32(nV * T)
	if err := b.dispatch1D("gdn_gate_beta", []*buffer{x, br, d, av, gate, beta}, total, func(base uint32) []byte {
		return push(uint32(nV), uint32(T), base)
	}); err != nil {
		b.Free(gate)
		b.Free(beta)
		return nil, nil, err
	}
	return gate, beta, nil
}

// MTPConcat builds the NextN [e_norm ; h_norm] projection input. hiddenRows
// may be nil for a single-token decode step, in which case row zero uses prevH.
func (b *Backend) MTPConcat(emb, hiddenRows, prevH, wE, wH compute.Buffer, n, t int, eps float32) (compute.Buffer, error) {
	e, err := asBuffer(emb)
	if err != nil {
		return nil, err
	}
	ph, err := asBuffer(prevH)
	if err != nil {
		return nil, err
	}
	we, err := asBuffer(wE)
	if err != nil {
		return nil, err
	}
	wh, err := asBuffer(wH)
	if err != nil {
		return nil, err
	}
	if n <= 0 || t <= 0 || e.NumElements() < n*t || ph.NumElements() < n {
		return nil, compute.ErrShape
	}
	var hr *buffer
	if hiddenRows != nil {
		hr, err = asBuffer(hiddenRows)
		if err != nil {
			return nil, err
		}
		if t > 1 && hr.NumElements() < n*(t-1) {
			return nil, compute.ErrShape
		}
	}
	out, err := b.newF32Buffer(2*n, t)
	if err != nil {
		return nil, err
	}
	for base := 0; base < t; base += maxWorkGroups {
		rows := t - base
		if rows > maxWorkGroups {
			rows = maxWorkGroups
		}
		pc := push(uint32(n), uint32(t), eps, uint32(base))
		if err := b.dispatch("mtp_concat", []*buffer{e, hr, ph, we, wh, out}, pc, [3]uint32{uint32(rows), 1, 1}); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// SSMConvSilu is the causal conv1d forward with a SiLU epilogue.
func (b *Backend) SSMConvSilu(sx, c compute.Buffer) (compute.Buffer, error) {
	s, err := asBuffer(sx)
	if err != nil {
		return nil, err
	}
	cc, err := asBuffer(c)
	if err != nil {
		return nil, err
	}
	if dimOr1(s.dims, 2) != 1 {
		return nil, fmt.Errorf("vulkan: SSMConvSilu supports a single sequence")
	}
	dConv := cc.Ne0()
	dInner := dimOr1(cc.dims, 1)
	ncs := s.Ne0()
	nT := ncs - dConv + 1
	if nT < 0 || dimOr1(s.dims, 1) != dInner {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(dInner, nT, 1)
	if err != nil {
		return nil, err
	}
	total := uint32(dInner * nT)
	if err := b.dispatch1D("ssm_conv_silu", []*buffer{s, cc, out}, total, func(base uint32) []byte {
		return push(uint32(dConv), uint32(dInner), uint32(ncs), uint32(nT), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GatherHeads3 gathers q, k, and v channels in one dispatch.
func (b *Backend) GatherHeads3(convOut compute.Buffer, headK, nK, headV, nV, T, convDim int) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	cv, err := asBuffer(convOut)
	if err != nil {
		return nil, nil, nil, err
	}
	q, err := b.newF32Buffer(headK, nK, T)
	if err != nil {
		return nil, nil, nil, err
	}
	k, err := b.newF32Buffer(headK, nK, T)
	if err != nil {
		b.Free(q)
		return nil, nil, nil, err
	}
	v, err := b.newF32Buffer(headV, nV, T)
	if err != nil {
		b.Free(q)
		b.Free(k)
		return nil, nil, nil, err
	}
	total := uint32(2*headK*nK*T + headV*nV*T)
	if err := b.dispatch1D("gather_heads3", []*buffer{cv, q, k, v}, total, func(base uint32) []byte {
		return push(uint32(headK), uint32(nK), uint32(headV), uint32(nV), uint32(T), uint32(convDim), base)
	}); err != nil {
		b.Free(q)
		b.Free(k)
		b.Free(v)
		return nil, nil, nil, err
	}
	return q, k, v, nil
}

// GatherHeads3Norm gathers q, k, and v channels and L2-normalizes q/k in one
// dispatch.
func (b *Backend) GatherHeads3Norm(convOut compute.Buffer, headK, nK, headV, nV, T, convDim int, eps float32) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	cv, err := asBuffer(convOut)
	if err != nil {
		return nil, nil, nil, err
	}
	q, err := b.newF32Buffer(headK, nK, T)
	if err != nil {
		return nil, nil, nil, err
	}
	k, err := b.newF32Buffer(headK, nK, T)
	if err != nil {
		b.Free(q)
		return nil, nil, nil, err
	}
	v, err := b.newF32Buffer(headV, nV, T)
	if err != nil {
		b.Free(q)
		b.Free(k)
		return nil, nil, nil, err
	}
	totalRows := 2*nK*T + nV*T
	for base := 0; base < totalRows; base += maxWorkGroups {
		rows := totalRows - base
		if rows > maxWorkGroups {
			rows = maxWorkGroups
		}
		pc := push(uint32(headK), uint32(nK), uint32(headV), uint32(nV), uint32(T), uint32(convDim), eps, uint32(base))
		if err := b.dispatch("gather_heads3_norm", []*buffer{cv, q, k, v}, pc, [3]uint32{uint32(rows), 1, 1}); err != nil {
			b.Free(q)
			b.Free(k)
			b.Free(v)
			return nil, nil, nil, err
		}
	}
	return q, k, v, nil
}

// L2Norm2 normalizes two equally shaped tensors in one dispatch.
func (b *Backend) L2Norm2(a, c compute.Buffer, eps float32) (compute.Buffer, compute.Buffer, error) {
	x0, err := asBuffer(a)
	if err != nil {
		return nil, nil, err
	}
	x1, err := asBuffer(c)
	if err != nil {
		return nil, nil, err
	}
	if x0.NumElements() != x1.NumElements() {
		return nil, nil, compute.ErrShape
	}
	y0, err := b.newF32Buffer(x0.dims...)
	if err != nil {
		return nil, nil, err
	}
	y1, err := b.newF32Buffer(x1.dims...)
	if err != nil {
		b.Free(y0)
		return nil, nil, err
	}
	rowLen := x0.Ne0()
	rows := x0.NumElements() / rowLen
	if err := b.dispatch("l2_norm2", []*buffer{x0, y0, x1, y1},
		push(uint32(rowLen), uint32(rows), eps), [3]uint32{uint32(rows), 1, 1}); err != nil {
		b.Free(y0)
		b.Free(y1)
		return nil, nil, err
	}
	return y0, y1, nil
}

// NormSiluMul computes rms_norm(x, w) * silu(z) in one dispatch.
func (b *Backend) NormSiluMul(x, w, z compute.Buffer, eps float32) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	zb, err := asBuffer(z)
	if err != nil {
		return nil, err
	}
	if xb.NumElements() != zb.NumElements() || wb.NumElements() <= 0 {
		return nil, compute.ErrShape
	}
	rowLen := wb.NumElements()
	if xb.NumElements()%rowLen != 0 {
		return nil, compute.ErrShape
	}
	rows := xb.NumElements() / rowLen
	out, err := b.newF32Buffer(xb.dims...)
	if err != nil {
		return nil, err
	}
	if err := b.dispatch("norm_silu_mul", []*buffer{xb, wb, zb, out},
		push(uint32(rowLen), uint32(rows), eps), [3]uint32{uint32(rows), 1, 1}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// SplitQGBack implements compute.Backend.
func (b *Backend) SplitQGBack(dq, dgate compute.Buffer) (compute.Buffer, error) {
	a, err := asBuffer(dq)
	if err != nil {
		return nil, err
	}
	g, err := asBuffer(dgate)
	if err != nil {
		return nil, err
	}
	hd := a.Ne0()
	nHead := dimOr1(a.dims, 1)
	T := dimOr1(a.dims, 2)
	dqg, err := b.newF32Buffer(2*hd*nHead, T)
	if err != nil {
		return nil, err
	}
	total := uint32(hd * nHead * T)
	if err := b.dispatch1D("qg_merge", []*buffer{a, g, dqg}, total, func(base uint32) []byte {
		return push(uint32(hd), uint32(nHead), uint32(T), base)
	}); err != nil {
		b.Free(dqg)
		return nil, err
	}
	return dqg, nil
}

// Reshape implements compute.Backend. It returns a non-owning view with new
// dims; the caller must not free it (Free is a no-op anyway).
func (b *Backend) Reshape(buf compute.Buffer, dims []int) (compute.Buffer, error) {
	x, err := asBuffer(buf)
	if err != nil {
		return nil, err
	}
	n := 1
	for _, d := range dims {
		n *= d
	}
	if n != x.NumElements() {
		return nil, compute.ErrShape
	}
	v := *x
	v.dims = append([]int(nil), dims...)
	v.shared = true
	return &v, nil
}

// SliceF32 returns a non-owning float32 view starting at byteOffset inside buf.
// Vulkan storage-buffer offsets must satisfy the device alignment; 16 bytes is
// the minimum guaranteed for every implementation we target. Callers that
// concatenate weights should align segment boundaries accordingly.
func (b *Backend) SliceF32(buf compute.Buffer, byteOffset int, dims []int) (compute.Buffer, error) {
	x, err := asBuffer(buf)
	if err != nil {
		return nil, err
	}
	if x.typ != quant.TypeF32 || byteOffset < 0 || byteOffset%16 != 0 {
		return nil, compute.ErrShape
	}
	n := 1
	for _, d := range dims {
		n *= d
	}
	size := uint64(n) * 4
	start := x.offset + uint64(byteOffset)
	if start+size > x.offset+x.size {
		return nil, compute.ErrShape
	}
	v := *x
	v.dims = append([]int(nil), dims...)
	v.offset = start
	v.size = size
	v.shared = true
	return &v, nil
}

// ConvInput implements compute.Backend. The history rows are zeroed.
func (b *Backend) ConvInput(qkv compute.Buffer, dConv, convDim, T int) (compute.Buffer, error) {
	t, err := asBuffer(qkv)
	if err != nil {
		return nil, err
	}
	ncs := dConv - 1 + T
	out, err := b.newZeroF32Buffer(ncs, convDim, 1)
	if err != nil {
		return nil, err
	}
	total := uint32(convDim * T)
	if err := b.dispatch1D("conv_input", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(dConv), uint32(convDim), uint32(T), uint32(ncs), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ConvInputState builds the causal-conv input from a persistent history buffer
// and a new qkv chunk, then updates the history to the tail of the combined
// input.
func (b *Backend) ConvInputState(qkv, hist compute.Buffer, dConv, convDim, T int) (compute.Buffer, error) {
	t, err := asBuffer(qkv)
	if err != nil {
		return nil, err
	}
	h, err := asBuffer(hist)
	if err != nil {
		return nil, err
	}
	ncs := dConv - 1 + T
	out, err := b.newF32Buffer(ncs, convDim, 1)
	if err != nil {
		return nil, err
	}
	total := uint32(ncs * convDim)
	if err := b.dispatch1D("conv_input_state", []*buffer{t, h, out}, total, func(base uint32) []byte {
		return push(uint32(dConv), uint32(convDim), uint32(T), uint32(ncs), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	htotal := uint32((dConv - 1) * convDim)
	if err := b.dispatch1D("conv_state_update", []*buffer{out, h}, htotal, func(base uint32) []byte {
		return push(uint32(dConv), uint32(convDim), uint32(ncs), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// LastToken copies the last token column of x [N,T] into [N,1].
func (b *Backend) LastToken(x compute.Buffer) (compute.Buffer, error) {
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	n := xb.Ne0()
	t := dimOr1(xb.dims, 1)
	if t <= 0 {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(n, 1)
	if err != nil {
		return nil, err
	}
	if err := b.dispatch1D("last_token", []*buffer{xb, out}, uint32(n), func(base uint32) []byte {
		return push(uint32(n), uint32(t), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ConvInputBack implements compute.Backend.
func (b *Backend) ConvInputBack(dConvIn compute.Buffer, dConv, convDim, T int) (compute.Buffer, error) {
	t, err := asBuffer(dConvIn)
	if err != nil {
		return nil, err
	}
	ncs := dConv - 1 + T
	out, err := b.newF32Buffer(convDim, T)
	if err != nil {
		return nil, err
	}
	total := uint32(convDim * T)
	if err := b.dispatch1D("conv_input_back", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(dConv), uint32(convDim), uint32(T), uint32(ncs), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GatherHeads implements compute.Backend.
func (b *Backend) GatherHeads(convOut compute.Buffer, offset, headDim, nHead, T, convDim int) (compute.Buffer, error) {
	t, err := asBuffer(convOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(headDim, nHead, T)
	if err != nil {
		return nil, err
	}
	total := uint32(headDim * nHead * T)
	if err := b.dispatch1D("gather_heads", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(offset), uint32(headDim), uint32(nHead), uint32(T), uint32(convDim), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GatherHeadsBack implements compute.Backend.
func (b *Backend) GatherHeadsBack(dOut compute.Buffer, offset, headDim, nHead, T, convDim int) (compute.Buffer, error) {
	t, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newZeroF32Buffer(convDim, T)
	if err != nil {
		return nil, err
	}
	total := uint32(headDim * nHead * T)
	if err := b.dispatch1D("gather_heads_back", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(offset), uint32(headDim), uint32(nHead), uint32(T), uint32(convDim), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// RepeatHeads implements compute.Backend.
func (b *Backend) RepeatHeads(x compute.Buffer, headDim, nIn, nOut, T int) (compute.Buffer, error) {
	t, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(headDim, nOut, T)
	if err != nil {
		return nil, err
	}
	total := uint32(headDim * nOut * T)
	if err := b.dispatch1D("repeat_heads", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(headDim), uint32(nIn), uint32(nOut), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// RepeatHeadsBack implements compute.Backend.
func (b *Backend) RepeatHeadsBack(dOut compute.Buffer, headDim, nIn, nOut, T int) (compute.Buffer, error) {
	t, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	out, err := b.newF32Buffer(headDim, nIn, T)
	if err != nil {
		return nil, err
	}
	total := uint32(headDim * nIn * T)
	if err := b.dispatch1D("repeat_heads_back", []*buffer{t, out}, total, func(base uint32) []byte {
		return push(uint32(headDim), uint32(nIn), uint32(nOut), uint32(T), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GetRows implements compute.Backend.
func (b *Backend) GetRows(table compute.Buffer, indices []int32) (compute.Buffer, error) {
	tt, err := asBuffer(table)
	if err != nil {
		return nil, err
	}
	rowLen := tt.Ne0()
	nRows := dimOr1(tt.dims, 1)
	idxBuf, err := b.uploadInt32(indices)
	if err != nil {
		return nil, err
	}
	defer b.Free(idxBuf)
	out, err := b.newF32Buffer(rowLen, len(indices))
	if err != nil {
		return nil, err
	}
	total := uint32(rowLen * len(indices))
	if err := b.dispatch1D("get_rows", []*buffer{tt, idxBuf, out}, total, func(base uint32) []byte {
		return push(uint32(rowLen), uint32(nRows), uint32(len(indices)), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// GetRowsWeight implements compute.Backend. Quantized tables are gathered one
// row at a time by running the type's dequant shader on that row's blocks,
// writing the dequantized row into the output. This avoids materializing the
// huge embedding table as float32.
func (b *Backend) GetRowsWeight(w compute.Buffer, indices []int32) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	if wb.typ == quant.TypeF32 {
		return b.GetRows(w, indices)
	}
	in := wb.Ne0()
	nRows := dimOr1(wb.dims, 1)
	sh, ok := dequantShaders[wb.typ]
	if !ok {
		return nil, fmt.Errorf("vulkan: no dequant shader for %s", wb.typ)
	}
	blocksPerRow := in
	if sh.blockElems > 1 {
		if in%sh.blockElems != 0 {
			return nil, fmt.Errorf("vulkan: row length %d not a multiple of block %d", in, sh.blockElems)
		}
		blocksPerRow = in / sh.blockElems
	}
	out, err := b.newF32Buffer(in, len(indices))
	if err != nil {
		return nil, err
	}
	groups := [3]uint32{ceilDiv(uint32(blocksPerRow), 64), 1, 1}
	for t, idx := range indices {
		if idx < 0 || int(idx) >= nRows {
			b.Free(out)
			return nil, compute.ErrShape
		}
		pc := push(uint32(blocksPerRow), uint32(int(idx)*blocksPerRow), uint32(t*blocksPerRow), uint32(0))
		if err := b.dispatch(sh.name, []*buffer{wb, out}, pc, groups); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// RoPE implements compute.Backend.
func (b *Backend) RoPE(a compute.Buffer, positions []int32, theta float64, nDims int) (compute.Buffer, error) {
	return b.RoPEScaled(a, positions, theta, nDims, compute.RoPEScaling{})
}

// RoPEScaled implements optional scaled rope (linear or YaRN).
func (b *Backend) RoPEScaled(a compute.Buffer, positions []int32, theta float64, nDims int, sc compute.RoPEScaling) (compute.Buffer, error) {
	x, err := asBuffer(a)
	if err != nil {
		return nil, err
	}
	headDim := x.Ne0()
	nHead := dimOr1(x.dims, 1)
	nTok := dimOr1(x.dims, 2)
	if len(positions) != nTok {
		return nil, compute.ErrShape
	}
	posBuf, err := b.uploadInt32(positions)
	if err != nil {
		return nil, err
	}
	defer b.Free(posBuf)
	out, err := b.newF32Buffer(x.dims...)
	if err != nil {
		return nil, err
	}
	mode := uint32(0)
	switch sc.Mode {
	case "linear":
		mode = 1
	case "yarn":
		mode = 2
	}
	factor := sc.Factor
	if factor <= 0 {
		factor = 1
	}
	betaFast, betaSlow := sc.BetaFast, sc.BetaSlow
	if betaFast <= 0 {
		betaFast = 32
	}
	if betaSlow <= 0 {
		betaSlow = 1
	}
	// One invocation per (token, head, dim) so the non-rotary dims are copied.
	total := uint32(nTok * nHead * headDim)
	if err := b.dispatch1D("rope", []*buffer{x, posBuf, out}, total, func(base uint32) []byte {
		return push(uint32(headDim), uint32(nHead), uint32(nTok), uint32(nDims), float32(theta), base,
			mode, float32(factor), uint32(sc.OriginalContext), float32(betaFast), float32(betaSlow))
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// Attention implements compute.Backend.
func (b *Backend) Attention(q, k, v compute.Buffer, nHead, nHeadKV int, scale float32, causal bool) (compute.Buffer, error) {
	tq, err := asBuffer(q)
	if err != nil {
		return nil, err
	}
	tk, err := asBuffer(k)
	if err != nil {
		return nil, err
	}
	tv, err := asBuffer(v)
	if err != nil {
		return nil, err
	}
	headDim := tq.Ne0()
	nTok := dimOr1(tq.dims, 2)
	nKV := dimOr1(tk.dims, 2)
	// Both attention shaders assume a square (nQ == nKV) shape: they index keys
	// with the query length. A mismatch (incremental decoding) is handled by the
	// host oracle instead.
	if nKV != nTok {
		return b.attentionHost(tq, tk, tv, nHead, nHeadKV, scale, causal)
	}
	out, err := b.newF32Buffer(tq.dims...)
	if err != nil {
		return nil, err
	}
	c := uint32(0)
	if causal {
		c = 1
	}
	// The single-query-per-workgroup shader bounds its shared accumulator at
	// headDim <= 256; wider heads use the original per-element shader.
	shader := "attention"
	if headDim > 256 {
		shader = "attention_naive"
	}
	// Chunk the dispatch to stay below the per-dimension group limit: one
	// workgroup per query.
	const maxPerDispatch = 65535
	total := uint32(nHead * nTok)
	for start := uint32(0); start < total; start += maxPerDispatch {
		chunk := total - start
		if chunk > maxPerDispatch {
			chunk = maxPerDispatch
		}
		groups := [3]uint32{chunk, 1, 1}
		if err := b.dispatch(shader, []*buffer{tq, tk, tv, out}, push(uint32(headDim), uint32(nTok), uint32(nHead), uint32(nHeadKV), scale, c, start), groups); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// AllocKV allocates a device-resident KV cache buffer with logical dims
// [headDim, nKVHeads, capacity] and the storage size implied by typ.
func (b *Backend) AllocKV(headDim, nKVHeads, capacity int, typ quant.Type) (compute.Buffer, error) {
	if headDim <= 0 || nKVHeads <= 0 || capacity <= 0 {
		return nil, compute.ErrShape
	}
	if typ == quant.TypeF32 {
		size := uint64(headDim) * uint64(nKVHeads) * uint64(capacity) * 4
		buf, err := b.allocBuffer(size, vkBufferUsageStorage|vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
		if err != nil {
			return nil, err
		}
		buf.dims = []int{headDim, capacity, nKVHeads}
		buf.typ = quant.TypeF32
		return buf, nil
	}
	if !typ.IsQuantized() {
		return nil, fmt.Errorf("vulkan: KV cache type %s is not quantized", typ)
	}
	elements := int64(headDim) * int64(nKVHeads) * int64(capacity)
	size, err := typ.Size(elements)
	if err != nil {
		return nil, err
	}
	buf, err := b.allocBuffer(uint64(size), vkBufferUsageStorage|vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
	if err != nil {
		return nil, err
	}
	buf.dims = []int{headDim, capacity, nKVHeads}
	buf.typ = typ
	return buf, nil
}

// WriteKV writes already-quantized cache bytes at a byte offset. It is used to
// append K/V blocks after the host has encoded them for the selected type.
func (b *Backend) WriteKV(cache compute.Buffer, byteOffset int, data []byte) error {
	x, err := asBuffer(cache)
	if err != nil {
		return err
	}
	if byteOffset < 0 || uint64(byteOffset)+uint64(len(data)) > x.size {
		return compute.ErrShape
	}
	b.stats.BytesUploaded += uint64(len(data))
	if x.mapped != nil {
		dst := unsafe.Slice((*byte)(unsafe.Add(x.mapped, x.offset)), x.size)
		copy(dst[byteOffset:byteOffset+len(data)], data)
		return nil
	}
	staging, err := b.allocHostBuffer(uint64(len(data)), vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
	if err != nil {
		return err
	}
	copy(unsafe.Slice((*byte)(staging.mapped), len(data)), data)
	if err := b.beginBatch(); err != nil {
		b.destroyBuffer(staging)
		return err
	}
	region := bufferCopy{srcOffset: 0, dstOffset: x.offset + uint64(byteOffset), size: uint64(len(data))}
	vkCall(b.vk.CmdCopyBuffer, b.cmdBuffer, staging.buf, x.buf, 1, uintptr(unsafe.Pointer(&region)))
	barrier := memoryBarrier{
		sType:         vkStructureMemoryBarrier,
		srcAccessMask: vkAccessTransferWrite,
		dstAccessMask: vkAccessShaderRead | vkAccessShaderWrite,
	}
	vkCall(b.vk.CmdPipelineBarrier, b.cmdBuffer, vkPipelineStageTransfer, vkPipelineStageCompute, 0, 1, uintptr(unsafe.Pointer(&barrier)), 0, 0, 0, 0)
	b.Free(staging)
	return nil
}

// ReadKV reads already-encoded cache bytes at a byte offset.
func (b *Backend) ReadKV(cache compute.Buffer, byteOffset, n int) ([]byte, error) {
	x, err := asBuffer(cache)
	if err != nil {
		return nil, err
	}
	if byteOffset < 0 || n < 0 || uint64(byteOffset)+uint64(n) > x.size {
		return nil, compute.ErrShape
	}
	tmp := *x
	tmp.offset = x.offset + uint64(byteOffset)
	return b.readBytes(&tmp, n)
}

func cachedSplitPlan(nKV, nQ, nHead, nHeadKV int) (keysPerSplit, splits int, ok bool) {
	if nQ > 4 || nKV < 1024 || nHead <= 0 || nHeadKV <= 0 {
		return 0, 0, false
	}
	// Aim for enough workgroups to keep the GPU busy. The GQA decode kernel
	// merges query heads, so its natural parallelism is nHeadKV per split
	// instead of nHead*nQ per split.
	targetWorkGroups := splitTargetWorkGroups
	const maxSplits = 128
	minKeysPerSplit := splitMinKeysPerSplit
	baseGroups := nHead * nQ
	if nQ == 1 && nHead/nHeadKV == 6 {
		baseGroups = nHeadKV
	}
	splits = (targetWorkGroups + baseGroups - 1) / baseGroups
	if maxByKeys := nKV / minKeysPerSplit; splits > maxByKeys {
		splits = maxByKeys
	}
	if splits > maxSplits {
		splits = maxSplits
	}
	if splits < 2 {
		return 0, 0, false
	}
	keysPerSplit = (nKV + splits - 1) / splits
	return keysPerSplit, splits, true
}

// flashSplitPlan chooses a key-split count for the long-context FlashAttention
// prefill path. Splitting is useful when the query block grid alone does not
// keep the GPU busy, or when the per-workgroup key loop is very long.
func flashSplitPlan(nKV, nQ, nHead int) (keysPerSplit, splits int, ok bool) {
	if nKV < 2048 || nQ <= 0 || nHead <= 0 {
		return 0, 0, false
	}
	blocks := (nQ + 15) / 16
	baseGroups := blocks * nHead
	target := envInt("QWEN38_FLASH_SPLIT_TARGET", 1024)
	minKeys := envInt("QWEN38_FLASH_SPLIT_MIN_KEYS", 2048)
	splits = (target + baseGroups - 1) / baseGroups
	if maxByKeys := nKV / minKeys; splits > maxByKeys {
		splits = maxByKeys
	}
	const maxSplits = 8
	if splits > maxSplits {
		splits = maxSplits
	}
	// Bound the partial buffer to roughly 256 MiB; reduce splits if needed.
	const partialBudget = 256 << 20
	for splits > 1 && nHead*nQ*splits*(256+2)*4 > partialBudget {
		splits--
	}
	if splits < 2 {
		return 0, 0, false
	}
	keysPerSplit = (nKV + splits - 1) / splits
	return keysPerSplit, splits, true
}

// AppendKV quantizes a K/V chunk and writes it into a Q4_K or Q8_0 cache.
// headDim must be 256; pos is the absolute start token.
func (b *Backend) AppendKV(k, v, kcache, vcache compute.Buffer, pos int) error {
	kb, err := asBuffer(k)
	if err != nil {
		return err
	}
	vb, err := asBuffer(v)
	if err != nil {
		return err
	}
	kc, err := asBuffer(kcache)
	if err != nil {
		return err
	}
	vc, err := asBuffer(vcache)
	if err != nil {
		return err
	}
	hd := kb.Ne0()
	capacity := dimOr1(kc.dims, 1)
	nKV := dimOr1(kc.dims, 2)
	T := dimOr1(kb.dims, 2)
	if hd != 256 || nKV <= 0 || capacity <= 0 || T <= 0 || pos < 0 || kc.typ != vc.typ {
		return compute.ErrShape
	}
	var shader string
	var blockBytes int
	switch kc.typ {
	case quant.TypeQ4_K:
		shader, blockBytes = "kv_append_q4k", 144
	case quant.TypeQ8_0:
		shader, blockBytes = "kv_append_q8_0", 272
	default:
		return fmt.Errorf("vulkan: no KV append shader for %s", kc.typ)
	}
	need := uint64((nKV-1)*capacity+pos+T) * uint64(blockBytes)
	if need > kc.size || need > vc.size {
		return compute.ErrShape
	}
	total := uint32(T * nKV)
	const maxPerDispatch = 65535
	for start := uint32(0); start < total; start += maxPerDispatch {
		chunk := total - start
		if chunk > maxPerDispatch {
			chunk = maxPerDispatch
		}
		pc := push(uint32(hd), uint32(capacity), uint32(nKV), uint32(T), uint32(pos), start)
		if err := b.dispatch(shader, []*buffer{kb, vb, kc, vc}, pc, [3]uint32{chunk, 1, 1}); err != nil {
			return err
		}
	}
	return nil
}

// ReadRaw copies n bytes from a buffer to the host. It is used by tests and
// diagnostics for quantized buffers, whose logical element count is not their
// byte size.
func (b *Backend) ReadRaw(buf compute.Buffer, n int) ([]byte, error) {
	x, err := asBuffer(buf)
	if err != nil {
		return nil, err
	}
	if n < 0 || uint64(n) > x.size {
		return nil, compute.ErrShape
	}
	return b.readBytes(x, n)
}

// AttentionCached reads a Q4_K or Q8_0 KV cache directly. q has dims
// [headDim, nHead, nQ]; the cache has [headDim, nHeadKV, nKV]. The query block
// starts at absolute position nKV-nQ.
func (b *Backend) AttentionCached(q, kcache, vcache compute.Buffer, nHead, nHeadKV, nKV int, scale float32) (compute.Buffer, error) {
	qb, err := asBuffer(q)
	if err != nil {
		return nil, err
	}
	kb, err := asBuffer(kcache)
	if err != nil {
		return nil, err
	}
	vb, err := asBuffer(vcache)
	if err != nil {
		return nil, err
	}
	hd := qb.Ne0()
	nQ := dimOr1(qb.dims, 2)
	if nQ <= 0 || nKV < nQ || nHead <= 0 || nHeadKV <= 0 || nHead%nHeadKV != 0 {
		return nil, compute.ErrShape
	}
	if hd > 256 {
		return nil, fmt.Errorf("vulkan: cached attention headDim %d > 256", hd)
	}
	var shader, flashShader string
	switch kb.typ {
	case quant.TypeQ4_K:
		if hd%256 != 0 {
			return nil, fmt.Errorf("vulkan: q4_K cached attention requires headDim %% 256, got %d", hd)
		}
		shader = "attention_cached_q4k"
		flashShader = "attention_flash_q4k"
	case quant.TypeQ8_0:
		if hd%32 != 0 {
			return nil, fmt.Errorf("vulkan: q8_0 cached attention requires headDim %% 32, got %d", hd)
		}
		shader = "attention_cached_q8_0"
		flashShader = "attention_flash_q8_0"
	default:
		return nil, fmt.Errorf("vulkan: no cached attention shader for %s", kb.typ)
	}
	capacity := dimOr1(kb.dims, 1)
	if capacity < nKV || dimOr1(kb.dims, 2) != nHeadKV {
		return nil, compute.ErrShape
	}
	qStart := uint32(nKV - nQ)
	const maxPerDispatch = 65535
	total := nHead * nQ

	// Prefill uses tiled FlashAttention: one workgroup handles a block of
	// queries, stages K/V tiles in shared memory, and keeps the online softmax
	// state in shared registers.
	const flashQueries = 16
	if nQ > 4 {
		blocks := (nQ + flashQueries - 1) / flashQueries
		if blocks <= maxPerDispatch && nHead <= maxPerDispatch {
			if b.flashAttention && hd == 256 {
				if keysPerSplit, splits, ok := flashSplitPlan(nKV, nQ, nHead); ok {
					part, err := b.newF32Buffer(total*splits*(hd+2), 1)
					if err != nil {
						return nil, err
					}
					p := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
						uint32(nKV), uint32(capacity), qStart, scale, uint32(splits), uint32(keysPerSplit))
					if err := b.dispatch(flashShader+"_split", []*buffer{qb, kb, vb, part}, p,
						[3]uint32{uint32(blocks), uint32(nHead), uint32(splits)}); err != nil {
						b.Free(part)
						return nil, err
					}
					out, err := b.newF32Buffer(qb.dims...)
					if err != nil {
						b.Free(part)
						return nil, err
					}
					utotal := uint32(total)
					for start := uint32(0); start < utotal; start += maxPerDispatch {
						chunk := utotal - start
						if chunk > maxPerDispatch {
							chunk = maxPerDispatch
						}
						p2 := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
							uint32(nKV), uint32(splits), start)
						if err := b.dispatch("attention_cached_reduce", []*buffer{part, out}, p2,
							[3]uint32{chunk, 1, 1}); err != nil {
							b.Free(part)
							b.Free(out)
							return nil, err
						}
					}
					b.Free(part)
					return out, nil
				}
				out, err := b.newF32Buffer(qb.dims...)
				if err != nil {
					return nil, err
				}
				p := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
					uint32(nKV), uint32(capacity), qStart, scale)
				if err := b.dispatch(flashShader, []*buffer{qb, kb, vb, out}, p,
					[3]uint32{uint32(blocks), uint32(nHead), 1}); err != nil {
					b.Free(out)
					return nil, err
				}
				return out, nil
			}
			selected := shader + "_block"
			out, err := b.newF32Buffer(qb.dims...)
			if err != nil {
				return nil, err
			}
			p := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
				uint32(nKV), uint32(capacity), qStart, scale)
			if err := b.dispatch(selected, []*buffer{qb, kb, vb, out}, p,
				[3]uint32{uint32(blocks), uint32(nHead), 1}); err != nil {
				b.Free(out)
				return nil, err
			}
			return out, nil
		}
	}

	if keysPerSplit, splits, ok := cachedSplitPlan(nKV, nQ, nHead, nHeadKV); ok {
		stage1 := shader + "_split"
		groups := [3]uint32{uint32(total), uint32(splits), 1}
		if nQ == 1 {
			if group := nHead / nHeadKV; group == 6 {
				switch kb.typ {
				case quant.TypeQ4_K:
					stage1 = "attention_decode_gqa_q4k"
					groups = [3]uint32{uint32(splits), uint32(nHeadKV), 1}
				case quant.TypeQ8_0:
					stage1 = "attention_decode_gqa_q8_0"
					groups = [3]uint32{uint32(splits), uint32(nHeadKV), 1}
				}
			}
		}
		part, err := b.newF32Buffer(total*splits*(hd+2), 1)
		if err != nil {
			return nil, err
		}
		p1 := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
			uint32(nKV), uint32(capacity), qStart, scale, uint32(splits), uint32(keysPerSplit))
		if err := b.dispatch(stage1, []*buffer{qb, kb, vb, b.dummy, part}, p1, groups); err != nil {
			b.Free(part)
			return nil, err
		}
		out, err := b.newF32Buffer(qb.dims...)
		if err != nil {
			b.Free(part)
			return nil, err
		}
		utotal := uint32(total)
		for start := uint32(0); start < utotal; start += maxPerDispatch {
			chunk := utotal - start
			if chunk > maxPerDispatch {
				chunk = maxPerDispatch
			}
			p2 := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
				uint32(nKV), uint32(splits), start)
			if err := b.dispatch("attention_cached_reduce", []*buffer{part, out}, p2,
				[3]uint32{chunk, 1, 1}); err != nil {
				b.Free(part)
				b.Free(out)
				return nil, err
			}
		}
		b.Free(part)
		return out, nil
	}

	out, err := b.newF32Buffer(qb.dims...)
	if err != nil {
		return nil, err
	}
	utotal := uint32(total)
	for start := uint32(0); start < utotal; start += maxPerDispatch {
		chunk := utotal - start
		if chunk > maxPerDispatch {
			chunk = maxPerDispatch
		}
		p := push(uint32(hd), uint32(nQ), uint32(nHead), uint32(nHeadKV),
			uint32(nKV), uint32(capacity), qStart, scale, start)
		if err := b.dispatch(shader, []*buffer{qb, kb, vb, out}, p, [3]uint32{chunk, 1, 1}); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// attentionHost is the fallback for attention shapes the shaders do not cover:
// a non-square query/key length (incremental decoding). It runs the CPU oracle
// on downloaded buffers and re-uploads the result.
func (b *Backend) attentionHost(q, k, v *buffer, nHead, nHeadKV int, scale float32, causal bool) (compute.Buffer, error) {
	dq, err := b.Download(q)
	if err != nil {
		return nil, err
	}
	dk, err := b.Download(k)
	if err != nil {
		return nil, err
	}
	dv, err := b.Download(v)
	if err != nil {
		return nil, err
	}
	out, err := compute.Attention(dq, dk, dv, nHead, nHeadKV, scale, causal)
	if err != nil {
		return nil, err
	}
	return b.Upload(out)
}

// AttentionBackward implements compute.Backend with the two-pass atomic-free
// attention backward (attn_back_dq, then attn_back_dkv).
func (b *Backend) AttentionBackward(q, k, v, dOut compute.Buffer, nHead, nHeadKV int, scale float32, causal bool) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	qb, err := asBuffer(q)
	if err != nil {
		return nil, nil, nil, err
	}
	kb, err := asBuffer(k)
	if err != nil {
		return nil, nil, nil, err
	}
	vb, err := asBuffer(v)
	if err != nil {
		return nil, nil, nil, err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return nil, nil, nil, err
	}
	hd := qb.Ne0()
	nQ := dimOr1(qb.dims, 2)
	nKV := dimOr1(kb.dims, 2)
	if nHeadKV <= 0 || nHead%nHeadKV != 0 {
		return nil, nil, nil, compute.ErrShape
	}
	stats, err := b.newF32Buffer(3 * nHead * nQ)
	if err != nil {
		return nil, nil, nil, err
	}
	defer b.Free(stats)
	dQ, err := b.newF32Buffer(hd, nHead, nQ)
	if err != nil {
		return nil, nil, nil, err
	}
	dK, err := b.newF32Buffer(hd, nHeadKV, nKV)
	if err != nil {
		b.Free(dQ)
		return nil, nil, nil, err
	}
	dV, err := b.newF32Buffer(hd, nHeadKV, nKV)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		return nil, nil, nil, err
	}
	c := uint32(0)
	if causal {
		c = 1
	}
	// The tiled shaders (one workgroup per query / per key) are used when the
	// key count fits one online-softmax tile and headDim fits their shared
	// accumulators. They compute each q.k / dOut.v once and share the p/ds
	// intermediates, instead of the naive shaders' repeated recomputation.
	maxJ := nKV
	if causal && nQ == nKV {
		maxJ = nQ
	}
	freeOut := func() {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
	}
	if hd <= 256 && maxJ <= 1024 {
		// p and ds, laid out [key][query] for the dK/dV pass.
		pds, err := b.newF32Buffer(2 * nKV * nHead * nQ)
		if err != nil {
			freeOut()
			return nil, nil, nil, err
		}
		defer b.Free(pds)
		const maxPerDispatch = 65535
		total := uint32(nHead * nQ)
		for start := uint32(0); start < total; start += maxPerDispatch {
			chunk := total - start
			if chunk > maxPerDispatch {
				chunk = maxPerDispatch
			}
			pc := push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), c, scale, start)
			if err := b.dispatch("attn_back_dq_tile", []*buffer{qb, kb, vb, db, stats, dQ, pds}, pc, [3]uint32{chunk, 1, 1}); err != nil {
				freeOut()
				return nil, nil, nil, err
			}
		}
		pcKV := push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), c, scale)
		if err := b.dispatch("attn_back_dkv_tile", []*buffer{qb, nil, nil, db, pds, dK, dV}, pcKV, [3]uint32{uint32(nHeadKV * nKV), 1, 1}); err != nil {
			freeOut()
			return nil, nil, nil, err
		}
		return dQ, dK, dV, nil
	}
	if err := b.dispatch1DUnit("attn_back_dq", []*buffer{qb, kb, vb, db, stats, dQ}, uint32(nHead*nQ), func(base uint32) []byte {
		return push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), c, scale, base)
	}); err != nil {
		freeOut()
		return nil, nil, nil, err
	}
	if err := b.dispatch1DUnit("attn_back_dkv", []*buffer{qb, kb, vb, db, stats, dK, dV}, uint32(nHeadKV*nKV), func(base uint32) []byte {
		return push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), c, scale, base)
	}); err != nil {
		freeOut()
		return nil, nil, nil, err
	}
	return dQ, dK, dV, nil
}

// AttentionChunk implements compute.Qwen4ChunkAttnBackend with the online
// softmax shader; wider heads fall back to the host oracle.
func (b *Backend) AttentionChunk(q, k, v compute.Buffer, nHead, nHeadKV int, scale float32) (compute.Buffer, error) {
	qb, err := asBuffer(q)
	if err != nil {
		return nil, err
	}
	kb, err := asBuffer(k)
	if err != nil {
		return nil, err
	}
	vb, err := asBuffer(v)
	if err != nil {
		return nil, err
	}
	hd := qb.Ne0()
	nQ := dimOr1(qb.dims, 2)
	nKV := dimOr1(kb.dims, 2)
	if nHeadKV <= 0 || nHead%nHeadKV != 0 || nQ <= 0 || nQ > nKV {
		return nil, compute.ErrShape
	}
	if hd > 256 {
		if kb.typ != quant.TypeF32 {
			return nil, fmt.Errorf("vulkan: quantized chunk attention needs headDim <= 256, got %d", hd)
		}
		return b.attentionHost(qb, kb, vb, nHead, nHeadKV, scale, true)
	}
	shader := "attention_chunk"
	if kb.typ == quant.TypeQ8_0 {
		if vb.typ != quant.TypeQ8_0 || hd%64 != 0 {
			return nil, fmt.Errorf("vulkan: q8_0 chunk attention needs headDim %% 64 and matching caches")
		}
		per := uint64((hd / 32) * 34)
		if uint64(nKV)*uint64(nHeadKV)*per > kb.size || uint64(nKV)*uint64(nHeadKV)*per > vb.size {
			return nil, compute.ErrShape
		}
		shader = "attention_chunk_q8_0"
	} else if kb.typ != quant.TypeF32 {
		return nil, fmt.Errorf("vulkan: no chunk attention shader for %s", kb.typ)
	}
	out, err := b.newF32Buffer(hd, nHead, nQ)
	if err != nil {
		return nil, err
	}
	const maxPerDispatch = 65535
	total := uint32(nHead * nQ)
	for start := uint32(0); start < total; start += maxPerDispatch {
		n := total - start
		if n > maxPerDispatch {
			n = maxPerDispatch
		}
		pc := push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), scale, uint32(1), start)
		if err := b.dispatch(shader, []*buffer{qb, kb, vb, out}, pc, [3]uint32{n, 1, 1}); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// AttentionBackwardChunk implements compute.Qwen4ChunkAttnBackend. Queries are
// the last nQ positions of the KV cache, so dK/dV are only materialised for
// the chunk and prefix gradients are truncated.
func (b *Backend) AttentionBackwardChunk(q, k, v, dOut compute.Buffer, nHead, nHeadKV int, scale float32) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	qb, err := asBuffer(q)
	if err != nil {
		return nil, nil, nil, err
	}
	kb, err := asBuffer(k)
	if err != nil {
		return nil, nil, nil, err
	}
	vb, err := asBuffer(v)
	if err != nil {
		return nil, nil, nil, err
	}
	db, err := asBuffer(dOut)
	if err != nil {
		return nil, nil, nil, err
	}
	hd := qb.Ne0()
	nQ := dimOr1(qb.dims, 2)
	nKV := dimOr1(kb.dims, 2)
	if nHeadKV <= 0 || nHead%nHeadKV != 0 || nQ <= 0 || nQ > nKV {
		return nil, nil, nil, compute.ErrShape
	}
	if hd > 256 {
		if kb.typ != quant.TypeF32 {
			return nil, nil, nil, fmt.Errorf("vulkan: quantized chunk attention needs headDim <= 256, got %d", hd)
		}
		// Shared accumulators are bounded at 256; fall back to the full pass
		// and keep the chunk columns.
		dQ, dKFull, dVFull, err := b.AttentionBackward(q, k, v, dOut, nHead, nHeadKV, scale, true)
		if err != nil {
			return nil, nil, nil, err
		}
		idx := make([]int32, nQ)
		for i := range idx {
			idx[i] = int32(nKV - nQ + i)
		}
		slice := func(full compute.Buffer) (compute.Buffer, error) {
			view, err := b.Reshape(full, []int{hd * nHeadKV, nKV})
			if err != nil {
				return nil, err
			}
			got, err := b.GetRows(view, idx)
			if err != nil {
				return nil, err
			}
			b.Free(full)
			return b.Reshape(got, []int{hd, nHeadKV, nQ})
		}
		dK, err := slice(dKFull)
		if err != nil {
			b.Free(dQ)
			b.Free(dVFull)
			return nil, nil, nil, err
		}
		dV, err := slice(dVFull)
		if err != nil {
			b.Free(dQ)
			b.Free(dK)
			return nil, nil, nil, err
		}
		return dQ, dK, dV, nil
	}
	stats, err := b.newF32Buffer(3 * nHead * nQ)
	if err != nil {
		return nil, nil, nil, err
	}
	defer b.Free(stats)
	dQ, err := b.newF32Buffer(hd, nHead, nQ)
	if err != nil {
		return nil, nil, nil, err
	}
	dK, err := b.newF32Buffer(hd, nHeadKV, nQ)
	if err != nil {
		b.Free(dQ)
		return nil, nil, nil, err
	}
	dV, err := b.newF32Buffer(hd, nHeadKV, nQ)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		return nil, nil, nil, err
	}
	dqShader := "attn_back_dq"
	dkvShader := "attn_back_dkv_chunk"
	if kb.typ == quant.TypeQ8_0 {
		if vb.typ != quant.TypeQ8_0 || hd%64 != 0 {
			b.Free(dQ)
			b.Free(dK)
			b.Free(dV)
			return nil, nil, nil, fmt.Errorf("vulkan: q8_0 chunk backward needs headDim %% 64 and matching caches")
		}
		per := uint64((hd / 32) * 34)
		if uint64(nKV)*uint64(nHeadKV)*per > kb.size || uint64(nKV)*uint64(nHeadKV)*per > vb.size {
			b.Free(dQ)
			b.Free(dK)
			b.Free(dV)
			return nil, nil, nil, compute.ErrShape
		}
		dqShader = "attn_back_dq_q8_0"
		dkvShader = "attn_back_dkv_chunk_q8_0"
	} else if kb.typ != quant.TypeF32 {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		return nil, nil, nil, fmt.Errorf("vulkan: no chunk attention backward shader for %s", kb.typ)
	}
	if err := b.dispatch1DUnit(dqShader, []*buffer{qb, kb, vb, db, stats, dQ}, uint32(nHead*nQ), func(base uint32) []byte {
		return push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), uint32(1), scale, base)
	}); err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		return nil, nil, nil, err
	}
	if err := b.dispatch1DUnit(dkvShader, []*buffer{qb, kb, vb, db, stats, dK, dV}, uint32(nHeadKV*nQ), func(base uint32) []byte {
		return push(uint32(hd), uint32(nQ), uint32(nKV), uint32(nHead), uint32(nHeadKV), uint32(1), scale, uint32(nKV-nQ), uint32(nQ), base)
	}); err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		return nil, nil, nil, err
	}
	return dQ, dK, dV, nil
}

// SSMConv implements compute.Backend with the causal conv1d shader. Only
// single-sequence inputs are supported on device; others fall back to the host.
func (b *Backend) SSMConv(sx, c compute.Buffer) (compute.Buffer, error) {
	s, err := asBuffer(sx)
	if err != nil {
		return nil, err
	}
	cc, err := asBuffer(c)
	if err != nil {
		return nil, err
	}
	if dimOr1(s.dims, 2) != 1 {
		return b.ssmConvHost(sx, c)
	}
	dConv := cc.Ne0()
	dInner := dimOr1(cc.dims, 1)
	ncs := s.Ne0()
	nT := ncs - dConv + 1
	if nT < 0 || dimOr1(s.dims, 1) != dInner {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(dInner, nT, 1)
	if err != nil {
		return nil, err
	}
	total := uint32(dInner * nT)
	if err := b.dispatch1D("ssm_conv", []*buffer{s, cc, out}, total, func(base uint32) []byte {
		return push(uint32(dConv), uint32(dInner), uint32(ncs), uint32(nT), base)
	}); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// ESSMConvHost is the multi-sequence host fallback.
func (b *Backend) ssmConvHost(sx, c compute.Buffer) (compute.Buffer, error) {
	ts, err := b.Download(sx)
	if err != nil {
		return nil, err
	}
	tc, err := b.Download(c)
	if err != nil {
		return nil, err
	}
	out, err := compute.SSMConv(ts, tc)
	if err != nil {
		return nil, err
	}
	return b.Upload(out)
}

// SSMConvBack implements compute.Backend with two atomic-free dispatches
// (one per gradient). Single-sequence only.
func (b *Backend) SSMConvBack(sx, c, dOut compute.Buffer) (compute.Buffer, compute.Buffer, error) {
	s, err := asBuffer(sx)
	if err != nil {
		return nil, nil, err
	}
	cc, err := asBuffer(c)
	if err != nil {
		return nil, nil, err
	}
	d, err := asBuffer(dOut)
	if err != nil {
		return nil, nil, err
	}
	if dimOr1(s.dims, 2) != 1 {
		return nil, nil, fmt.Errorf("vulkan: SSMConvBack supports a single sequence")
	}
	dConv := cc.Ne0()
	dInner := dimOr1(cc.dims, 1)
	ncs := s.Ne0()
	nT := ncs - dConv + 1
	if nT < 0 || dimOr1(s.dims, 1) != dInner {
		return nil, nil, compute.ErrShape
	}
	dSx, err := b.newF32Buffer(ncs, dInner, 1)
	if err != nil {
		return nil, nil, err
	}
	dC, err := b.newF32Buffer(dConv, dInner)
	if err != nil {
		b.Free(dSx)
		return nil, nil, err
	}
	pc := push(uint32(dConv), uint32(dInner), uint32(ncs), uint32(nT))
	if err := b.dispatch1D("ssm_conv_back_sx", []*buffer{cc, d, dSx}, uint32(dInner*ncs), func(base uint32) []byte {
		return push(uint32(dConv), uint32(dInner), uint32(ncs), uint32(nT), base)
	}); err != nil {
		b.Free(dSx)
		b.Free(dC)
		return nil, nil, err
	}
	gc := ceilDiv(uint32(dInner*dConv), 64)
	if err := b.dispatch("ssm_conv_back_c", []*buffer{s, d, dC}, pc, [3]uint32{gc, 1, 1}); err != nil {
		b.Free(dSx)
		b.Free(dC)
		return nil, nil, err
	}
	return dSx, dC, nil
}

// GatedDeltaNet implements compute.Backend with the fused recurrence shader.
// Inputs with S_v > 256 fall back to the host.
func (b *Backend) GatedDeltaNet(q, k, v, g, beta, state compute.Buffer) (compute.Buffer, compute.Buffer, error) {
	tq, err := asBuffer(q)
	if err != nil {
		return nil, nil, err
	}
	tk, err := asBuffer(k)
	if err != nil {
		return nil, nil, err
	}
	tv, err := asBuffer(v)
	if err != nil {
		return nil, nil, err
	}
	tg, err := asBuffer(g)
	if err != nil {
		return nil, nil, err
	}
	tb, err := asBuffer(beta)
	if err != nil {
		return nil, nil, err
	}
	ts, err := asBuffer(state)
	if err != nil {
		return nil, nil, err
	}
	sv := tq.Ne0()
	h := dimOr1(tq.dims, 1)
	nTok := dimOr1(tq.dims, 2)
	gstride := tg.Ne0()
	if sv > 256 || tv.Ne0() != sv || ts.Ne0() != sv {
		return b.gatedDeltaNetHost(q, k, v, g, beta, state)
	}
	kda := uint32(0)
	if gstride == sv {
		kda = 1
	} else if gstride != 1 {
		return nil, nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(sv, h, nTok)
	if err != nil {
		return nil, nil, err
	}
	ns, err := b.newF32Buffer(sv, sv, h)
	if err != nil {
		b.Free(out)
		return nil, nil, err
	}
	scale := float32(1 / math.Sqrt(float64(sv)))
	groups := [3]uint32{ceilDiv(uint32(h*sv), 128), 1, 1}
	if err := b.dispatch("gated_delta_net", []*buffer{tq, tk, tv, tg, tb, ts, out, ns},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(gstride), scale, kda, uint32(h)), groups); err != nil {
		b.Free(out)
		b.Free(ns)
		return nil, nil, err
	}
	return out, ns, nil
}

// GatedDeltaNetQK is the GQA form used by inference: q/k carry nK distinct
// heads and are broadcast to the nV value heads inside the shader, avoiding two
// repeat_heads dispatches and the 3x q/k materialization.
func (b *Backend) GatedDeltaNetQK(q, k, v, g, beta, state compute.Buffer, nK int) (compute.Buffer, compute.Buffer, error) {
	tq, err := asBuffer(q)
	if err != nil {
		return nil, nil, err
	}
	tk, err := asBuffer(k)
	if err != nil {
		return nil, nil, err
	}
	tv, err := asBuffer(v)
	if err != nil {
		return nil, nil, err
	}
	tg, err := asBuffer(g)
	if err != nil {
		return nil, nil, err
	}
	tb, err := asBuffer(beta)
	if err != nil {
		return nil, nil, err
	}
	ts, err := asBuffer(state)
	if err != nil {
		return nil, nil, err
	}
	sv := tq.Ne0()
	nTok := dimOr1(tq.dims, 2)
	h := dimOr1(tv.dims, 1)
	gstride := tg.Ne0()
	if nK <= 0 || h%nK != 0 || dimOr1(tq.dims, 1) != nK || dimOr1(tk.dims, 1) != nK ||
		tk.Ne0() != sv || tv.Ne0() != sv || ts.Ne0() != sv || sv > 256 {
		return nil, nil, compute.ErrShape
	}
	kda := uint32(0)
	if gstride == sv {
		kda = 1
	} else if gstride != 1 {
		return nil, nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(sv, h, nTok)
	if err != nil {
		return nil, nil, err
	}
	ns, err := b.newF32Buffer(sv, sv, h)
	if err != nil {
		b.Free(out)
		return nil, nil, err
	}
	scale := float32(1 / math.Sqrt(float64(sv)))
	groups := [3]uint32{ceilDiv(uint32(h*sv), 128), 1, 1}
	if err := b.dispatch("gated_delta_net", []*buffer{tq, tk, tv, tg, tb, ts, out, ns},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(gstride), scale, kda, uint32(nK)), groups); err != nil {
		b.Free(out)
		b.Free(ns)
		return nil, nil, err
	}
	return out, ns, nil
}

// newZeroF32Buffer allocates a float32 buffer and zeroes it (for atomic
// accumulation targets).
func (b *Backend) newZeroF32Buffer(dims ...int) (*buffer, error) {
	buf, err := b.newF32Buffer(dims...)
	if err != nil {
		return nil, err
	}
	if err := b.writeBytes(buf, make([]byte, buf.size)); err != nil {
		b.Free(buf)
		return nil, err
	}
	return buf, nil
}

// GatedDeltaNetBackward implements compute.Backend with the atomic kernel
// (VK_EXT_shader_atomic_float). It requires Float32Atomics support.
func (b *Backend) GatedDeltaNetBackward(q, k, v, g, beta, state, dOut, dNewState compute.Buffer) (compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, error) {
	tq, err := asBuffer(q)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tk, err := asBuffer(k)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tv, err := asBuffer(v)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tg, err := asBuffer(g)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tb, err := asBuffer(beta)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	ts, err := asBuffer(state)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	td, err := asBuffer(dOut)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tn, err := asBuffer(dNewState)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	if !b.caps.Float32Atomics {
		return nil, nil, nil, nil, nil, nil, fmt.Errorf("vulkan: GatedDeltaNetBackward needs VK_EXT_shader_atomic_float")
	}
	sv := tq.Ne0()
	h := dimOr1(tq.dims, 1)
	nTok := dimOr1(tq.dims, 2)
	gstride := tg.Ne0()
	if sv > 256 || tv.Ne0() != sv || ts.Ne0() != sv {
		return nil, nil, nil, nil, nil, nil, fmt.Errorf("vulkan: GatedDeltaNetBackward unsupported shape (sv=%d)", sv)
	}
	kda := uint32(0)
	if gstride == sv {
		kda = 1
	} else if gstride != 1 {
		return nil, nil, nil, nil, nil, nil, compute.ErrShape
	}
	// The atomic kernel recomputes per-row states into a global scratch buffer
	// (O(h*S_v^2*nTok)). Bound it so very long sequences fall back to the host
	// rather than overrunning device memory or stalling the driver.
	if uint64(h)*uint64(sv)*uint64(nTok+1)*uint64(sv) > 128*1024*1024 {
		return nil, nil, nil, nil, nil, nil, fmt.Errorf("vulkan: GatedDeltaNetBackward scratch too large; use the host path")
	}
	scale := float32(1 / math.Sqrt(float64(sv)))

	scratch, err := b.newF32Buffer(h * sv * (nTok + 1) * sv)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	defer b.Free(scratch)
	dQ, err := b.newZeroF32Buffer(tq.dims...)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	dK, err := b.newZeroF32Buffer(tk.dims...)
	if err != nil {
		b.Free(dQ)
		return nil, nil, nil, nil, nil, nil, err
	}
	dV, err := b.newF32Buffer(tv.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		return nil, nil, nil, nil, nil, nil, err
	}
	dG, err := b.newZeroF32Buffer(tg.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		return nil, nil, nil, nil, nil, nil, err
	}
	dBeta, err := b.newZeroF32Buffer(tb.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		return nil, nil, nil, nil, nil, nil, err
	}
	dState, err := b.newF32Buffer(ts.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		b.Free(dBeta)
		return nil, nil, nil, nil, nil, nil, err
	}
	pc := push(uint32(sv), uint32(h), uint32(nTok), uint32(gstride), scale, kda)
	bindings := []*buffer{tq, tk, tv, tg, tb, ts, td, tn, scratch, dQ, dK, dV, dG, dBeta, dState}
	if err := b.dispatch("gdn_back", bindings, pc, [3]uint32{uint32(h * sv), 1, 1}); err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		b.Free(dBeta)
		b.Free(dState)
		return nil, nil, nil, nil, nil, nil, err
	}
	return dQ, dK, dV, dG, dBeta, dState, nil
}

// GDNChunkLayout is the packed float32 scratch layout shared by the chunked
// GatedDeltaNet kernels (see shaders/gdn_chunk_cumsum.comp). Offsets are in
// elements. It is exported for the parity test.
type GDNChunkLayout struct {
	SV, H, NT, C, NC                   int
	Gc, A, Bt, Delta, Bnd              int
	Zsol, ScEnd, DA, DBt, DBeta, Total int
}

// GDNChunkOffsets returns the scratch layout for a call.
func GDNChunkOffsets(sv, h, nTok, c int) GDNChunkLayout {
	if c < 1 {
		c = 1
	}
	nc := (nTok + c - 1) / c
	cc := h * nc * c * c
	l := GDNChunkLayout{SV: sv, H: h, NT: nTok, C: c, NC: nc}
	l.Gc = 0
	l.A = l.Gc + h*nc*c*sv
	l.Bt = l.A + cc
	l.Delta = l.Bt + cc
	l.Bnd = l.Delta + h*nc*c*sv
	l.Zsol = l.Bnd + h*(nc+1)*sv*sv
	l.ScEnd = l.Zsol + h*nc*c*sv
	l.DA = l.ScEnd + h*nc*sv*sv
	l.DBt = l.DA + cc
	l.DBeta = l.DBt + cc
	l.Total = l.DBeta + h*nTok
	return l
}

// GatedDeltaNetChunkedForwardAux runs the chunked forward passes (cumsum, A/Bt,
// boundary/delta solve) without the backward and returns the packed scratch. It
// exists so tests can validate the device intermediates against a Go reference.
func (b *Backend) GatedDeltaNetChunkedForwardAux(q, k, v, g, beta, state compute.Buffer, chunk int) (compute.Buffer, GDNChunkLayout, error) {
	var zero GDNChunkLayout
	tq, err := asBuffer(q)
	if err != nil {
		return nil, zero, err
	}
	tk, _ := asBuffer(k)
	tv, _ := asBuffer(v)
	tg, _ := asBuffer(g)
	tb, _ := asBuffer(beta)
	ts, _ := asBuffer(state)
	sv := tq.Ne0()
	h := dimOr1(tq.dims, 1)
	nTok := dimOr1(tq.dims, 2)
	gstride := tg.Ne0()
	kda := uint32(0)
	if gstride == sv {
		kda = 1
	} else if gstride != 1 {
		return nil, zero, compute.ErrShape
	}
	L := GDNChunkOffsets(sv, h, nTok, chunk)
	if sv > 128 || L.C > 64 || nTok == 0 {
		return nil, zero, fmt.Errorf("vulkan: GatedDeltaNetChunkedForwardAux unsupported shape")
	}
	work, err := b.newZeroF32Buffer(L.Total)
	if err != nil {
		return nil, zero, err
	}
	hhNC := uint32(h * L.NC)
	hhSV := uint32(h * sv)
	g3 := func(n uint32) [3]uint32 { return [3]uint32{n, 1, 1} }
	if err := b.dispatch("gdn_chunk_cumsum", []*buffer{tg, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(L.C), uint32(L.NC), uint32(gstride), kda), g3(hhNC)); err != nil {
		b.Free(work)
		return nil, zero, err
	}
	if err := b.dispatch("gdn_chunk_ab", []*buffer{tk, tq, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(L.C), uint32(L.NC)), g3(hhNC)); err != nil {
		b.Free(work)
		return nil, zero, err
	}
	if err := b.dispatch("gdn_chunk_fwd", []*buffer{tk, tv, tb, ts, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(L.C), uint32(L.NC)), g3(ceilDiv(hhSV, 128))); err != nil {
		b.Free(work)
		return nil, zero, err
	}
	return work, L, nil
}

// GatedDeltaNetChunkedBackward computes the GatedDeltaNet gradients with the
// matrix-based (FLA-style) chunked algorithm instead of the naive atomic kernel.
// It removes the naive kernel's scratch cap (real sequence lengths) and the
// O(T*S_v^2) cross-row atomics: within a chunk the solve/scan is row-independent
// and the cross-row reductions are the small C x C matrices dA/dBt. It falls
// back to GatedDeltaNetBackward for shapes or devices the shaders do not cover.
func (b *Backend) GatedDeltaNetChunkedBackward(q, k, v, g, beta, state, dOut, dNewState compute.Buffer, chunk int) (compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, compute.Buffer, error) {
	tq, err := asBuffer(q)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	tk, _ := asBuffer(k)
	tv, _ := asBuffer(v)
	tg, _ := asBuffer(g)
	tb, _ := asBuffer(beta)
	ts, _ := asBuffer(state)
	td, _ := asBuffer(dOut)
	tn, _ := asBuffer(dNewState)
	sv := tq.Ne0()
	h := dimOr1(tq.dims, 1)
	nTok := dimOr1(tq.dims, 2)
	gstride := tg.Ne0()
	kda := uint32(0)
	if gstride == sv {
		kda = 1
	} else if gstride != 1 {
		return nil, nil, nil, nil, nil, nil, compute.ErrShape
	}
	if sv > 128 || chunk > 64 || !b.caps.Float32Atomics || nTok == 0 {
		return b.GatedDeltaNetBackward(q, k, v, g, beta, state, dOut, dNewState)
	}
	C := chunk
	if C < 1 {
		C = 1
	}
	NC := (nTok + C - 1) / C
	scale := float32(1 / math.Sqrt(float64(sv)))

	// Packed per-call scratch (see shaders/gdn_chunk_cumsum.comp).
	cc := h * NC * C * C
	sGc := h * NC * C * sv
	sDelta := sGc
	sBnd := h * (NC + 1) * sv * sv
	sZsol := sDelta
	sScEnd := h * NC * sv * sv
	sDBeta := h * nTok
	total := sGc + 4*cc + sDelta + sBnd + sZsol + sScEnd + sDBeta
	if total <= 0 {
		return nil, nil, nil, nil, nil, nil, fmt.Errorf("vulkan: GatedDeltaNetChunkedBackward empty scratch")
	}
	// Zero-initialized: passes 1-3 fill Gc/A/Bt/delta/bnd, the tail stays zero
	// for the scan's atomic reductions.
	work, err := b.newZeroF32Buffer(total)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	defer b.Free(work)

	newOut := func(dims ...int) (*buffer, error) { return b.newZeroF32Buffer(dims...) }
	dQ, err := newOut(tq.dims...)
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	dK, err := newOut(tk.dims...)
	if err != nil {
		b.Free(dQ)
		return nil, nil, nil, nil, nil, nil, err
	}
	dV, err := newOut(tv.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		return nil, nil, nil, nil, nil, nil, err
	}
	dG, err := newOut(tg.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		return nil, nil, nil, nil, nil, nil, err
	}
	dBeta, err := newOut(tb.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		return nil, nil, nil, nil, nil, nil, err
	}
	dState, err := newOut(ts.dims...)
	if err != nil {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		b.Free(dBeta)
		return nil, nil, nil, nil, nil, nil, err
	}
	freeAll := func() {
		b.Free(dQ)
		b.Free(dK)
		b.Free(dV)
		b.Free(dG)
		b.Free(dBeta)
		b.Free(dState)
	}
	hhNC := uint32(h * NC)
	hhSV := uint32(h * sv)
	g3 := func(n uint32) [3]uint32 { return [3]uint32{n, 1, 1} }

	if err := b.dispatch("gdn_chunk_cumsum", []*buffer{tg, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(C), uint32(NC), uint32(gstride), kda), g3(hhNC)); err != nil {
		freeAll()
		return nil, nil, nil, nil, nil, nil, err
	}
	if err := b.dispatch("gdn_chunk_ab", []*buffer{tk, tq, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(C), uint32(NC)), g3(hhNC)); err != nil {
		freeAll()
		return nil, nil, nil, nil, nil, nil, err
	}
	if err := b.dispatch("gdn_chunk_fwd", []*buffer{tk, tv, tb, ts, work},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(C), uint32(NC)), g3(ceilDiv(hhSV, 128))); err != nil {
		freeAll()
		return nil, nil, nil, nil, nil, nil, err
	}
	if err := b.dispatch("gdn_chunk_bwd", []*buffer{tq, tk, tv, tb, td, tn, work, dV, dState, dBeta},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(C), uint32(NC), scale), g3(ceilDiv(hhSV, 128))); err != nil {
		freeAll()
		return nil, nil, nil, nil, nil, nil, err
	}
	if err := b.dispatch("gdn_chunk_bwd_local", []*buffer{tq, tk, tb, td, work, dQ, dK, dG},
		push(uint32(sv), uint32(h), uint32(nTok), uint32(C), uint32(NC), uint32(gstride), kda, scale), g3(hhNC)); err != nil {
		freeAll()
		return nil, nil, nil, nil, nil, nil, err
	}
	return dQ, dK, dV, dG, dBeta, dState, nil
}

// gatedDeltaNetHost is the fallback used when the dimensions exceed the shader.
func (b *Backend) gatedDeltaNetHost(q, k, v, g, beta, state compute.Buffer) (compute.Buffer, compute.Buffer, error) {
	dq, err := b.Download(q)
	if err != nil {
		return nil, nil, err
	}
	dk, err := b.Download(k)
	if err != nil {
		return nil, nil, err
	}
	dv, err := b.Download(v)
	if err != nil {
		return nil, nil, err
	}
	dg, err := b.Download(g)
	if err != nil {
		return nil, nil, err
	}
	db, err := b.Download(beta)
	if err != nil {
		return nil, nil, err
	}
	ds, err := b.Download(state)
	if err != nil {
		return nil, nil, err
	}
	out, ns, err := compute.GatedDeltaNet(dq, dk, dv, dg, db, ds)
	if err != nil {
		return nil, nil, err
	}
	ob, err := b.Upload(out)
	if err != nil {
		return nil, nil, err
	}
	nb, err := b.Upload(ns)
	if err != nil {
		return nil, nil, err
	}
	return ob, nb, nil
}

// Copy implements compute.Backend.
func (b *Backend) Copy(dst, src compute.Buffer) error {
	d, err := asBuffer(dst)
	if err != nil {
		return err
	}
	s, err := asBuffer(src)
	if err != nil {
		return err
	}
	if d.size < s.size {
		return compute.ErrShape
	}
	if err := b.beginBatch(); err != nil {
		return err
	}
	region := bufferCopy{srcOffset: s.offset, dstOffset: d.offset, size: s.size}
	// Prior compute writes to src must be visible to the transfer stage, and
	// the result visible to later compute.
	pre := memoryBarrier{sType: vkStructureMemoryBarrier, srcAccessMask: vkAccessShaderWrite, dstAccessMask: vkAccessTransferRead}
	vkCall(b.vk.CmdPipelineBarrier, b.cmdBuffer, vkPipelineStageCompute, vkPipelineStageTransfer, 0, 1, uintptr(unsafe.Pointer(&pre)), 0, 0, 0, 0)
	vkCall(b.vk.CmdCopyBuffer, b.cmdBuffer, s.buf, d.buf, 1, uintptr(unsafe.Pointer(&region)))
	post := memoryBarrier{sType: vkStructureMemoryBarrier, srcAccessMask: vkAccessTransferWrite, dstAccessMask: vkAccessShaderRead | vkAccessShaderWrite}
	vkCall(b.vk.CmdPipelineBarrier, b.cmdBuffer, vkPipelineStageTransfer, vkPipelineStageCompute, 0, 1, uintptr(unsafe.Pointer(&post)), 0, 0, 0, 0)
	return nil
}

// Ne0 returns Dims[0] or 1.
func (x *buffer) Ne0() int { return dimOr1(x.dims, 0) }

// dequantShaders maps a quantized type to its dequant shader and block size.
var dequantShaders = map[quant.Type]struct {
	name       string
	blockElems int
}{
	quant.TypeF16:    {"dequant_f16", 1},
	quant.TypeQ8_0:   {"dequant_q8_0", 32},
	quant.TypeQ4_K:   {"dequant_q4_k", 256},
	quant.TypeQ5_K:   {"dequant_q5_k", 256},
	quant.TypeQ6_K:   {"dequant_q6_k", 256},
	quant.TypeQ3_K:   {"dequant_q3_k", 256},
	quant.TypeIQ4_XS: {"dequant_iq4_xs", 256},
	quant.TypeIQ4_NL: {"dequant_iq4_nl", 32},
	quant.TypeIQ3_S:  {"dequant_iq3_s", 256},
}

// UploadWeight implements compute.Backend. The buffer is padded to a 4-byte
// boundary so shaders can read 32-bit words safely.
func (b *Backend) UploadWeight(t quant.Type, raw []byte, dims []int) (compute.Buffer, error) {
	if len(raw) == 0 {
		return nil, fmt.Errorf("vulkan: empty weight")
	}
	size := uint64((len(raw) + 3) &^ 3)
	buf, err := b.allocBuffer(size, vkBufferUsageStorage|vkBufferUsageTransferSrc|vkBufferUsageTransferDst)
	if err != nil {
		return nil, err
	}
	buf.dims = append([]int(nil), dims...)
	buf.typ = t
	padded := make([]byte, size)
	copy(padded, raw)
	if err := b.writeBytes(buf, padded); err != nil {
		b.destroyBuffer(buf)
		return nil, err
	}
	return buf, nil
}

// SetMaxScratchFloats overrides the row-block size used by MatMulWeight. It is
// intended for tests that need to force multiple row blocks.
func (b *Backend) SetMaxScratchFloats(n int) { b.maxScratchFloats = n }

// SetNoFusedWeight disables both fused dequantize+GEMM paths so tests exercise
// the row-blocked float32 scratch fallback. Tests only.
func (b *Backend) SetNoFusedWeight(v bool) { b.noFusedFwd, b.noFusedT = v, v }

// SetNoFusedFwd disables only the fused forward weight GEMM. Tests only.
func (b *Backend) SetNoFusedFwd(v bool) { b.noFusedFwd = v }

// SetNoFusedT disables only the fused transposed weight GEMM. Tests only.
func (b *Backend) SetNoFusedT(v bool) { b.noFusedT = v }

// SetNoPool disables buffer recycling. Tests only.
func (b *Backend) SetNoPool(v bool) { b.noPool = v }

// SetForceStaging makes buffer allocation prefer non-host-visible device-local
// memory so tests exercise the staging transfer path.
func (b *Backend) SetForceStaging(v bool) { b.forceStaging = v }

// dequantRange dequantizes count blocks starting at input block inBase into a
// float32 buffer, writing from output block outBase. outDims are the dims of the
// produced float32 tensor.
func (b *Backend) dequantRange(x *buffer, inBase, outBase, count uint32, outDims []int) (*buffer, error) {
	sh, ok := dequantShaders[x.typ]
	if !ok {
		return nil, fmt.Errorf("vulkan: no dequant shader for %s", x.typ)
	}
	out, err := b.newF32Buffer(outDims...)
	if err != nil {
		return nil, err
	}
	// Vulkan caps dispatch counts per dimension; process in chunks.
	const maxPerDispatch = 65535 * 64
	for start := uint32(0); start < count; start += maxPerDispatch {
		chunk := count - start
		if chunk > maxPerDispatch {
			chunk = maxPerDispatch
		}
		groups := [3]uint32{ceilDiv(chunk, 64), 1, 1}
		if err := b.dispatch(sh.name, []*buffer{x, out}, push(chunk, inBase+start, outBase+start, uint32(0)), groups); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// DequantWeight implements compute.Backend.
func (b *Backend) DequantWeight(w compute.Buffer) (compute.Buffer, error) {
	x, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	if x.typ == quant.TypeF32 {
		out, err := b.newF32Buffer(x.dims...)
		if err != nil {
			return nil, err
		}
		if err := b.Copy(out, x); err != nil {
			b.Free(out)
			return nil, err
		}
		return out, nil
	}
	sh, ok := dequantShaders[x.typ]
	if !ok {
		return nil, fmt.Errorf("vulkan: no dequant shader for %s", x.typ)
	}
	count := uint32(x.NumElements())
	if sh.blockElems > 1 {
		count = uint32(x.NumElements() / sh.blockElems)
	}
	return b.dequantRange(x, 0, 0, count, x.dims)
}

// gemv computes y = W * x for a single activation column using a fused
// dequantize+GEMV shader. It returns errNoGemv when the type has no shader.
func (b *Backend) gemv(w, x *buffer) (compute.Buffer, error) {
	name, rowCooperative := "", false
	if !legacyGEMV {
		name, rowCooperative = gemvRowShaders[w.typ]
	}
	if !rowCooperative {
		var ok bool
		name, ok = gemvShaders[w.typ]
		if !ok {
			return nil, errNoGemv
		}
	}
	k := w.Ne0()
	n := dimOr1(w.dims, 1)
	if x.NumElements() < k {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(n, 1)
	if err != nil {
		return nil, err
	}
	if rowCooperative {
		// One workgroup per row; dispatch in chunks to stay below the
		// per-dimension group limit.
		for base := uint32(0); base < uint32(n); base += maxWorkGroups {
			rows := uint32(n) - base
			if rows > maxWorkGroups {
				rows = maxWorkGroups
			}
			pc := push(uint32(k), uint32(n), base)
			if err := b.dispatch(name, []*buffer{w, x, out}, pc, [3]uint32{rows, 1, 1}); err != nil {
				b.Free(out)
				return nil, err
			}
		}
		return out, nil
	}
	groups := [3]uint32{ceilDiv(uint32(n), 64), 1, 1}
	if err := b.dispatch(name, []*buffer{w, x, out}, push(uint32(k), uint32(n)), groups); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// gemvMulti computes W [K,N] * X [K,M] for a small M (2..8) with one weight
// read per row and R rows per workgroup. It returns errNoGemv when the type has
// no multi-token kernel so the caller can use the tiled GEMM.
func (b *Backend) gemvMulti(w, x *buffer, m int) (compute.Buffer, error) {
	name, ok := gemvMultiShaders[w.typ]
	if !ok || m < 1 || m > 8 {
		return nil, errNoGemv
	}
	k := w.Ne0()
	n := dimOr1(w.dims, 1)
	if x.Ne0() != k || dimOr1(x.dims, 1) != m {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(n, m)
	if err != nil {
		return nil, err
	}
	// The shader computes R=2 rows per workgroup.
	const rowsPerGroup = 2
	const maxRows = maxWorkGroups * rowsPerGroup
	for base := 0; base < n; base += maxRows {
		rows := n - base
		if rows > maxRows {
			rows = maxRows
		}
		groups := [3]uint32{ceilDiv(uint32(rows), rowsPerGroup), 1, 1}
		pc := push(uint32(k), uint32(n), uint32(m), uint32(base))
		if err := b.dispatch(name, []*buffer{w, x, out}, pc, groups); err != nil {
			b.Free(out)
			return nil, err
		}
	}
	return out, nil
}

// gemvSmallMFallback runs one GEMV per activation column for quant types that
// do not have a multi-token kernel. It is still much cheaper than the padded
// 64x64 GEMM for M=2..8.
func (b *Backend) gemvSmallMFallback(w, x *buffer, m int) (compute.Buffer, error) {
	k := w.Ne0()
	n := dimOr1(w.dims, 1)
	if x.Ne0() != k || dimOr1(x.dims, 1) != m || x.typ != quant.TypeF32 {
		return nil, errNoGemv
	}
	if k*4%16 != 0 || n*4%16 != 0 {
		return nil, errNoGemv
	}
	out, err := b.newF32Buffer(n, m)
	if err != nil {
		return nil, err
	}
	for mi := 0; mi < m; mi++ {
		xcol, err := b.SliceF32(x, mi*k*4, []int{k, 1})
		if err != nil {
			b.Free(out)
			return nil, err
		}
		xc, _ := asBuffer(xcol)
		g, err := b.gemv(w, xc)
		if err != nil {
			b.Free(out)
			if errors.Is(err, errNoGemv) {
				return nil, errNoGemv
			}
			return nil, err
		}
		dst, err := b.SliceF32(out, mi*n*4, []int{n, 1})
		if err != nil {
			b.Free(g)
			b.Free(out)
			return nil, err
		}
		if err := b.Copy(dst, g); err != nil {
			b.Free(g)
			b.Free(out)
			return nil, err
		}
		b.Free(g)
	}
	return out, nil
}

// DequantWeightNoScratch dequantizes a weight without using the temporary
// scratch arena, so the result can be kept across the caller's layer and freed
// normally.
func (b *Backend) DequantWeightNoScratch(w compute.Buffer) (compute.Buffer, error) {
	saved := b.scratchBuf
	b.scratchBuf = nil
	out, err := b.DequantWeight(w)
	b.scratchBuf = saved
	return out, err
}

// MatMulWeight implements compute.Backend. Quantized weights are processed in
// row blocks: each block is dequantized on the device into a bounded float32
// scratch buffer and multiplied, then the results are assembled on the host.
// This keeps every storage-buffer binding within device limits.
func (b *Backend) MatMulWeight(w, x compute.Buffer) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	xb, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	if wb.typ == quant.TypeF32 {
		return b.MatMul(w, x)
	}
	sh, ok := dequantShaders[wb.typ]
	if !ok {
		return b.matMulHostDequant(wb, x)
	}
	k := wb.Ne0()
	n := dimOr1(wb.dims, 1)
	m := dimOr1(xb.dims, 1)
	if xb.Ne0() != k {
		return nil, compute.ErrShape
	}
	if sh.blockElems > 1 && k%sh.blockElems != 0 {
		return nil, fmt.Errorf("vulkan: row length %d not a multiple of block %d", k, sh.blockElems)
	}

	// Single-token decode: use a fused dequantize+GEMV shader when available,
	// which avoids materializing the weight as float32.
	if m == 1 {
		if out, gerr := b.gemv(wb, xb); gerr == nil {
			return out, nil
		} else if !errors.Is(gerr, errNoGemv) {
			return nil, gerr
		}
	}

	// Small verification batches: decode each weight row once and reuse it for
	// all M activations. This avoids the 64-column padding of the tiled GEMM.
	if m > 1 && m <= 8 {
		if out, gerr := b.gemvMulti(wb, xb, m); gerr == nil {
			return out, nil
		} else if !errors.Is(gerr, errNoGemv) {
			return nil, gerr
		}
		if out, gerr := b.gemvSmallMFallback(wb, xb, m); gerr == nil {
			return out, nil
		} else if !errors.Is(gerr, errNoGemv) {
			return nil, gerr
		}
	}

	// Multi-token: a fused dequantize+GEMM decodes the weight in registers, so
	// no float32 scratch is materialized (no maxStorageBufferRange pressure).
	if name, ok := matmulWShaders[wb.typ]; ok && !b.noFusedFwd {
		gx := ceilDiv(uint32(n), 64)
		gy := ceilDiv(uint32(m), 64)
		if gx <= maxWorkGroups && gy <= maxWorkGroups {
			out, err := b.newF32Buffer(n, m)
			if err != nil {
				return nil, err
			}
			if err := b.dispatch(name, []*buffer{wb, xb, out}, push(uint32(k), uint32(n), uint32(m), uint32(0)), [3]uint32{gx, gy, 1}); err != nil {
				b.Free(out)
				return nil, err
			}
			return out, nil
		}
	}

	// Bound the float32 scratch to ~256 MiB and the block count per dequant
	// call below the dispatch limit.
	maxFloats := b.maxScratchFloats
	if maxFloats <= 0 {
		maxFloats = 64 * 1024 * 1024
	}
	const maxBlocks = 65535 * 64
	rowBlock := n
	if k > 0 && rowBlock*k > maxFloats {
		rowBlock = maxFloats / k
	}
	if sh.blockElems > 1 {
		if rb := int(maxBlocks) * sh.blockElems / k; rb < rowBlock {
			rowBlock = rb
		}
	} else {
		if rb := int(maxBlocks) / k; rb < rowBlock {
			rowBlock = rb
		}
	}
	if rowBlock < 1 {
		rowBlock = 1
	}

	outDev, err := b.newF32Buffer(n, m)
	if err != nil {
		return nil, err
	}
	for n0 := 0; n0 < n; n0 += rowBlock {
		rows := rowBlock
		if n0+rows > n {
			rows = n - n0
		}
		inBase := uint32(n0 * k / sh.blockElems)
		count := uint32(rows * k / sh.blockElems)
		scratch, err := b.dequantRange(wb, inBase, 0, count, []int{k, rows})
		if err != nil {
			return nil, err
		}
		blockOut, err := b.MatMul(scratch, x)
		b.Free(scratch)
		if err != nil {
			return nil, err
		}
		if err := b.copyRows(outDev, blockOut.(*buffer), rows, m, n, n0); err != nil {
			b.Free(blockOut)
			return nil, err
		}
		b.Free(blockOut)
	}
	return outDev, nil
}

// MatMulWeightTranspose computes the frozen-weight activation gradient
// dX = W^T dY on the device: w [K,N], dY [N,M] -> [K,M]. A quantized weight is
// dequantized in row blocks; each block runs the transposed GEMM and
// accumulates into the output, all in one batched submit.
func (b *Backend) MatMulWeightTranspose(w, dY compute.Buffer) (compute.Buffer, error) {
	wb, err := asBuffer(w)
	if err != nil {
		return nil, err
	}
	db, err := asBuffer(dY)
	if err != nil {
		return nil, err
	}
	k := wb.Ne0()
	n := dimOr1(wb.dims, 1)
	m := dimOr1(db.dims, 1)
	if db.Ne0() != n {
		return nil, compute.ErrShape
	}
	out, err := b.newF32Buffer(k, m)
	if err != nil {
		return nil, err
	}

	if wb.typ == quant.TypeF32 {
		if err := b.matmulT(wb, db, out, uint32(k), uint32(n), uint32(m), 0, uint32(n), false); err != nil {
			b.Free(out)
			return nil, err
		}
		return out, nil
	}

	sh, ok := dequantShaders[wb.typ]
	if !ok {
		return b.matmulTransposeHostDequant(wb, db, out, k, n, m)
	}
	if sh.blockElems > 1 && k%sh.blockElems != 0 {
		b.Free(out)
		return nil, fmt.Errorf("vulkan: row length %d not a multiple of block %d", k, sh.blockElems)
	}

	if name, ok := matmulTWShaders[wb.typ]; ok && !b.noFusedT {
		gx := ceilDiv(uint32(k), 64)
		gy := ceilDiv(uint32(m), 64)
		if gx <= maxWorkGroups && gy <= maxWorkGroups {
			if err := b.dispatch(name, []*buffer{wb, db, out}, push(uint32(k), uint32(n), uint32(m), uint32(0), uint32(n), uint32(0)), [3]uint32{gx, gy, 1}); err != nil {
				b.Free(out)
				return nil, err
			}
			return out, nil
		}
	}

	maxFloats := b.maxScratchFloats
	if maxFloats <= 0 {
		maxFloats = 64 * 1024 * 1024
	}
	const maxBlocks = 65535 * 64
	rowBlock := n
	if k > 0 && rowBlock*k > maxFloats {
		rowBlock = maxFloats / k
	}
	if sh.blockElems > 1 {
		if rb := int(maxBlocks) * sh.blockElems / k; rb < rowBlock {
			rowBlock = rb
		}
	} else {
		if rb := int(maxBlocks) / k; rb < rowBlock {
			rowBlock = rb
		}
	}
	if rowBlock < 1 {
		rowBlock = 1
	}

	for n0 := 0; n0 < n; n0 += rowBlock {
		rows := rowBlock
		if n0+rows > n {
			rows = n - n0
		}
		inBase := uint32(n0 * k / sh.blockElems)
		count := uint32(rows * k / sh.blockElems)
		scratch, err := b.dequantRange(wb, inBase, 0, count, []int{k, rows})
		if err != nil {
			b.Free(out)
			return nil, err
		}
		if err := b.matmulT(scratch, db, out, uint32(k), uint32(n), uint32(m), uint32(n0), uint32(rows), n0 > 0); err != nil {
			b.Free(scratch)
			b.Free(out)
			return nil, err
		}
		b.Free(scratch)
	}
	return out, nil
}

// matmulT dispatches the transposed GEMM tile shader for one weight row block.
func (b *Backend) matmulT(w, d, out *buffer, K, N, M, n0, rows uint32, acc bool) error {
	gx := ceilDiv(K, 64)
	gy := ceilDiv(M, 64)
	if gx > 65535 || gy > 65535 {
		return fmt.Errorf("vulkan: matmul_t dimensions too large (%d x %d)", K, M)
	}
	a := uint32(0)
	if acc {
		a = 1
	}
	groups := [3]uint32{gx, gy, 1}
	return b.dispatch("matmul_t", []*buffer{w, d, out}, push(K, N, M, n0, rows, a), groups)
}

// matmulTransposeHostDequant is the fallback for weight types without a dequant
// shader: dequantize on the host, upload, and run the transposed GEMM.
func (b *Backend) matmulTransposeHostDequant(wb, db, out *buffer, k, n, m int) (compute.Buffer, error) {
	raw, err := b.readBytes(wb, int(wb.size))
	if err != nil {
		b.Free(out)
		return nil, err
	}
	f32, err := quant.Dequant(wb.typ, raw, int64(wb.NumElements()))
	if err != nil {
		b.Free(out)
		return nil, err
	}
	tmp, err := b.Upload(&compute.Tensor{Dims: wb.dims, Type: quant.TypeF32, F32: f32})
	if err != nil {
		b.Free(out)
		return nil, err
	}
	defer b.Free(tmp)
	if err := b.matmulT(tmp.(*buffer), db, out, uint32(k), uint32(n), uint32(m), 0, uint32(n), false); err != nil {
		b.Free(out)
		return nil, err
	}
	return out, nil
}

// MatMulWeightGrad computes the weight gradient dW = x . dOut^T on the device:
// x [In,M], dOut [Out,M] -> dW [In,Out]. Used for LoRA adapter gradients.
func (b *Backend) MatMulWeightGrad(x, dOut compute.Buffer) (compute.Buffer, error) {
	xa, err := asBuffer(x)
	if err != nil {
		return nil, err
	}
	da, err := asBuffer(dOut)
	if err != nil {
		return nil, err
	}
	in := xa.Ne0()
	out := da.Ne0()
	m := dimOr1(xa.dims, 1)
	if dimOr1(da.dims, 1) != m {
		return nil, compute.ErrShape
	}
	dw, err := b.newF32Buffer(in, out)
	if err != nil {
		return nil, err
	}
	gx := ceilDiv(uint32(in), 64)
	gy := ceilDiv(uint32(out), 64)
	if gx > 65535 || gy > 65535 {
		b.Free(dw)
		return nil, fmt.Errorf("vulkan: matmul_wg dimensions too large (%d x %d)", in, out)
	}
	groups := [3]uint32{gx, gy, 1}
	if err := b.dispatch("matmul_wg", []*buffer{xa, da, dw}, push(uint32(in), uint32(out), uint32(m), uint32(0)), groups); err != nil {
		b.Free(dw)
		return nil, err
	}
	return dw, nil
}

func (b *Backend) matMulHostDequant(w *buffer, x compute.Buffer) (compute.Buffer, error) {
	raw, err := b.readBytes(w, int(w.size))
	if err != nil {
		return nil, err
	}
	f32, err := quant.Dequant(w.typ, raw, int64(w.NumElements()))
	if err != nil {
		return nil, err
	}
	wt := &compute.Tensor{Dims: append([]int(nil), w.dims...), Type: quant.TypeF32, F32: f32}
	wb, err := b.Upload(wt)
	if err != nil {
		return nil, err
	}
	defer b.Free(wb)
	return b.MatMul(wb, x)
}

func dimOr1(dims []int, i int) int {
	if i < 0 || i >= len(dims) {
		return 1
	}
	return dims[i]
}

// maxWorkGroups is the per-dimension Vulkan compute dispatch limit
// (maxComputeWorkGroupCount). A larger dispatch hangs or loses the device.
const maxWorkGroups = 65535

// dispatch1D dispatches a 1D elementwise shader in chunks so that no grid
// dimension exceeds maxWorkGroups. pushFn receives the element base offset for
// the chunk and returns the shader's push constants (which must include that
// base); the chunked shaders index gid = gl_GlobalInvocationID.x + base but
// still guard against the total element count.
func (b *Backend) dispatch1D(name string, bindings []*buffer, total uint32, pushFn func(base uint32) []byte) error {
	const per = uint32(maxWorkGroups) * 64
	for base := uint32(0); base < total; base += per {
		n := total - base
		if n > per {
			n = per
		}
		if err := b.dispatch(name, bindings, pushFn(base), [3]uint32{ceilDiv(n, 64), 1, 1}); err != nil {
			return err
		}
	}
	return nil
}

// dispatch1DUnit is dispatch1D for local_size_x = 1 shaders that index with
// base + gl_GlobalInvocationID.x.
func (b *Backend) dispatch1DUnit(name string, bindings []*buffer, total uint32, pushFn func(base uint32) []byte) error {
	for base := uint32(0); base < total; base += maxWorkGroups {
		n := total - base
		if n > maxWorkGroups {
			n = maxWorkGroups
		}
		if err := b.dispatch(name, bindings, pushFn(base), [3]uint32{n, 1, 1}); err != nil {
			return err
		}
	}
	return nil
}

func ceilDiv(a, b uint32) uint32 {
	if b == 0 {
		return 0
	}
	return (a + b - 1) / b
}
