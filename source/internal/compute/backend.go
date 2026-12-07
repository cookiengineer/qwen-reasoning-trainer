package compute

import "github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"

// Capabilities describes a backend's device limits and supported features.
type Capabilities struct {
	Name string
	FP16 bool
	BF16 bool
	// Float32Atomics reports support for shader float32 buffer atomicAdd
	// (VK_EXT_shader_atomic_float), needed by the atomic GatedDeltaNet backward.
	Float32Atomics bool
	MaxBufferSize  uint64
	// MemoryBytes is the size of the memory the backend allocates from (the
	// host-visible coherent heap for the Vulkan backend). Zero means unknown.
	MemoryBytes uint64
	// HostFallback reports whether unsupported ops are executed on the CPU.
	HostFallback bool
	// TimestampPeriod is the GPU timestamp tick period in nanoseconds.
	TimestampPeriod float32
}

// UnaryOp enumerates elementwise unary operations.
type UnaryOp int

const (
	UnarySilu UnaryOp = iota
	UnarySigmoid
	UnarySoftplus
	UnaryGelu
	UnaryNeg
	UnaryExp
	UnarySqr
	UnarySqrt
	UnaryTanh
)

func (u UnaryOp) String() string {
	switch u {
	case UnarySilu:
		return "silu"
	case UnarySigmoid:
		return "sigmoid"
	case UnarySoftplus:
		return "softplus"
	case UnaryGelu:
		return "gelu"
	case UnaryNeg:
		return "neg"
	case UnaryExp:
		return "exp"
	case UnarySqr:
		return "sqr"
	case UnarySqrt:
		return "sqrt"
	case UnaryTanh:
		return "tanh"
	default:
		return "unary"
	}
}

// BinaryOp enumerates elementwise binary operations.
type BinaryOp int

const (
	BinaryAdd BinaryOp = iota
	BinarySub
	BinaryMul
	BinaryDiv
	// BinarySigmoidBack computes a*(1-a)*b where a is the sigmoid forward
	// output and b the upstream gradient.
	BinarySigmoidBack
)

func (b BinaryOp) String() string {
	switch b {
	case BinaryAdd:
		return "add"
	case BinarySub:
		return "sub"
	case BinaryMul:
		return "mul"
	case BinaryDiv:
		return "div"
	default:
		return "binary"
	}
}

// AdamWParams holds the hyperparameters for one AdamW step plus the
// bias-correction factors for the current step index t:
// Beta1Hat = 1/(1-beta1^t), Beta2Hat = 1/(1-beta2^t).
type AdamWParams struct {
	Alpha       float32 // learning rate
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32
	Beta1Hat    float32
	Beta2Hat    float32
}

// Buffer is an opaque handle to tensor storage owned by a Backend.
type Buffer interface {
	Dims() []int
	NumElements() int
	Type() quant.Type
}

// Backend abstracts a compute device. The CPU reference backend and the Vulkan
// backend implement it. Ops allocate and return new buffers; callers own the
// result and must Free it. Upload and Download synchronize as needed.
type Backend interface {
	Capabilities() Capabilities

	Alloc(dims []int, t quant.Type) (Buffer, error)
	Upload(t *Tensor) (Buffer, error)
	Download(b Buffer) (*Tensor, error)
	Free(b Buffer)
	Sync() error
	Close() error

	// BeginScope/EndScope bound the lifetime of temporary buffers. EndScope
	// frees every buffer allocated since the matching BeginScope except the
	// `keep` buffers. Backends without a device allocator implement them as
	// no-ops.
	BeginScope()
	EndScope(keep ...Buffer)

	Unary(op UnaryOp, a Buffer) (Buffer, error)
	Binary(op BinaryOp, a, b Buffer) (Buffer, error)
	Scale(a Buffer, s float32) (Buffer, error)
	MatMul(a, b Buffer) (Buffer, error)
	// MatMulTranspose computes dX = W^T dY for a dense F32 weight [K,N] and
	// dY [N,M], giving [K,M]. It is used for LoRA factors.
	MatMulTranspose(w, dY Buffer) (Buffer, error)
	RMSNorm(a, w Buffer, eps float32) (Buffer, error)
	// RMSNormBack computes the RMSNorm input gradient; w may be nil.
	RMSNormBack(a, w, dOut Buffer, eps float32) (Buffer, error)
	// SiluBack computes the SiLU gradient dx = dOut * silu'(x).
	SiluBack(x, dOut Buffer) (Buffer, error)
	// L2Norm normalizes each contiguous row to unit L2 norm.
	L2Norm(a Buffer, eps float32) (Buffer, error)
	// L2NormBack computes the L2Norm input gradient.
	L2NormBack(a, dOut Buffer, eps float32) (Buffer, error)
	Softmax(a Buffer) (Buffer, error)
	// SoftmaxBack computes the softmax input gradient given the forward output.
	SoftmaxBack(out, dOut Buffer) (Buffer, error)
	// CrossEntropy computes the mean cross-entropy loss over logits [V,T]
	// against per-token targets (ignoreIndex entries skipped) and its gradient.
	// It returns the loss in a scalar [1] buffer and dLogits [V,T].
	CrossEntropy(logits Buffer, targets []int32, ignoreIndex int) (loss, dLogits Buffer, err error)
	GetRows(table Buffer, indices []int32) (Buffer, error)
	// GetRowsWeight gathers rows from a quantized weight table and dequantizes
	// them on the device into a float32 [rowLen, len(indices)] tensor.
	GetRowsWeight(w Buffer, indices []int32) (Buffer, error)
	// SplitQG splits a fused Q+gate projection qg [2*hd*nHead, T] into
	// q [hd,nHead,T] and gate [nHead*hd,T].
	SplitQG(qg Buffer, hd, nHead, T int) (q, gate Buffer, err error)
	// SplitQGBack scatters dq and dgate back into the fused layout.
	SplitQGBack(dq, dgate Buffer) (dqg Buffer, err error)
	// Reshape returns a non-owning view of b with new dims (same element count).
	Reshape(b Buffer, dims []int) (Buffer, error)

	// ConvInput builds the causal-conv input [dConv-1+T, convDim, 1] from a qkv
	// projection [convDim, T] (zero history rows). ConvInputBack is its gradient.
	ConvInput(qkv Buffer, dConv, convDim, T int) (Buffer, error)
	ConvInputBack(dConvIn Buffer, dConv, convDim, T int) (Buffer, error)
	// GatherHeads extracts head-structured channels from [convDim,T] into
	// [headDim,nHead,T]; GatherHeadsBack scatters back.
	GatherHeads(convOut Buffer, offset, headDim, nHead, T, convDim int) (Buffer, error)
	GatherHeadsBack(dOut Buffer, offset, headDim, nHead, T, convDim int) (Buffer, error)
	// RepeatHeads repeats q/k heads from nIn to nOut; RepeatHeadsBack sums back.
	RepeatHeads(x Buffer, headDim, nIn, nOut, T int) (Buffer, error)
	RepeatHeadsBack(dOut Buffer, headDim, nIn, nOut, T int) (Buffer, error)
	RoPE(a Buffer, positions []int32, theta float64, nDims int) (Buffer, error)
	Attention(q, k, v Buffer, nHead, nHeadKV int, scale float32, causal bool) (Buffer, error)
	// AttentionBackward computes gradients of Attention w.r.t. q, k, v.
	// dOut has the same shape as the attention output [hd, nHead, nQ].
	AttentionBackward(q, k, v, dOut Buffer, nHead, nHeadKV int, scale float32, causal bool) (dQ, dK, dV Buffer, err error)
	SSMConv(sx, c Buffer) (Buffer, error)
	// SSMConvBack computes gradients of SSMConv with respect to sx and c.
	SSMConvBack(sx, c, dOut Buffer) (dSx, dC Buffer, err error)
	GatedDeltaNet(q, k, v, g, beta, state Buffer) (out, newState Buffer, err error)
	// GatedDeltaNetBackward computes gradients of GatedDeltaNet w.r.t. all inputs.
	// dOut and dNewState are the upstream gradients of the output and new state.
	GatedDeltaNetBackward(q, k, v, g, beta, state, dOut, dNewState Buffer) (dQ, dK, dV, dG, dBeta, dState Buffer, err error)
	Copy(dst, src Buffer) error

	// UploadWeight stores a raw quantized weight [dims] of type t on the device.
	UploadWeight(t quant.Type, raw []byte, dims []int) (Buffer, error)
	// DequantWeight dequantizes a weight buffer to float32.
	DequantWeight(w Buffer) (Buffer, error)
	// MatMulWeight multiplies a (possibly quantized) weight by an activation.
	MatMulWeight(w Buffer, x Buffer) (Buffer, error)
	// MatMulWeightTranspose computes the frozen-weight activation gradient
	// dX = W^T dY: w [K,N], dY [N,M] -> [K,M].
	MatMulWeightTranspose(w Buffer, dY Buffer) (Buffer, error)
	// MatMulWeightGrad computes the weight gradient dW = x . dOut^T:
	// x [In,M], dOut [Out,M] -> dW [In,Out].
	MatMulWeightGrad(x, dOut Buffer) (Buffer, error)

	// AdamWStep applies one decoupled-weight-decay AdamW update to param in
	// place, updating the first/second moment buffers m and v. param, grad, m
	// and v must have the same element count; grad is read-only.
	AdamWStep(param, grad, m, v Buffer, p AdamWParams) error
	// SumSquares adds sum(src[i]^2) to dst[0]. dst is a single-element float32
	// buffer; src is read-only. Used for global gradient-norm clipping.
	SumSquares(dst, src Buffer) error
}

// RopeScaledBackend is implemented by backends that support linear/YaRN rope
// scaling. Callers can fall back to the host reference when absent.
type RopeScaledBackend interface {
	RoPEScaled(a Buffer, positions []int32, theta float64, nDims int, sc RoPEScaling) (Buffer, error)
}

// Runner is implemented by backends that need coarse-grained serialization of
// complete operation groups. Callers should wrap a whole forward pass (or any
// other sequence that relies on backend-scoped command state) in Run.
type Runner interface {
	Run(fn func() error) error
}

// Run executes fn under the backend's execution guard when the backend
// implements Runner. Backends without shared command state run fn directly.
func Run(b Backend, fn func() error) error {
	if r, ok := b.(Runner); ok {
		return r.Run(fn)
	}
	return fn()
}

// Qwen4HCBackend is the optional hyper-connection primitive surface used by the
// Qwen4 device trainer. Inputs are float32 buffers; n/hc/T describe the
// [n,hc,T] layout.
type Qwen4HCBackend interface {
	// StreamGamma applies the per-stream grouped-RMSNorm gamma. gamma is
	// [hc*n] in stream-major order.
	StreamGamma(x, gamma Buffer, n, hc, T int) (Buffer, error)
	// MeanStreams reduces [n,hc,T] to [n,T].
	MeanStreams(x Buffer, n, hc, T int) (Buffer, error)
	// MeanStreamsBack expands [n,T] to [n,hc,T], divided by hc.
	MeanStreamsBack(g Buffer, n, hc, T int) (Buffer, error)
	// HCCombine computes residual + block * inject.
	HCCombine(residual, block, inject Buffer, n, hc, T int) (Buffer, error)
	// HCCombineBackBlock returns the gradient for the block output [n,T].
	HCCombineBackBlock(g, inject Buffer, n, hc, T int) (Buffer, error)
	// HCCombineBackInject returns the gradient for the injection weights [hc,T].
	HCCombineBackInject(g, block Buffer, n, hc, T int) (Buffer, error)

	// DotStreams computes the per-stream dot product [n,hc,T] -> [hc,T].
	DotStreams(a, b Buffer, n, hc, T int) (Buffer, error)
	// DotStreamsBackB returns the gradient for the second operand.
	DotStreamsBackB(g, a Buffer, n, hc, T int) (Buffer, error)
	// ReplicateFeatures broadcasts [hc,T] over n features -> [n,hc,T].
	ReplicateFeatures(g Buffer, n, hc, T int) (Buffer, error)
	// ReplicateFeaturesBack reduces [n,hc,T] -> [hc,T].
	ReplicateFeaturesBack(g Buffer, n, hc, T int) (Buffer, error)
	// SignedSqrt computes sign(x)*sqrt(max(|x|,1e-6)).
	SignedSqrt(a Buffer) (Buffer, error)
	// SignedSqrtBack computes its input gradient.
	SignedSqrtBack(x, dOut Buffer) (Buffer, error)
	// DilatedConv is a causal depthwise conv with frozen [kernel,channels] w.
	DilatedConv(x, w Buffer, kernel, dilation, channels, T int) (Buffer, error)
	// DilatedConvBack computes the input gradient of DilatedConv.
	DilatedConvBack(dOut, w Buffer, kernel, dilation, channels, T int) (Buffer, error)
	// ExpandStreams broadcasts [n,T] over hc streams -> [n,hc,T].
	ExpandStreams(g Buffer, n, hc, T int) (Buffer, error)
	// ExpandStreamsBack reduces [n,hc,T] -> [n,T].
	ExpandStreamsBack(g Buffer, n, hc, T int) (Buffer, error)
}

// Qwen4MoEBackend is the optional scatter surface used by the device MoE block.
type Qwen4MoEBackend interface {
	// ScaleCols multiplies each column of [n,count] by weights[count].
	ScaleCols(x, weights Buffer, n, count int) (Buffer, error)
	// ScatterAddCols accumulates weighted columns into dst [n,T] at indices.
	ScatterAddCols(dst, src, weights, indices Buffer, n, count, T int) error
	// BroadcastRow1 broadcasts [1,T] to [n,T].
	BroadcastRow1(g Buffer, n, T int) (Buffer, error)
	// BroadcastRow1Back reduces [n,T] to [1,T].
	BroadcastRow1Back(g Buffer, n, T int) (Buffer, error)
}

// WeightViewBackend exposes non-owning sub-buffer views of a weight buffer so
// stacked expert tensors can be uploaded once and sliced on the device.
type WeightViewBackend interface {
	WeightView(w Buffer, byteOffset int64, dims []int) (Buffer, error)
}

// Qwen4SplitBackend splits the per-token merged projections used by Qwen4.
type Qwen4SplitBackend interface {
	SplitMergedRows(x Buffer, first, second, T int) (a, b Buffer, err error)
	SplitMergedRowsBack(da, db Buffer, first, second, T int) (dx Buffer, err error)
}

// Qwen4GroupedMoEBackend executes grouped expert projections over flattened
// (token, expert) pairs. All tensors are F32; pairExp[p] selects the expert.
type Qwen4GroupedMoEBackend interface {
	// MoEGroupedMatMul computes C[n,p] = sum_k W[e,n,k] * x[k,p] for the
	// stacked weight W [K,N,E].
	MoEGroupedMatMul(w, x, pairExp Buffer, K, N, P int) (Buffer, error)
	// MoEGroupedMatMulT computes C[k,p] = sum_n W[e,n,k] * dY[n,p].
	MoEGroupedMatMulT(w, dY, pairExp Buffer, K, N, P int) (Buffer, error)
	// MoEGroupedLoRAMT computes C[j,p] = sum_o M[e,o,j] * x[o,p]. The expert
	// block is indexed as M[e*O*R + o*so + j*sj].
	MoEGroupedLoRAMT(m, x, pairExp Buffer, O, R, P, so, sj int) (Buffer, error)
	// MoEGroupedLoRAMM computes C[o,p] = sum_j M[e,o,j] * u[j,p].
	MoEGroupedLoRAMM(m, u, pairExp Buffer, O, R, P, so, sj int) (Buffer, error)
	// MoEGroupedLoRAGrad computes out[e,o,j] = sum_p x[o,p] * u[j,p] over the
	// pair range [starts[e], starts[e]+counts[e]).
	MoEGroupedLoRAGrad(x, u, starts, counts Buffer, E, O, R, P, so, sj int) (Buffer, error)
}

// Qwen4GroupedMoEQuantBackend executes grouped expert projections directly
// against a quantized stacked parent, without materializing a float32 parent.
//
// The parent is a [K,N,E] GGML-layout tensor: expert e occupies rows
// [e*N, (e+1)*N), each row K elements long in the parent's quantized type.
// starts/counts are float32 buffers holding each expert's contiguous run in
// the flattened (token, expert) pair list.
//
// tileCols is the host-selected column tile (4..32); totalTiles is the number
// of column tiles summed over all experts:
//
//	totalTiles = sum_e ceil(counts[e]/tileCols)
//
// It is passed explicitly so the backend does not need to read counts back from
// the device to size the dispatch.
type Qwen4GroupedMoEQuantBackend interface {
	// MoEGroupedMatMulQuant computes C[n,p] = sum_k W[e_p,n,k] * x[k,p].
	MoEGroupedMatMulQuant(w, x, starts, counts Buffer, tileCols, totalTiles, K, N, P int) (Buffer, error)
	// MoEGroupedMatMulQuantT computes C[k,p] = sum_n W[e_p,n,k] * dY[n,p].
	MoEGroupedMatMulQuantT(w, dY, starts, counts Buffer, tileCols, totalTiles, K, N, P int) (Buffer, error)
}

// Qwen4MoEQuantTypes lists the expert parent types with a direct grouped-MoE
// decoder. The shader set and the CPU reference must stay in sync with it.
var Qwen4MoEQuantTypes = []quant.Type{
	quant.TypeF16,
	quant.TypeQ8_0,
	quant.TypeQ4_K,
	quant.TypeQ5_K,
	quant.TypeQ6_K,
	quant.TypeQ3_K,
	quant.TypeIQ4_NL,
	quant.TypeIQ4_XS,
	quant.TypeIQ3_S,
}

// Qwen4MoEQuantSupported reports whether t has a direct grouped-MoE decoder.
func Qwen4MoEQuantSupported(t quant.Type) bool {
	for _, q := range Qwen4MoEQuantTypes {
		if q == t {
			return true
		}
	}
	return false
}

// Qwen4QSAConfig describes one QSA pooling/selection step. NGroups is the
// number of complete pooled groups available to the selector; SeqLen is the
// number of keys in the current chunk.
type Qwen4QSAConfig struct {
	IdxDim    int
	NHead     int
	R         int
	NGroups   int
	SeqLen    int
	BlockSize int
	Budget    int
	RotDims   int
	RopeTheta float64
	Eps       float32

	// Selected-attention geometry. KVCacheLen is the full K/V length; SeqLen
	// is the number of queries in the current chunk. Zero KVCacheLen means
	// SeqLen.
	HeadDim    int
	NHeadKV    int
	TotalSel   int
	MaxSel     int
	KVCacheLen int
}

// Qwen4ChunkAttnBackend computes attention gradients for a query chunk that
// causally attends to a longer F32 KV cache. dK/dV cover only the chunk (the
// last nQ cache positions); prefix K/V gradients are truncated.
type Qwen4ChunkAttnBackend interface {
	// AttentionChunk runs causal attention for the last nQ positions of a
	// longer KV cache.
	AttentionChunk(q, k, v Buffer, nHead, nHeadKV int, scale float32) (Buffer, error)
	AttentionBackwardChunk(q, k, v, dOut Buffer, nHead, nHeadKV int, scale float32) (dQ, dK, dV Buffer, err error)
}

// GradAddBackend adds src into dst in place without allocating. It is used to
// accumulate adapter gradients across chunks and microsteps.
type GradAddBackend interface {
	AddInto(dst, src Buffer) error
	FillZero(dst Buffer) error
}

// Qwen4KVBackend appends a chunk of F32 K/V rows into a persistent cache.
type Qwen4KVBackend interface {
	// KVAppend copies or quantizes src [HeadDim,NHeadKV,chunk] into dst at
	// token prefix. src is always float32; dst may be F32 or Q8_0.
	KVAppend(dst, src Buffer, hd, nKV, prefix, chunk int) error
	// AllocKV allocates a token-major K/V cache for capacity tokens. F32 and
	// Q8_0 are supported; the Q8_0 layout is [token][nKV][headDim/32]*34 bytes.
	AllocKV(headDim, nKVHeads, capacity int, typ quant.Type) (Buffer, error)
	// WriteKV copies already-encoded cache bytes at a byte offset.
	WriteKV(cache Buffer, byteOffset int, data []byte) error
	// ReadKV copies n already-encoded cache bytes starting at a byte offset.
	ReadKV(cache Buffer, byteOffset, n int) ([]byte, error)
}

// Qwen4QSABackend implements the device side of Qwen4 sparse-attention
// selection. The CPU backend provides the reference for every method.
type Qwen4QSABackend interface {
	// QSAPool pools SeqLen/R complete groups from kRaw [IdxDim,SeqLen] into
	// pooled [IdxDim,NGroups] at baseGroup. pooledPos receives the first
	// position of each group.
	QSAPool(kRaw, kNorm, pooled, pooledPos Buffer, positions []int32, cfg Qwen4QSAConfig, baseGroup int) error
	// QSAPoolChunk appends a chunk to a state that may already hold rawCount
	// keys of a partial group. raw is [R,IdxDim], groupPos is the position of
	// raw[0], and baseGroup is the number of complete groups already pooled. It
	// returns the new raw count and the position of the first new raw key.
	QSAPoolChunk(kRaw, kNorm, raw, pooled, pooledPos Buffer, positions []int32, cfg Qwen4QSAConfig, baseGroup, rawCount int, groupPos int32) (int, int32, error)
	// QSAPrepareQ rearranges qRaw [NHead*IdxDim,SeqLen] into qIdx
	// [IdxDim,NHead,SeqLen], applies RMSNorm and RoPE.
	QSAPrepareQ(qRaw, qNorm, qIdx Buffer, positions []int32, cfg Qwen4QSAConfig) error
	// QSAScore writes block scores [nBlocks,NGroups]. Each block uses its first
	// query as the summary; groups at or beyond the block's causal cutoff are
	// -Inf.
	QSAScore(qIdx, pooled, scores Buffer, positions []int32, cfg Qwen4QSAConfig) error
	// QSATopK writes up to Budget group indices per block into groups
	// [nBlocks,Budget] and the selected counts into counts [nBlocks].
	QSATopK(scores, groups, counts Buffer, cfg Qwen4QSAConfig) error

	// QSAGather copies kc/vc [HeadDim,NHeadKV,SeqLen] into the compact
	// kSel/vSel [HeadDim,NHeadKV,TotalSel] using selIdx/selOff.
	QSAGather(kc, vc, selIdx, selOff, kSel, vSel Buffer, cfg Qwen4QSAConfig) error
	// QSAAttn runs selected attention. q/out are [HeadDim,NHead,SeqLen].
	QSAAttn(q, kSel, vSel, selOff, out Buffer, cfg Qwen4QSAConfig, scale float32) error
	// QSAAttnIndexed reads selected K/V rows directly from the full cache using
	// selIdx/selOff instead of a compact per-query K/V copy.
	QSAAttnIndexed(q, kc, vc, selIdx, selOff, out Buffer, cfg Qwen4QSAConfig, scale float32) error
	// QSAAttnBackIndexed scatters selected K/V gradients directly into the
	// current chunk's dK/dV; prefix gradients are truncated.
	QSAAttnBackIndexed(q, kc, vc, selIdx, selOff, dOut, dQ, dK, dV Buffer, cfg Qwen4QSAConfig, scale float32) error
	// QSAAttnBack writes dQ [HeadDim,NHead,SeqLen] and the per-selected-slot
	// gradients dKSel/dVSel [HeadDim,NHeadKV,TotalSel].
	QSAAttnBack(q, kSel, vSel, selOff, dOut, dQ, dKSel, dVSel Buffer, cfg Qwen4QSAConfig, scale float32) error
	// QSAScatter adds dKSel/dVSel into dK/dV [HeadDim,NHeadKV,SeqLen] at the
	// selected token positions. dK/dV must be zeroed by the caller.
	QSAScatter(selIdx, selOff, dKSel, dVSel, dK, dV Buffer, cfg Qwen4QSAConfig) error
	// QSAScatterChunk is the chunked variant: selected tokens below tokenBase
	// are ignored (their gradients are truncated) and the rest are scattered
	// into dK/dV [HeadDim,NHeadKV,SeqLen] at token-tokenBase.
	QSAScatterChunk(selIdx, selOff, dKSel, dVSel, dK, dV Buffer, cfg Qwen4QSAConfig, tokenBase int) error

	// QSAAttnCompact runs selected attention over a compact K/V buffer where
	// query i reads count[i] contiguous rows starting at start[i]. Host-side
	// selection builds one shared union per query block.
	QSAAttnCompact(q, kc, vc, start, count, out Buffer, cfg Qwen4QSAConfig, scale float32) error
	// QSAAttnBackCompact is the compact backward. abs maps compact slots to
	// absolute token indices so only current-chunk dK/dV are materialised.
	QSAAttnBackCompact(q, kc, vc, start, count, abs, dOut, dQ, dK, dV Buffer, cfg Qwen4QSAConfig, tokenBase int, scale float32) error
}
