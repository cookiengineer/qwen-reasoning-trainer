package qwen4

import (
	"fmt"
	"math"
	"sync"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// Model binds configuration and weights for a forward pass. When Backend is
// set the large matmuls run on the device; the Qwen4-specific HC, routing,
// PLE and attention state stays on the host until dedicated kernels land.
type Model struct {
	Cfg *Config
	W   *Weights

	Backend    compute.Backend
	devWeights map[*Weight]compute.Buffer
	devMu      sync.Mutex
}

// NewModel creates a model from loaded weights.
func NewModel(w *Weights) *Model { return &Model{Cfg: w.Cfg, W: w} }

func (m *Model) mm(w *Weight, x *compute.Tensor) (*compute.Tensor, error) {
	// BF16/F16 weights are small (PLE key/value, indexer) and the Vulkan
	// dequant shaders do not cover BF16; keep them on the host.
	if m.Backend == nil || w.Typ == quant.TypeBF16 || w.Typ == quant.TypeF16 ||
		int64(w.In())*int64(w.Out()) < 1<<18 {
		return w.MatMulParallel(x)
	}
	m.devMu.Lock()
	if m.devWeights == nil {
		m.devWeights = map[*Weight]compute.Buffer{}
	}
	wb, ok := m.devWeights[w]
	m.devMu.Unlock()
	var err error
	if !ok {
		wb, err = m.Backend.UploadWeight(w.Typ, w.Raw, w.Dims)
		if err != nil {
			return nil, err
		}
		m.devMu.Lock()
		if existing, ok := m.devWeights[w]; ok {
			m.Backend.Free(wb)
			wb = existing
		} else {
			m.devWeights[w] = wb
		}
		m.devMu.Unlock()
	}
	xb, err := m.Backend.Upload(x)
	if err != nil {
		return nil, err
	}
	defer m.Backend.Free(xb)
	ob, err := m.Backend.MatMulWeight(wb, xb)
	if err != nil {
		return nil, err
	}
	defer m.Backend.Free(ob)
	return m.Backend.Download(ob)
}

// FreeDevice releases the lazily uploaded device weights.
func (m *Model) FreeDevice() {
	if m.Backend == nil {
		return
	}
	m.devMu.Lock()
	defer m.devMu.Unlock()
	for _, b := range m.devWeights {
		m.Backend.Free(b)
	}
	m.devWeights = nil
}

// ForwardOptions controls what the forward pass returns.
type ForwardOptions struct {
	RecordHidden     bool
	RecordLastHidden bool
	CaptureHidden    bool
	LastTokenOnly    bool
	State            *State
	Positions        []int32
}

// ForwardResult is the result of a forward pass.
type ForwardResult struct {
	Logits      *compute.Tensor
	Hidden      []*compute.Tensor
	LastHidden  []*compute.Tensor
	FinalHidden *compute.Tensor
	// NextN is the trunk/MTP hyper-connection residual [n_embd, hc, T] before
	// the final head mixer. MTP consumes it as its previous hidden state.
	NextN *compute.Tensor
	State *State
}

// State carries the recurrent, KV and PLE state between forward calls.
type State struct {
	Conv [][]float32
	SSM  [][]float32
	KV   []*kvCache

	// PLE stores the last (ngram_size-1) token ids and the dilated conv
	// history for the single PLE layer.
	PLEPrev []int32
	PLEConv []float32

	// QSA holds the compressed indexer state for each indexed attention layer.
	QSA []*QSAState
}

type kvCache struct {
	k, v   []float32
	length int
}

// NewState allocates a zeroed host state.
func NewState(cfg *Config) *State {
	n := cfg.TotalLayers()
	s := &State{
		Conv: make([][]float32, n),
		SSM:  make([][]float32, n),
		KV:   make([]*kvCache, n),
		QSA:  make([]*QSAState, n),
	}
	for il := 0; il < n; il++ {
		if cfg.IsRecurrent(il) {
			s.Conv[il] = make([]float32, (cfg.DConv-1)*cfg.ConvDim())
			s.SSM[il] = make([]float32, cfg.HeadVDim()*cfg.HeadVDim()*cfg.DtRank)
			continue
		}
		s.KV[il] = &kvCache{}
		if cfg.Indexed(il) && cfg.IndexerDim > 0 {
			s.QSA[il] = NewQSAState(cfg, il)
		}
	}
	if cfg.HasPLE() {
		s.PLEPrev = []int32{cfg.PLEEOS, cfg.PLEEOS}
		hist := (cfg.PLEConvKernel - 1) * cfg.PLENgram
		s.PLEConv = make([]float32, hist*cfg.HCWidth())
	}
	return s
}

// Forward runs the trunk and returns logits [vocab, T].
func (m *Model) Forward(tokens []int32, opts ForwardOptions) (*ForwardResult, error) {
	cfg := m.Cfg
	T := len(tokens)
	if T == 0 {
		return nil, fmt.Errorf("qwen4: empty prompt")
	}
	st := opts.State
	if st == nil {
		st = NewState(cfg)
	}
	positions := opts.Positions
	if positions == nil {
		positions = make([]int32, T)
		for i := range positions {
			positions[i] = int32(i)
		}
	}
	if len(positions) != T {
		return nil, fmt.Errorf("qwen4: positions length %d != tokens %d", len(positions), T)
	}

	emb, err := m.W.TokenEmbd.GetRows(tokens)
	if err != nil {
		return nil, err
	}
	// Start the hyper-connection residual with hc identical copies.
	x := compute.NewF32(cfg.NEmbd, cfg.HC, T)
	for t := 0; t < T; t++ {
		for s := 0; s < cfg.HC; s++ {
			copy(x.F32[s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC:(s+1)*cfg.NEmbd+t*cfg.NEmbd*cfg.HC], emb.F32[t*cfg.NEmbd:(t+1)*cfg.NEmbd])
		}
	}
	res := &ForwardResult{}
	if opts.RecordHidden {
		res.Hidden = append(res.Hidden, meanStreams(x, cfg))
	}
	if opts.RecordLastHidden {
		res.LastHidden = append(res.LastHidden, lastToken(meanStreams(x, cfg)))
	}

	for il := 0; il < cfg.NLayer; il++ {
		lw := &m.W.Layers[il]
		if cfg.HasPLE() && il == cfg.PLELayer {
			if err := m.pleLayer(lw, x, tokens, st); err != nil {
				return nil, fmt.Errorf("qwen4: layer %d ple: %w", il, err)
			}
		}

		mixed, inject, err := m.hcMix(x, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d attn hc mixer: %w", il, err)
		}
		var out *compute.Tensor
		if cfg.IsRecurrent(il) {
			out, err = m.linearAttn(lw, mixed, st, il)
		} else {
			out, err = m.fullAttn(lw, mixed, positions, st, il)
		}
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d attention: %w", il, err)
		}
		hcCombine(x, out, inject, cfg)

		mixed, inject, err = m.hcMix(x, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject)
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d ffn hc mixer: %w", il, err)
		}
		out, err = m.moe(lw, mixed)
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d moe: %w", il, err)
		}
		hcCombine(x, out, inject, cfg)

		if opts.RecordHidden {
			res.Hidden = append(res.Hidden, meanStreams(x, cfg))
		}
		if opts.RecordLastHidden {
			res.LastHidden = append(res.LastHidden, lastToken(meanStreams(x, cfg)))
		}
	}

	if opts.CaptureHidden {
		res.NextN = x
	}
	mixed, _, err := m.hcMix(x, m.W.OutputHCNorm, m.W.OutputHCDown, m.W.OutputHCUp, nil)
	if err != nil {
		return nil, fmt.Errorf("qwen4: final hc mixer: %w", err)
	}
	if opts.CaptureHidden {
		res.FinalHidden = mixed
	}
	if opts.LastTokenOnly && T > 1 {
		mixed = &compute.Tensor{
			Dims: []int{cfg.NEmbd, 1},
			Type: mixed.Type,
			F32:  mixed.F32[(T-1)*cfg.NEmbd : T*cfg.NEmbd],
		}
	}
	logits, err := m.mm(m.W.Output, mixed)
	if err != nil {
		return nil, err
	}
	res.Logits = logits
	res.State = st
	return res, nil
}

// groupNorm applies the Qwen4 folded RMSNorm gamma per hyper-connection stream.
// x is [n_embd, hc, T] and weight is [hc, n_embd] flattened stream-major.
func groupNorm(x *compute.Tensor, weight []float32, cfg *Config) *compute.Tensor {
	n := compute.RMSNorm(x, nil, cfg.RmsEps)
	out := compute.NewF32(x.Dims...)
	T := x.Ne(2)
	for s := 0; s < cfg.HC; s++ {
		for t := 0; t < T; t++ {
			for d := 0; d < cfg.NEmbd; d++ {
				idx := d + s*cfg.NEmbd + t*cfg.NEmbd*cfg.HC
				out.F32[idx] = n.F32[idx] * weight[s*cfg.NEmbd+d]
			}
		}
	}
	return out
}

// hcMix implements build_hc_mix: grouped norm, low-rank SiLU mixer, sigmoid
// gate, mean over the hc streams, and the optional 2*sigmoid injection weights.
func (m *Model) hcMix(x *compute.Tensor, normW []float32, down, up, inject *Weight) (*compute.Tensor, *compute.Tensor, error) {
	cfg := m.Cfg
	T := x.Ne(2)
	xn := groupNorm(x, normW, cfg)
	xf := &compute.Tensor{Dims: []int{cfg.HCWidth(), T}, F32: xn.F32}

	lo, err := m.mm(down, xf)
	if err != nil {
		return nil, nil, err
	}
	scaleInto(lo, 1/float32(cfg.HC))
	siluInto(lo)

	gate, err := m.mm(up, lo)
	if err != nil {
		return nil, nil, err
	}
	sigmoidInto(gate)

	mixed := compute.NewF32(cfg.NEmbd, T)
	for t := 0; t < T; t++ {
		for d := 0; d < cfg.NEmbd; d++ {
			var sum float32
			for s := 0; s < cfg.HC; s++ {
				idx := d + s*cfg.NEmbd + t*cfg.NEmbd*cfg.HC
				sum += gate.F32[idx] * xn.F32[idx]
			}
			mixed.F32[d+t*cfg.NEmbd] = sum / float32(cfg.HC)
		}
	}
	if inject == nil {
		return mixed, nil, nil
	}
	inj, err := m.mm(inject, xf)
	if err != nil {
		return nil, nil, err
	}
	for i := range inj.F32 {
		inj.F32[i] = 2 * compute.Sigmoid(inj.F32[i]/float32(cfg.HC))
	}
	return mixed, inj, nil
}

// hcCombine adds the block output to every hyper-connection stream, scaled by
// the per-stream injection weight.
func hcCombine(residual, blockOut, inject *compute.Tensor, cfg *Config) {
	T := residual.Ne(2)
	for t := 0; t < T; t++ {
		for s := 0; s < cfg.HC; s++ {
			w := inject.F32[s+t*cfg.HC]
			for d := 0; d < cfg.NEmbd; d++ {
				residual.F32[d+s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC] += blockOut.F32[d+t*cfg.NEmbd] * w
			}
		}
	}
}

func meanStreams(x *compute.Tensor, cfg *Config) *compute.Tensor {
	T := x.Ne(2)
	out := compute.NewF32(cfg.NEmbd, T)
	inv := 1 / float32(cfg.HC)
	for t := 0; t < T; t++ {
		for d := 0; d < cfg.NEmbd; d++ {
			var sum float32
			for s := 0; s < cfg.HC; s++ {
				sum += x.F32[d+s*cfg.NEmbd+t*cfg.NEmbd*cfg.HC]
			}
			out.F32[d+t*cfg.NEmbd] = sum * inv
		}
	}
	return out
}

func lastToken(x *compute.Tensor) *compute.Tensor {
	n := x.Ne(0)
	T := x.Ne(1)
	row := make([]float32, n)
	copy(row, x.F32[(T-1)*n:T*n])
	return &compute.Tensor{Dims: []int{n, 1}, Type: x.Type, F32: row}
}

// linearAttn runs the Qwen4 GatedDeltaNet block.
func (m *Model) linearAttn(lw *LayerWeights, h *compute.Tensor, st *State, il int) (*compute.Tensor, error) {
	cfg := m.Cfg
	T := h.Ne(1)
	headVDim := cfg.HeadVDim()
	nV := cfg.DtRank
	nK := cfg.GroupCount
	headKDim := cfg.DState

	qkvz, err := m.mm(lw.AttnQKVGate, h) // [convDim+valueDim, T]
	if err != nil {
		return nil, err
	}
	convDim := cfg.ConvDim()
	valueDim := cfg.ValueDim()
	// The merged projection stores [qkv | z] per token, so a plain prefix view
	// would mix z rows of earlier tokens into the qkv tensor for T > 1.
	qkv, z := splitMergedRows(qkvz, convDim, valueDim, T)

	ba, err := m.mm(lw.SSMBetaAlpha, h) // [2*nV, T]
	if err != nil {
		return nil, err
	}
	betaRaw, alpha := splitMergedRows(ba, nV, nV, T)
	beta := compute.NewF32(nV, T)
	for i := range beta.F32 {
		beta.F32[i] = compute.Sigmoid(betaRaw.F32[i])
	}

	gate := compute.NewF32(1, nV, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nV; hh++ {
			a := alpha.F32[hh+t*nV] + lw.SSMDt[hh]
			gate.F32[hh+t*nV] = softplus(a) * lw.SSMA[hh]
		}
	}
	betaT := &compute.Tensor{Dims: []int{1, nV, T}, F32: beta.F32}

	ncs := cfg.DConv - 1 + T
	convInput := compute.NewF32(ncs, convDim, 1)
	hist := st.Conv[il]
	for row := 0; row < cfg.DConv-1; row++ {
		for ch := 0; ch < convDim; ch++ {
			convInput.F32[row+ch*ncs] = hist[row*convDim+ch]
		}
	}
	for t := 0; t < T; t++ {
		for ch := 0; ch < convDim; ch++ {
			convInput.F32[(cfg.DConv-1+t)+ch*ncs] = qkv.F32[ch+t*convDim]
		}
	}
	convOut, err := compute.SSMConv(convInput, lw.SSMConv1d)
	if err != nil {
		return nil, err
	}
	siluInto(convOut)

	keyDim := cfg.KeyDim()
	q, err := gatherHeads(convOut, 0, headKDim, nK, T, convDim)
	if err != nil {
		return nil, err
	}
	k, err := gatherHeads(convOut, keyDim, headKDim, nK, T, convDim)
	if err != nil {
		return nil, err
	}
	v, err := gatherHeads(convOut, 2*keyDim, headVDim, nV, T, convDim)
	if err != nil {
		return nil, err
	}
	q = compute.L2Norm(q, 1e-6)
	k = compute.L2Norm(k, 1e-6)
	q = repeatHeads(q, headKDim, nK, nV, T)
	k = repeatHeads(k, headKDim, nK, nV, T)

	state := &compute.Tensor{Dims: []int{headVDim, headVDim, nV}, F32: st.SSM[il]}
	out, newState, err := compute.GatedDeltaNet(q, k, v, gate, betaT, state)
	if err != nil {
		return nil, err
	}
	copy(st.SSM[il], newState.F32)
	for row := 0; row < cfg.DConv-1; row++ {
		srcRow := ncs - (cfg.DConv - 1) + row
		for ch := 0; ch < convDim; ch++ {
			hist[row*convDim+ch] = convInput.F32[srcRow+ch*ncs]
		}
	}

	norm := compute.RMSNorm(out, lw.SSMNorm, cfg.RmsEps)
	zr := &compute.Tensor{Dims: []int{headVDim, nV, T}, F32: z.F32}
	sigmoidInto(zr)
	gated, err := compute.Mul(norm, zr)
	if err != nil {
		return nil, err
	}
	flat := &compute.Tensor{Dims: []int{valueDim, T}, Type: gated.Type, F32: gated.F32}
	return m.mm(lw.SSMOut, flat)
}

// fullAttn runs dense QSA attention for short contexts. Long-context indexer
// selection is added by the QSA path.
func (m *Model) fullAttn(lw *LayerWeights, h *compute.Tensor, positions []int32, st *State, il int) (*compute.Tensor, error) {
	cfg := m.Cfg
	hd := cfg.HeadDim
	T := h.Ne(1)
	qg, err := m.mm(lw.AttnQ, h)
	if err != nil {
		return nil, err
	}
	kcur, err := m.mm(lw.AttnK, h)
	if err != nil {
		return nil, err
	}
	vcur, err := m.mm(lw.AttnV, h)
	if err != nil {
		return nil, err
	}
	nHead := cfg.NHead
	qgN := 2 * hd
	q := compute.NewF32(hd, nHead, T)
	gate := compute.NewF32(nHead*hd, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nHead; hh++ {
			base := t*(nHead*qgN) + hh*qgN
			for d := 0; d < hd; d++ {
				q.F32[d+hh*hd+t*(nHead*hd)] = qg.F32[base+d]
				gate.F32[hh*hd+d+t*(nHead*hd)] = qg.F32[base+hd+d]
			}
		}
	}
	q = compute.RMSNorm(q, lw.AttnQNorm, cfg.RmsEps)
	kn, err := reshape3(kcur, hd, cfg.NHeadKV, T)
	if err != nil {
		return nil, err
	}
	kn = compute.RMSNorm(kn, lw.AttnKNorm, cfg.RmsEps)
	vn, err := reshape3(vcur, hd, cfg.NHeadKV, T)
	if err != nil {
		return nil, err
	}
	q, err = compute.RoPENeoX(q, positions, cfg.RopeTheta, cfg.NRot)
	if err != nil {
		return nil, err
	}
	kn, err = compute.RoPENeoX(kn, positions, cfg.RopeTheta, cfg.NRot)
	if err != nil {
		return nil, err
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	kc, vc, total := appendKV(st.KV[il], kn, vn, hd, cfg.NHeadKV, T)
	var attn *compute.Tensor
	if cfg.Indexed(il) {
		if err := m.qsaAppendKeys(lw, h, positions, st, il); err != nil {
			return nil, err
		}
	}
	if cfg.Indexed(il) && lw.IndexerQProj != nil && total > cfg.IndexerTopK+cfg.CompressRatio(il)-1 {
		attn, err = m.qsaAttention(lw, h, positions, st, il, q, kc, vc, nHead, cfg.NHeadKV, hd, T)
	} else {
		attn, err = compute.Attention(q, kc, vc, nHead, cfg.NHeadKV, scale, true)
	}
	if err != nil {
		return nil, err
	}
	sigmoidInto(gate)
	attn, err = compute.Mul(attn, gate)
	if err != nil {
		return nil, err
	}
	flat := &compute.Tensor{Dims: []int{nHead * hd, T}, Type: attn.Type, F32: attn.F32}
	return m.mm(lw.AttnOutput, flat)
}

// moe implements the Qwen4 router, routed experts and shared expert.
func (m *Model) moe(lw *LayerWeights, x *compute.Tensor) (*compute.Tensor, error) {
	cfg := m.Cfg
	T := x.Ne(1)
	logits, err := m.mm(lw.FfnGateInp, x) // [n_expert, T]
	if err != nil {
		return nil, err
	}
	out := compute.NewF32(cfg.NEmbd, T)

	// Shared expert, gated by sigmoid(ffn_gate_inp_shexp . x).
	shared, err := m.swiglu(lw.FfnGateShexp, lw.FfnUpShexp, lw.FfnDownShexp, x)
	if err != nil {
		return nil, err
	}
	sgate, err := m.mm(lw.FfnGateInpShexp, x) // [1, T]
	if err != nil {
		return nil, err
	}
	for t := 0; t < T; t++ {
		g := compute.Sigmoid(sgate.F32[t])
		for d := 0; d < cfg.NEmbd; d++ {
			out.F32[d+t*cfg.NEmbd] += shared.F32[d+t*cfg.NEmbd] * g
		}
	}

	weights := make([]float32, cfg.NExpertsUsed)
	indices := make([]int, cfg.NExpertsUsed)
	for t := 0; t < T; t++ {
		// softmax over experts for this token
		max := float32(math.Inf(-1))
		for e := 0; e < cfg.NExperts; e++ {
			if v := logits.F32[e+t*cfg.NExperts]; v > max {
				max = v
			}
		}
		sum := float32(0)
		for e := 0; e < cfg.NExperts; e++ {
			v := float32(math.Exp(float64(logits.F32[e+t*cfg.NExperts] - max)))
			logits.F32[e+t*cfg.NExperts] = v
			sum += v
		}
		inv := 1 / sum
		for e := 0; e < cfg.NExperts; e++ {
			logits.F32[e+t*cfg.NExperts] *= inv
		}
		// top-k (small k, simple selection)
		for k := 0; k < cfg.NExpertsUsed; k++ {
			best := -1
			for e := 0; e < cfg.NExperts; e++ {
				used := false
				for j := 0; j < k; j++ {
					if indices[j] == e {
						used = true
						break
					}
				}
				if used {
					continue
				}
				if best < 0 || logits.F32[e+t*cfg.NExperts] > logits.F32[best+t*cfg.NExperts] {
					best = e
				}
			}
			indices[k] = best
			weights[k] = logits.F32[best+t*cfg.NExperts]
		}
		if cfg.NormTopKProb {
			sum = 0
			for k := range weights {
				sum += weights[k]
			}
			if sum != 0 {
				for k := range weights {
					weights[k] /= sum
				}
			}
		}
		xcol := &compute.Tensor{Dims: []int{cfg.NEmbd, 1}, F32: x.F32[t*cfg.NEmbd : (t+1)*cfg.NEmbd]}
		for k, e := range indices {
			expert, err := m.routedExpert(lw, e, xcol)
			if err != nil {
				return nil, err
			}
			w := weights[k]
			for d := 0; d < cfg.NEmbd; d++ {
				out.F32[d+t*cfg.NEmbd] += expert.F32[d] * w
			}
		}
	}
	return out, nil
}

func (m *Model) swiglu(gate, up, down *Weight, x *compute.Tensor) (*compute.Tensor, error) {
	g, err := m.mm(gate, x)
	if err != nil {
		return nil, err
	}
	u, err := m.mm(up, x)
	if err != nil {
		return nil, err
	}
	siluInto(g)
	act, err := compute.Mul(g, u)
	if err != nil {
		return nil, err
	}
	return m.mm(down, act)
}

func (m *Model) routedExpert(lw *LayerWeights, e int, x *compute.Tensor) (*compute.Tensor, error) {
	if e < 0 || e >= len(lw.FfnGateExpsV) {
		return nil, fmt.Errorf("qwen4: expert %d out of range", e)
	}
	return m.swiglu(lw.FfnGateExpsV[e], lw.FfnUpExpsV[e], lw.FfnDownExpsV[e], x)
}

// pleLayer implements the Qwen4 per-layer n-gram embedding and dilated conv.
func (m *Model) pleLayer(lw *LayerWeights, hidden *compute.Tensor, tokens []int32, st *State) error {
	cfg := m.Cfg
	T := hidden.Ne(2)
	ids, err := m.pleIndices(tokens, st)
	if err != nil {
		return err
	}
	emb, err := m.W.PLETableGather(ids)
	if err != nil {
		return err
	}
	// GetRows returns [head_dim, n_heads*T] in token-major order, which is the
	// same flat layout as [n_embd, T].
	emb = &compute.Tensor{Dims: []int{cfg.NEmbd, T}, Type: emb.Type, F32: emb.F32}

	key, err := m.mm(lw.PLEKey, emb) // [hc*n_embd, T]
	if err != nil {
		return err
	}
	value, err := m.mm(lw.PLEValue, emb) // [n_embd, T]
	if err != nil {
		return err
	}
	key = groupNorm(reshapeHC(key, cfg, T), lw.PLENormKey, cfg)
	query := groupNorm(hidden, lw.PLENormQry, cfg)

	gated := compute.NewF32(cfg.NEmbd, cfg.HC, T)
	for t := 0; t < T; t++ {
		for s := 0; s < cfg.HC; s++ {
			var dot float32
			for d := 0; d < cfg.NEmbd; d++ {
				idx := d + s*cfg.NEmbd + t*cfg.NEmbd*cfg.HC
				dot += key.F32[idx] * query.F32[idx]
			}
			dot /= float32(math.Sqrt(float64(cfg.NEmbd)))
			mag := float32(math.Sqrt(math.Max(math.Abs(float64(dot)), 1e-6)))
			g := compute.Sigmoid(float32(math.Copysign(float64(mag), float64(dot))))
			for d := 0; d < cfg.NEmbd; d++ {
				idx := d + s*cfg.NEmbd + t*cfg.NEmbd*cfg.HC
				gated.F32[idx] = value.F32[d+t*cfg.NEmbd] * g
			}
		}
	}
	normed := groupNorm(gated, lw.PLENormConv, cfg)

	// Causal depthwise conv, dilated by the n-gram size.
	hist := (cfg.PLEConvKernel - 1) * cfg.PLENgram
	hcWidth := cfg.HCWidth()
	padded := compute.NewF32(hist+T, hcWidth)
	for row := 0; row < hist; row++ {
		copy(padded.F32[row*hcWidth:(row+1)*hcWidth], st.PLEConv[row*hcWidth:(row+1)*hcWidth])
	}
	for t := 0; t < T; t++ {
		for c := 0; c < hcWidth; c++ {
			padded.F32[(hist+t)*hcWidth+c] = normed.F32[(t*hcWidth)+c]
		}
	}
	conv := compute.NewF32(hcWidth, T)
	kern := cfg.PLEConvKernel
	dil := cfg.PLENgram
	w := lw.PLEConv1d.F32
	for t := 0; t < T; t++ {
		for c := 0; c < hcWidth; c++ {
			var sum float32
			for i := 0; i < kern; i++ {
				// out[t] uses inputs t-(kern-1-i)*dil
				src := hist + t - (kern-1-i)*dil
				if src < 0 {
					continue
				}
				sum += padded.F32[(src)*hcWidth+c] * w[c*kern+i]
			}
			conv.F32[c+t*hcWidth] = sum
		}
	}
	siluInto(conv)
	for i := range hidden.F32 {
		// gated and conv are [n_embd, hc, T], same layout as hidden.
		hidden.F32[i] += gated.F32[i] + conv.F32[i]
	}
	// Update the conv history with the last `hist` rows of normed.
	total := hist + T
	for row := 0; row < hist; row++ {
		src := total - hist + row
		copy(st.PLEConv[row*hcWidth:(row+1)*hcWidth], padded.F32[src*hcWidth:(src+1)*hcWidth])
	}
	return nil
}

// pleIndices computes the 16 head indices per token.
func (m *Model) pleIndices(tokens []int32, st *State) ([]int32, error) {
	cfg := m.Cfg
	heads := cfg.NgramHeads()
	offsets, sizes, err := cfg.PLEHeadRange()
	if err != nil {
		return nil, err
	}
	if len(cfg.PLEMultipliers) < cfg.PLENgram {
		return nil, fmt.Errorf("qwen4: PLE multipliers missing")
	}
	T := len(tokens)
	out := make([]int32, T*heads)
	prev0, prev1 := st.PLEPrev[0], st.PLEPrev[1]
	for t := 0; t < T; t++ {
		cur := tokens[t]
		ctx := [3]int32{cfg.PLEEOS, cfg.PLEEOS, cfg.PLEEOS}
		ctx[0] = cur
		ctx[1] = prev0
		ctx[2] = prev1
		for s := 1; s < cfg.PLENgram; s++ {
			// EOS in the window resets everything at or before it.
			if ctx[s] == cfg.PLEEOS {
				for j := s; j < cfg.PLENgram; j++ {
					ctx[j] = cfg.PLEEOS
				}
				break
			}
		}
		for n := 2; n <= cfg.PLENgram; n++ {
			mixed := uint64(uint32(ctx[0])) * cfg.PLEMultipliers[0]
			for j := 1; j < n; j++ {
				mixed ^= uint64(uint32(ctx[j])) * cfg.PLEMultipliers[j]
			}
			base := (n - 2) * cfg.PLEHeadsPerNgram
			for g := 0; g < cfg.PLEHeadsPerNgram; g++ {
				h := base + g
				if h >= len(offsets) || h >= len(sizes) || sizes[h] == 0 {
					continue
				}
				out[t*heads+h] = int32(mixed%sizes[h] + offsets[h])
			}
		}
		prev1, prev0 = prev0, cur
	}
	st.PLEPrev[0], st.PLEPrev[1] = prev0, prev1
	return out, nil
}

func reshapeHC(x *compute.Tensor, cfg *Config, T int) *compute.Tensor {
	return &compute.Tensor{Dims: []int{cfg.NEmbd, cfg.HC, T}, Type: x.Type, F32: x.F32}
}

// appendKV appends k/v [hd,nKV,T] to a host cache and returns the full arrays.
func appendKV(c *kvCache, k, v *compute.Tensor, hd, nKV, T int) (*compute.Tensor, *compute.Tensor, int) {
	c.k = append(c.k, k.F32...)
	c.v = append(c.v, v.F32...)
	c.length += T
	kc := &compute.Tensor{Dims: []int{hd, nKV, c.length}, F32: c.k}
	vc := &compute.Tensor{Dims: []int{hd, nKV, c.length}, F32: c.v}
	return kc, vc, c.length
}

// splitMergedRows splits a merged projection [first | second] stored as
// [first+second, T] into two contiguous [first,T] and [second,T] tensors.
func splitMergedRows(x *compute.Tensor, first, second, T int) (*compute.Tensor, *compute.Tensor) {
	a := compute.NewF32(first, T)
	b := compute.NewF32(second, T)
	stride := first + second
	for t := 0; t < T; t++ {
		copy(a.F32[t*first:(t+1)*first], x.F32[t*stride:t*stride+first])
		copy(b.F32[t*second:(t+1)*second], x.F32[t*stride+first:t*stride+stride])
	}
	return a, b
}

func reshape3(x *compute.Tensor, d, h, t int) (*compute.Tensor, error) {
	if x.NumElements() != d*h*t {
		return nil, fmt.Errorf("qwen4: reshape %v to [%d %d %d]", x.Dims, d, h, t)
	}
	return &compute.Tensor{Dims: []int{d, h, t}, Type: x.Type, F32: x.F32}, nil
}

func gatherHeads(convOut *compute.Tensor, offset, headDim, nHead, T, convDim int) (*compute.Tensor, error) {
	out := compute.NewF32(headDim, nHead, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nHead; hh++ {
			base := offset + hh*headDim
			for d := 0; d < headDim; d++ {
				out.F32[d+hh*headDim+t*(nHead*headDim)] = convOut.F32[(base+d)+t*convDim]
			}
		}
	}
	return out, nil
}

func repeatHeads(x *compute.Tensor, headDim, nIn, nOut, T int) *compute.Tensor {
	out := compute.NewF32(headDim, nOut, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nOut; hh++ {
			src := hh % nIn
			for d := 0; d < headDim; d++ {
				out.F32[d+hh*headDim+t*(nOut*headDim)] = x.F32[d+src*headDim+t*(nIn*headDim)]
			}
		}
	}
	return out
}

func siluInto(x *compute.Tensor) {
	for i := range x.F32 {
		x.F32[i] = compute.Silu(x.F32[i])
	}
}

func sigmoidInto(x *compute.Tensor) {
	for i := range x.F32 {
		x.F32[i] = compute.Sigmoid(x.F32[i])
	}
}

func scaleInto(x *compute.Tensor, s float32) {
	for i := range x.F32 {
		x.F32[i] *= s
	}
}

func softplus(x float32) float32 {
	return float32(math.Log1p(math.Exp(float64(x))))
}

// PLEIndices computes the PLE table indices for a standalone token sequence
// starting from the beginning of a conversation (EOS history).
func PLEIndices(cfg *Config, tokens []int32) ([]int32, error) {
	ids, _, err := PLEIndicesFrom(cfg, tokens, nil)
	return ids, err
}

// PLEIndicesFrom computes PLE indices continuing from the previous two token
// ids (prev[0] is the most recent). It returns the updated history for the
// next chunk.
func PLEIndicesFrom(cfg *Config, tokens []int32, prev []int32) ([]int32, []int32, error) {
	m := &Model{Cfg: cfg}
	st := &State{PLEPrev: []int32{cfg.PLEEOS, cfg.PLEEOS}}
	if len(prev) >= 2 {
		st.PLEPrev[0], st.PLEPrev[1] = prev[0], prev[1]
	}
	ids, err := m.pleIndices(tokens, st)
	if err != nil {
		return nil, nil, err
	}
	return ids, append([]int32(nil), st.PLEPrev...), nil
}

// ForwardMTP runs the trailing next-token-prediction block on one token and
// the previous hyper-connection residual [n_embd, hc, 1]. The caller owns st
// and must use a separate state from the trunk.
func (m *Model) ForwardMTP(token int32, prevHC *compute.Tensor, position int32, st *State) (*ForwardResult, error) {
	cfg := m.Cfg
	if m.W.MTP == nil {
		return nil, fmt.Errorf("qwen4: model has no MTP block")
	}
	if st == nil {
		st = NewState(cfg)
	}
	hc := cfg.HC
	if prevHC == nil || len(prevHC.F32) != cfg.NEmbd*hc {
		return nil, fmt.Errorf("qwen4: MTP previous hidden must be n_embd*hc=%d values", cfg.NEmbd*hc)
	}
	emb, err := m.W.TokenEmbd.GetRows([]int32{token})
	if err != nil {
		return nil, err
	}
	e := compute.RMSNorm(emb, m.W.MTPEnorm, cfg.RmsEps)
	flat := &compute.Tensor{Dims: []int{cfg.NEmbd * hc, 1}, F32: prevHC.F32}
	hn := compute.RMSNorm(flat, m.W.MTPHnorm, cfg.RmsEps)
	// One eh_proj per stream: concat(e_norm, h_norm_stream) -> n_embd.
	x := compute.NewF32(cfg.NEmbd, cfg.HC, 1)
	cat := compute.NewF32(cfg.NEmbd*2, 1)
	for s := 0; s < hc; s++ {
		copy(cat.F32[:cfg.NEmbd], e.F32)
		copy(cat.F32[cfg.NEmbd:], hn.F32[s*cfg.NEmbd:(s+1)*cfg.NEmbd])
		proj, err := m.mm(m.W.MTPEhProj, cat)
		if err != nil {
			return nil, err
		}
		copy(x.F32[s*cfg.NEmbd:(s+1)*cfg.NEmbd], proj.F32[:cfg.NEmbd])
	}
	lw := m.W.MTP
	mixed, inject, err := m.hcMix(x, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
	if err != nil {
		return nil, err
	}
	out, err := m.fullAttn(lw, mixed, []int32{position}, st, cfg.MTPLayer)
	if err != nil {
		return nil, err
	}
	hcCombine(x, out, inject, cfg)
	mixed, inject, err = m.hcMix(x, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject)
	if err != nil {
		return nil, err
	}
	out, err = m.moe(lw, mixed)
	if err != nil {
		return nil, err
	}
	hcCombine(x, out, inject, cfg)
	nextN := x
	final, _, err := m.hcMix(x, m.W.MTPHCHeadNorm, m.W.MTPHCHeadDown, m.W.MTPHCHeadUp, nil)
	if err != nil {
		return nil, err
	}
	logits, err := m.mm(m.W.Output, final)
	if err != nil {
		return nil, err
	}
	return &ForwardResult{Logits: logits, FinalHidden: final, NextN: nextN, State: st}, nil
}

// expandStreams replicates one [n,T] tensor across the hyper-connection streams.
func expandStreams(x *compute.Tensor, hc int) *compute.Tensor {
	n, T := x.Ne(0), x.Ne(1)
	out := compute.NewF32(n, hc, T)
	for t := 0; t < T; t++ {
		src := x.F32[t*n : (t+1)*n]
		for s := 0; s < hc; s++ {
			copy(out.F32[s*n+t*n*hc:], src)
		}
	}
	return out
}

// Clone deep-copies a host state so a speculative verification batch can run
// without committing to the live state until the draft prefix is accepted.
func (s *State) Clone() *State {
	if s == nil {
		return nil
	}
	out := &State{
		Conv:    make([][]float32, len(s.Conv)),
		SSM:     make([][]float32, len(s.SSM)),
		KV:      make([]*kvCache, len(s.KV)),
		QSA:     make([]*QSAState, len(s.QSA)),
		PLEPrev: append([]int32(nil), s.PLEPrev...),
		PLEConv: append([]float32(nil), s.PLEConv...),
	}
	for i, v := range s.Conv {
		out.Conv[i] = append([]float32(nil), v...)
	}
	for i, v := range s.SSM {
		out.SSM[i] = append([]float32(nil), v...)
	}
	for i, kv := range s.KV {
		if kv == nil {
			continue
		}
		out.KV[i] = &kvCache{
			k:      append([]float32(nil), kv.k...),
			v:      append([]float32(nil), kv.v...),
			length: kv.length,
		}
	}
	for i, q := range s.QSA {
		if q != nil {
			out.QSA[i] = q.Clone()
		}
	}
	return out
}
