package train

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"sync"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/autograd"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// defaultMTPWeight returns the auxiliary draft-head loss weight. It is 1 by
// default; QWEN4_MTP_WEIGHT=0 gives a trunk-only baseline without changing the
// adapter layout.
func defaultMTPWeight() float32 {
	if v := os.Getenv("QWEN4_MTP_WEIGHT"); v != "" {
		if f, err := strconv.ParseFloat(v, 32); err == nil {
			return float32(f)
		}
	}
	return 1
}

// Qwen4LoRA is the Qwen4 adapter policy. Routed-expert adapters are enabled by
// default, as required for the Qwen4 training path.
func Qwen4LoRA() LoRAConfig {
	return LoRAConfig{
		Rank:  8,
		Alpha: 16,
		Targets: []string{
			"attn_q", "attn_k", "attn_v", "attn_output",
			"indexer_q_proj", "indexer_k_proj",
			"attn_qkv_gate", "ssm_out",
			"ffn_shexp_gate", "ffn_shexp_up", "ffn_shexp_down",
			"ffn_exps_gate", "ffn_exps_up", "ffn_exps_down",
			"nextn_eh_proj", "nextn_hc_head_down", "nextn_hc_head_up",
		},
	}
}

type qwen4LoraEntry struct {
	w       *qwen4.Weight
	l       *LoRA
	name    string
	parent  string
	parentW *qwen4.Weight
	expert  int
	aLeaf   *autograd.Value
	bLeaf   *autograd.Value
	expertW bool
}

// Qwen4Model is the host trainable Qwen4 graph. Base weights stay quantized and
// frozen; F32 LoRA adapters are trained on attention/SSM, the shared expert and
// (by default) every routed expert.
type Qwen4Model struct {
	Cfg     *qwen4.Config
	W       *qwen4.Weights
	LoCfg   LoRAConfig
	entries []*qwen4LoraEntry
	byW     map[*qwen4.Weight]*qwen4LoraEntry
	params  []*compute.Tensor

	ovOnce   sync.Once
	ovIndex  *qwen4OverrideIndex
	mergeBuf []byte

	// Backend, when set, offloads the frozen base matmuls (including expert
	// forward/backward) to Vulkan while the autograd graph stays on the host.
	Backend    compute.Backend
	devWeights map[*qwen4.Weight]compute.Buffer
	devMu      sync.Mutex

	// MTPWeight scales the auxiliary MTP draft-head loss. NewQwen4Model sets it
	// to 1; set it to 0 to train the trunk only.
	MTPWeight float32
}

func NewQwen4Model(cfg *qwen4.Config, w *qwen4.Weights, loCfg LoRAConfig, seed uint64) *Qwen4Model {
	m := &Qwen4Model{Cfg: cfg, W: w, LoCfg: loCfg, byW: map[*qwen4.Weight]*qwen4LoraEntry{}, MTPWeight: defaultMTPWeight()}
	add := func(w *qwen4.Weight, name, parent string, parentW *qwen4.Weight, expert int, expertW bool) {
		if w == nil {
			return
		}
		seed++
		e := &qwen4LoraEntry{w: w, name: name, parent: parent, parentW: parentW, expert: expert, expertW: expertW,
			l: NewLoRA(seed, w.In(), w.Out(), loCfg.Rank, loCfg.Alpha)}
		m.entries = append(m.entries, e)
		m.byW[w] = e
		m.params = append(m.params, e.l.A, e.l.B)
	}
	for il := 0; il < cfg.NLayer; il++ {
		lw := &w.Layers[il]
		for _, tw := range qwen4TargetWeights(lw, cfg.IsRecurrent(il), loCfg.Targets, il) {
			add(tw.w, tw.name, tw.parent, tw.parentW, tw.expert, tw.expertW)
		}
	}
	if w.MTP != nil {
		il := cfg.MTPLayer
		for _, tw := range qwen4TargetWeights(w.MTP, false, loCfg.Targets, il) {
			add(tw.w, tw.name, tw.parent, tw.parentW, tw.expert, tw.expertW)
		}
		nextn := func(target, suffix string, weight *qwen4.Weight) {
			if !hasLoRATarget(loCfg.Targets, target) {
				return
			}
			name := fmt.Sprintf("blk.%d.%s.weight", il, suffix)
			add(weight, name, name, weight, -1, false)
		}
		nextn("nextn_eh_proj", "nextn.eh_proj", w.MTPEhProj)
		nextn("nextn_hc_head_down", "nextn.hc_head_down", w.MTPHCHeadDown)
		nextn("nextn_hc_head_up", "nextn.hc_head_up", w.MTPHCHeadUp)
	}
	return m
}

func hasLoRATarget(targets []string, s string) bool {
	for _, t := range targets {
		if t == s {
			return true
		}
	}
	return false
}

type qwen4NamedWeight struct {
	name    string
	parent  string
	parentW *qwen4.Weight
	expert  int
	expertW bool
	w       *qwen4.Weight
}

func qwen4TargetWeights(lw *qwen4.LayerWeights, recurrent bool, targets []string, il int) []qwen4NamedWeight {
	has := func(s string) bool { return hasLoRATarget(targets, s) }
	blk := func(s string) string { return fmt.Sprintf("blk.%d.%s.weight", il, s) }
	var out []qwen4NamedWeight
	add := func(name string, w *qwen4.Weight) {
		if w != nil {
			out = append(out, qwen4NamedWeight{name: blk(name), parent: blk(name), parentW: w, w: w})
		}
	}
	if recurrent {
		add("attn_qkv_gate", lw.AttnQKVGate)
		add("ssm_out", lw.SSMOut)
	} else {
		add("attn_q", lw.AttnQ)
		add("attn_k", lw.AttnK)
		add("attn_v", lw.AttnV)
		add("attn_output", lw.AttnOutput)
		if has("indexer_q_proj") && lw.IndexerQProj != nil {
			add("indexer.q_proj", lw.IndexerQProj)
		}
		if has("indexer_k_proj") && lw.IndexerKProj != nil {
			add("indexer.k_proj", lw.IndexerKProj)
		}
	}
	if has("ffn_shexp_gate") {
		add("ffn_gate_shexp", lw.FfnGateShexp)
	}
	if has("ffn_shexp_up") {
		add("ffn_up_shexp", lw.FfnUpShexp)
	}
	if has("ffn_shexp_down") {
		add("ffn_down_shexp", lw.FfnDownShexp)
	}

	if has("ffn_exps_gate") || has("ffn_exps_up") || has("ffn_exps_down") {
		n := len(lw.FfnGateExpsV)
		if n > len(lw.FfnUpExpsV) {
			n = len(lw.FfnUpExpsV)
		}
		if n > len(lw.FfnDownExpsV) {
			n = len(lw.FfnDownExpsV)
		}
		for e := 0; e < n; e++ {
			base := fmt.Sprintf("blk.%d.", il)
			if has("ffn_exps_gate") && lw.FfnGateExpsV[e] != nil {
				out = append(out, qwen4NamedWeight{
					name: base + fmt.Sprintf("ffn_gate_exps.weight#%d", e), parent: base + "ffn_gate_exps.weight",
					parentW: lw.FfnGateExps, expert: e, expertW: true, w: lw.FfnGateExpsV[e],
				})
			}
			if has("ffn_exps_up") && lw.FfnUpExpsV[e] != nil {
				out = append(out, qwen4NamedWeight{
					name: base + fmt.Sprintf("ffn_up_exps.weight#%d", e), parent: base + "ffn_up_exps.weight",
					parentW: lw.FfnUpExps, expert: e, expertW: true, w: lw.FfnUpExpsV[e],
				})
			}
			if has("ffn_exps_down") && lw.FfnDownExpsV[e] != nil {
				out = append(out, qwen4NamedWeight{
					name: base + fmt.Sprintf("ffn_down_exps.weight#%d", e), parent: base + "ffn_down_exps.weight",
					parentW: lw.FfnDownExps, expert: e, expertW: true, w: lw.FfnDownExpsV[e],
				})
			}
		}
	}
	return out
}

type qwen4GPUWeight struct {
	m *Qwen4Model
	w *qwen4.Weight
}

func (g qwen4GPUWeight) In() int  { return g.w.In() }
func (g qwen4GPUWeight) Out() int { return g.w.Out() }

func (g qwen4GPUWeight) MatMul(x *compute.Tensor) (*compute.Tensor, error) {
	wb, err := g.m.deviceWeight(g.w)
	if err != nil {
		return nil, err
	}
	xb, err := g.m.Backend.Upload(x)
	if err != nil {
		return nil, err
	}
	defer g.m.Backend.Free(xb)
	ob, err := g.m.Backend.MatMulWeight(wb, xb)
	if err != nil {
		return nil, err
	}
	defer g.m.Backend.Free(ob)
	return g.m.Backend.Download(ob)
}

func (g qwen4GPUWeight) MatMulTranspose(dY *compute.Tensor) (*compute.Tensor, error) {
	wb, err := g.m.deviceWeight(g.w)
	if err != nil {
		return nil, err
	}
	db, err := g.m.Backend.Upload(dY)
	if err != nil {
		return nil, err
	}
	defer g.m.Backend.Free(db)
	ob, err := g.m.Backend.MatMulWeightTranspose(wb, db)
	if err != nil {
		return nil, err
	}
	defer g.m.Backend.Free(ob)
	return g.m.Backend.Download(ob)
}

func (g qwen4GPUWeight) GetRows(indices []int32) (*compute.Tensor, error) {
	return g.w.GetRows(indices)
}

func (m *Qwen4Model) wrap(w *qwen4.Weight) autograd.Weight {
	if m.Backend == nil || w.Typ == quant.TypeBF16 || w.Typ == quant.TypeF16 ||
		int64(w.In())*int64(w.Out()) < 1<<18 {
		return w
	}
	return qwen4GPUWeight{m: m, w: w}
}

func (m *Qwen4Model) deviceWeight(w *qwen4.Weight) (compute.Buffer, error) {
	m.devMu.Lock()
	if m.devWeights == nil {
		m.devWeights = map[*qwen4.Weight]compute.Buffer{}
	}
	if b, ok := m.devWeights[w]; ok {
		m.devMu.Unlock()
		return b, nil
	}
	m.devMu.Unlock()
	b, err := m.Backend.UploadWeight(w.Typ, w.Raw, w.Dims)
	if err != nil {
		return nil, err
	}
	m.devMu.Lock()
	if old, ok := m.devWeights[w]; ok {
		m.devMu.Unlock()
		m.Backend.Free(b)
		return old, nil
	}
	m.devWeights[w] = b
	m.devMu.Unlock()
	return b, nil
}

// FreeDevice releases the cached device weights.
func (m *Qwen4Model) FreeDevice() {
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

// Params returns the trainable adapter tensors (A/B pairs in entry order).
func (m *Qwen4Model) Params() []*compute.Tensor { return m.params }

// Adapters exposes the per-weight adapters.
func (m *Qwen4Model) Adapters() map[*qwen4.Weight]*LoRA {
	out := make(map[*qwen4.Weight]*LoRA, len(m.entries))
	for _, e := range m.entries {
		out[e.w] = e.l
	}
	return out
}

// mm multiplies a frozen weight plus its optional LoRA adapter by x.
func (m *Qwen4Model) mm(w *qwen4.Weight, x *autograd.Value) *autograd.Value {
	y := autograd.VMatMulWeight(m.wrap(w), x)
	if e := m.byW[w]; e != nil {
		u := autograd.VMatMul(e.aLeaf, x)
		upd := autograd.VScale(autograd.VMatMul(e.bLeaf, u), e.l.Scale)
		y = autograd.VAdd(y, upd)
	}
	return y
}

type qwen4Graph struct {
	TrunkLogits *autograd.Value
	MTPLogits   *autograd.Value
	Loss        *autograd.Value
	Leaves      []*autograd.Value
}

func (m *Qwen4Model) build(tokens []int32, targets []int, positions []int32) (*autograd.Value, *autograd.Value, []*autograd.Value) {
	g := m.buildGraph(tokens, targets, positions)
	return g.TrunkLogits, g.Loss, g.Leaves
}

func (m *Qwen4Model) buildGraph(tokens []int32, targets []int, positions []int32) qwen4Graph {
	cfg := m.Cfg
	leaves := make([]*autograd.Value, len(m.params))
	for i, p := range m.params {
		leaves[i] = autograd.Param(p)
	}
	for k, e := range m.entries {
		e.aLeaf = leaves[2*k]
		e.bLeaf = leaves[2*k+1]
	}
	x := autograd.VExpandStreams(autograd.VGetRowsWeight(m.W.TokenEmbd, tokens), cfg.HC)
	for il := 0; il < cfg.NLayer; il++ {
		lw := &m.W.Layers[il]
		if cfg.HasPLE() && il == cfg.PLELayer {
			x = m.ple(lw, x, tokens)
		}
		mixed, inject := m.hcMix(x, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
		var out *autograd.Value
		if cfg.IsRecurrent(il) {
			out = m.linearAttn(lw, mixed)
		} else {
			out = m.fullAttn(lw, mixed, positions)
		}
		x = autograd.VHCCombine(x, out, inject, cfg.HC)

		mixed, inject = m.hcMix(x, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject)
		out = m.moe(lw, mixed)
		x = autograd.VHCCombine(x, out, inject, cfg.HC)
	}
	trunkX := x
	mixed, _ := m.hcMix(trunkX, m.W.OutputHCNorm, m.W.OutputHCDown, m.W.OutputHCUp, nil)
	logits := m.mm(m.W.Output, mixed)
	loss := autograd.VCrossEntropy(logits, targets, -100)
	g := qwen4Graph{TrunkLogits: logits, Loss: loss, Leaves: leaves}
	if m.W.MTP != nil && m.MTPWeight > 0 {
		mtpLogits := m.mtp(trunkX, tokens, positions)
		mtpLoss := autograd.VCrossEntropy(mtpLogits, targets, -100)
		g.MTPLogits = mtpLogits
		g.Loss = autograd.VAdd(loss, autograd.VScale(mtpLoss, m.MTPWeight))
	}
	return g
}

// mtp builds the trailing draft head. It consumes the pre-head trunk
// hyper-connection residual and is shifted by one token: the previous hidden
// for position t is the trunk residual at t-1 (the expanded embedding for t=0),
// matching Model.ForwardMTP. The target sequence is the trunk's next-token
// target, so the auxiliary loss is a second view of the same tokens.
func (m *Qwen4Model) mtp(x *autograd.Value, tokens []int32, positions []int32) *autograd.Value {
	cfg := m.Cfg
	n, hc := cfg.NEmbd, cfg.HC
	T := x.Data.Ne(2)
	first := autograd.VExpandStreams(autograd.VGetRowsWeight(m.W.TokenEmbd, []int32{tokens[0]}), hc)
	prev := autograd.VStreamShift(x, first, n, hc)
	e := autograd.VRMSNorm(autograd.VGetRowsWeight(m.W.TokenEmbd, tokens), m.W.MTPEnorm, cfg.RmsEps)
	hn := autograd.VReshape(
		autograd.VRMSNorm(autograd.VReshape(prev, hc*n, T), m.W.MTPHnorm, cfg.RmsEps),
		n, hc, T,
	)
	cat := autograd.VConcatEH(e, hn, n, hc)
	flat := autograd.VReshape(cat, 2*n, hc*T)
	cur := autograd.VReshape(m.mm(m.W.MTPEhProj, flat), n, hc, T)

	lw := m.W.MTP
	mixed, inject := m.hcMix(cur, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject)
	out := m.fullAttn(lw, mixed, positions)
	cur = autograd.VHCCombine(cur, out, inject, hc)

	mixed, inject = m.hcMix(cur, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject)
	out = m.moe(lw, mixed)
	cur = autograd.VHCCombine(cur, out, inject, hc)

	final, _ := m.hcMix(cur, m.W.MTPHCHeadNorm, m.W.MTPHCHeadDown, m.W.MTPHCHeadUp, nil)
	return m.mm(m.W.Output, final)
}

func (m *Qwen4Model) hcMix(x *autograd.Value, normW []float32, down, up, inject *qwen4.Weight) (*autograd.Value, *autograd.Value) {
	cfg := m.Cfg
	T := x.Data.Ne(2)
	xn := autograd.VGroupNorm(x, normW, cfg.HC, cfg.RmsEps)
	xf := autograd.VReshape(xn, cfg.HCWidth(), T)
	lo := autograd.VScale(m.mm(down, xf), 1/float32(cfg.HC))
	lo = autograd.VSilu(lo)
	gate := autograd.VSigmoid(m.mm(up, lo))
	gate3 := autograd.VReshape(gate, cfg.NEmbd, cfg.HC, T)
	mixed := autograd.VMeanStreams(autograd.VMul(gate3, xn), cfg.HC)
	if inject == nil {
		return mixed, nil
	}
	inj := autograd.VScale(autograd.VSigmoid(autograd.VScale(m.mm(inject, xf), 1/float32(cfg.HC))), 2)
	return mixed, inj
}

func (m *Qwen4Model) ple(lw *qwen4.LayerWeights, x *autograd.Value, tokens []int32) *autograd.Value {
	cfg := m.Cfg
	T := x.Data.Ne(2)
	ids, err := qwen4.PLEIndices(cfg, tokens)
	if err != nil {
		panic(err)
	}
	emb := autograd.VReshape(autograd.VGetRowsWeight(m.W.PLETable, ids), cfg.NEmbd, T)
	key := autograd.VReshape(m.mm(lw.PLEKey, emb), cfg.NEmbd, cfg.HC, T)
	value := m.mm(lw.PLEValue, emb)
	key = autograd.VGroupNorm(key, lw.PLENormKey, cfg.HC, cfg.RmsEps)
	query := autograd.VGroupNorm(x, lw.PLENormQry, cfg.HC, cfg.RmsEps)
	s := autograd.VScale(autograd.VDotStreams(key, query, cfg.HC), 1/float32(math.Sqrt(float64(cfg.NEmbd))))
	gate := autograd.VSigmoid(autograd.VSignedSqrt(s))
	gated := autograd.VMul(autograd.VExpandStreams(value, cfg.HC), autograd.VReplicateFeatures(gate, cfg.HC, cfg.NEmbd))
	normed := autograd.VGroupNorm(gated, lw.PLENormConv, cfg.HC, cfg.RmsEps)
	flat := autograd.VReshape(normed, cfg.HCWidth(), T)
	conv := autograd.VSilu(autograd.VDilatedConv(flat, lw.PLEConv1d.F32, cfg.PLEConvKernel, cfg.PLENgram, cfg.HCWidth(), T))
	conv = autograd.VReshape(conv, cfg.NEmbd, cfg.HC, T)
	return autograd.VAdd(x, autograd.VAdd(gated, conv))
}

func (m *Qwen4Model) fullAttn(lw *qwen4.LayerWeights, h *autograd.Value, positions []int32) *autograd.Value {
	cfg := m.Cfg
	hd := cfg.HeadDim
	T := h.Data.Ne(1)
	qg := m.mm(lw.AttnQ, h)
	q, gate := autograd.VSplitQG(qg, hd, cfg.NHead, T)
	k := m.mm(lw.AttnK, h)
	v := m.mm(lw.AttnV, h)
	q = autograd.VRMSNorm(q, lw.AttnQNorm, cfg.RmsEps)
	kn := autograd.VRMSNorm(autograd.VReshape(k, hd, cfg.NHeadKV, T), lw.AttnKNorm, cfg.RmsEps)
	vn := autograd.VReshape(v, hd, cfg.NHeadKV, T)
	q = autograd.VRoPENeoX(q, positions, cfg.RopeTheta, cfg.NRot)
	kn = autograd.VRoPENeoX(kn, positions, cfg.RopeTheta, cfg.NRot)
	scale := float32(1 / math.Sqrt(float64(hd)))
	attn := autograd.VAttention(q, kn, vn, cfg.NHead, cfg.NHeadKV, scale, true)
	attn = autograd.VMul(attn, autograd.VSigmoid(gate))
	flat := autograd.VReshape(attn, cfg.NHead*hd, T)
	return m.mm(lw.AttnOutput, flat)
}

func (m *Qwen4Model) linearAttn(lw *qwen4.LayerWeights, h *autograd.Value) *autograd.Value {
	cfg := m.Cfg
	T := h.Data.Ne(1)
	headVDim := cfg.HeadVDim()
	nV := cfg.DtRank
	nK := cfg.GroupCount
	headKDim := cfg.DState
	convDim := cfg.ConvDim()
	valueDim := cfg.ValueDim()

	qkvz := m.mm(lw.AttnQKVGate, h)
	qkv, z := autograd.VSplitMergedRows(qkvz, convDim, valueDim, T)
	ba := m.mm(lw.SSMBetaAlpha, h)
	betaRaw, alpha := autograd.VSplitMergedRows(ba, nV, nV, T)
	beta := autograd.VSigmoid(betaRaw)
	dtT := compute.NewF32(nV, T)
	aT := compute.NewF32(nV, T)
	for t := 0; t < T; t++ {
		for hh := 0; hh < nV; hh++ {
			dtT.F32[hh+t*nV] = lw.SSMDt[hh]
			aT.F32[hh+t*nV] = lw.SSMA[hh]
		}
	}
	gate := autograd.VMul(autograd.VSoftplus(autograd.VAdd(alpha, autograd.Const(dtT))), autograd.Const(aT))
	gate = autograd.VReshape(gate, 1, nV, T)
	betaT := autograd.VReshape(beta, 1, nV, T)

	convIn := autograd.VConvInput(qkv, cfg.DConv, convDim, T)
	convOut := autograd.VSilu(autograd.VSSMConv(convIn, autograd.Const(lw.SSMConv1d)))
	q := autograd.VGatherHeads(convOut, 0, headKDim, nK, T, convDim)
	k := autograd.VGatherHeads(convOut, cfg.KeyDim(), headKDim, nK, T, convDim)
	v := autograd.VGatherHeads(convOut, 2*cfg.KeyDim(), headVDim, nV, T, convDim)
	q = autograd.VL2Norm(q, 1e-6)
	k = autograd.VL2Norm(k, 1e-6)
	q = autograd.VRepeatHeads(q, headKDim, nK, nV, T)
	k = autograd.VRepeatHeads(k, headKDim, nK, nV, T)

	state := autograd.Const(compute.NewF32(headVDim, headVDim, nV))
	out, _ := autograd.VGatedDeltaNet(q, k, v, gate, betaT, state)
	norm := autograd.VRMSNorm(out, lw.SSMNorm, cfg.RmsEps)
	zr := autograd.VReshape(z, headVDim, nV, T)
	gated := autograd.VMul(norm, autograd.VSigmoid(zr))
	flat := autograd.VReshape(gated, valueDim, T)
	return m.mm(lw.SSMOut, flat)
}

func (m *Qwen4Model) moe(lw *qwen4.LayerWeights, x *autograd.Value) *autograd.Value {
	cfg := m.Cfg
	T := x.Data.Ne(1)
	nExp := cfg.NExperts
	k := cfg.NExpertsUsed
	router := m.mm(lw.FfnGateInp, x).Data
	probs := make([]float32, nExp*T)
	copy(probs, router.F32)
	weights := make([][]float32, T)
	indices := make([][]int, T)
	for t := 0; t < T; t++ {
		max := float32(math.Inf(-1))
		for e := 0; e < nExp; e++ {
			if v := probs[e+t*nExp]; v > max {
				max = v
			}
		}
		var sum float32
		for e := 0; e < nExp; e++ {
			v := float32(math.Exp(float64(probs[e+t*nExp] - max)))
			probs[e+t*nExp] = v
			sum += v
		}
		for e := 0; e < nExp; e++ {
			probs[e+t*nExp] /= sum
		}
		weights[t] = make([]float32, k)
		indices[t] = make([]int, k)
		for j := 0; j < k; j++ {
			best := -1
			for e := 0; e < nExp; e++ {
				used := false
				for q := 0; q < j; q++ {
					if indices[t][q] == e {
						used = true
						break
					}
				}
				if used {
					continue
				}
				if best < 0 || probs[e+t*nExp] > probs[best+t*nExp] {
					best = e
				}
			}
			indices[t][j] = best
			weights[t][j] = probs[best+t*nExp]
		}
		sum = 0
		for j := range weights[t] {
			sum += weights[t][j]
		}
		if sum != 0 {
			for j := range weights[t] {
				weights[t][j] /= sum
			}
		}
	}

	shared := m.mlp(lw.FfnGateShexp, lw.FfnUpShexp, lw.FfnDownShexp, x)
	sgate := autograd.VSigmoid(m.mm(lw.FfnGateInpShexp, x))
	shared = autograd.VMul(shared, autograd.VBroadcastRows1(sgate, cfg.NEmbd))

	cols := make([]*autograd.Value, T)
	for t := 0; t < T; t++ {
		xcol := autograd.VColumn(x, t, cfg.NEmbd)
		var col *autograd.Value
		for j, e := range indices[t] {
			ex := m.expert(lw, e, xcol)
			ex = autograd.VScale(ex, weights[t][j])
			if col == nil {
				col = ex
			} else {
				col = autograd.VAdd(col, ex)
			}
		}
		sc := autograd.VColumn(shared, t, cfg.NEmbd)
		if col == nil {
			col = sc
		} else {
			col = autograd.VAdd(col, sc)
		}
		cols[t] = col
	}
	return autograd.VStackColumns(cols, cfg.NEmbd, T)
}

func (m *Qwen4Model) mlp(gate, up, down *qwen4.Weight, x *autograd.Value) *autograd.Value {
	g := m.mm(gate, x)
	u := m.mm(up, x)
	act := autograd.VMul(autograd.VSilu(g), u)
	return m.mm(down, act)
}

func (m *Qwen4Model) expert(lw *qwen4.LayerWeights, e int, x *autograd.Value) *autograd.Value {
	if e < 0 || e >= len(lw.FfnGateExpsV) {
		return autograd.VScale(x, 0)
	}
	return m.mlp(lw.FfnGateExpsV[e], lw.FfnUpExpsV[e], lw.FfnDownExpsV[e], x)
}

// Overrides merges every adapter into its frozen base and returns the tensor
// replacements keyed by GGUF name. Routed expert views are merged into a copy
// of the parent 3D tensor, so each expert keeps its original quantization type.
type qwen4OverrideIndex struct {
	byName  map[string]*qwen4LoraEntry
	experts map[string][]*qwen4LoraEntry
	parents map[string]*qwen4.Weight
}

func (m *Qwen4Model) overrideIndex() *qwen4OverrideIndex {
	m.ovOnce.Do(func() {
		idx := &qwen4OverrideIndex{
			byName:  make(map[string]*qwen4LoraEntry, len(m.entries)),
			experts: make(map[string][]*qwen4LoraEntry),
			parents: make(map[string]*qwen4.Weight),
		}
		for _, e := range m.entries {
			if e.expertW {
				idx.experts[e.parent] = append(idx.experts[e.parent], e)
				idx.parents[e.parent] = e.parentW
				continue
			}
			idx.byName[e.name] = e
		}
		m.ovIndex = idx
	})
	return m.ovIndex
}

// TensorOverride returns the merged replacement for one GGUF tensor. Expert
// parents are copied and merged one at a time, so a streaming merge never
// retains every parent at once.
func (m *Qwen4Model) TensorOverride(name string) (qwen38.Override, bool, error) {
	idx := m.overrideIndex()
	if e, ok := idx.byName[name]; ok {
		t, raw, err := e.l.MergeToQuant(e.w.Typ, e.w.Raw, e.w.Dims)
		if err != nil {
			return qwen38.Override{}, false, err
		}
		return qwen38.Override{Type: t, Raw: raw}, true, nil
	}
	list := idx.experts[name]
	if len(list) == 0 {
		return qwen38.Override{}, false, nil
	}
	parent := idx.parents[name]
	if parent == nil {
		return qwen38.Override{}, false, fmt.Errorf("train: qwen4: missing parent for %s", name)
	}
	if cap(m.mergeBuf) < len(parent.Raw) {
		m.mergeBuf = make([]byte, len(parent.Raw))
	}
	raw := m.mergeBuf[:len(parent.Raw)]
	copy(raw, parent.Raw)
	size, err := parent.Typ.Size(int64(parent.In()) * int64(parent.Out()))
	if err != nil {
		return qwen38.Override{}, false, err
	}
	for _, e := range list {
		off := int64(e.expert) * size
		if off+size > int64(len(raw)) {
			return qwen38.Override{}, false, fmt.Errorf("train: qwen4: expert %s offset out of range", e.name)
		}
		_, merged, err := e.l.MergeToQuant(e.w.Typ, raw[off:off+size], e.w.Dims)
		if err != nil {
			return qwen38.Override{}, false, err
		}
		copy(raw[off:off+size], merged)
	}
	return qwen38.Override{Type: parent.Typ, Raw: raw}, true, nil
}

func (m *Qwen4Model) Overrides() (map[string]qwen38.Override, error) {
	idx := m.overrideIndex()
	out := make(map[string]qwen38.Override, len(idx.byName)+len(idx.experts))
	for name := range idx.byName {
		ov, ok, err := m.TensorOverride(name)
		if err != nil {
			return nil, err
		}
		if ok {
			ov.Raw = append([]byte(nil), ov.Raw...)
			out[name] = ov
		}
	}
	for name := range idx.experts {
		ov, ok, err := m.TensorOverride(name)
		if err != nil {
			return nil, err
		}
		if ok {
			ov.Raw = append([]byte(nil), ov.Raw...)
			out[name] = ov
		}
	}
	return out, nil
}

// WriteMerged streams a merged GGUF from a shard set. The override provider is
// evaluated per tensor while the writer is streaming, keeping peak memory to
// one merged expert parent at a time.
func (m *Qwen4Model) WriteMerged(base *gguf.Set, outPath string) error {
	return qwen4.RewriteGGUFSetFunc(base, m.TensorOverride, outPath)
}

// Logits returns the forward logits [vocab,T] for a token sequence.
func (m *Qwen4Model) Logits(tokens []int32) *compute.Tensor {
	T := len(tokens)
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	targets := make([]int, T)
	for i := range targets {
		targets[i] = -100
	}
	logits, _, _ := m.build(tokens, targets, positions)
	return logits.Data
}

// MTPLogits returns the draft-head logits [vocab,T] for a token sequence. It is
// used by parity tests and returns nil when the model has no MTP block.
func (m *Qwen4Model) MTPLogits(tokens []int32) *compute.Tensor {
	T := len(tokens)
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	targets := make([]int, T)
	for i := range targets {
		targets[i] = -100
	}
	g := m.buildGraph(tokens, targets, positions)
	if g.MTPLogits == nil {
		return nil
	}
	return g.MTPLogits.Data
}

// ForwardBackward runs forward+backward for one example.
func (m *Qwen4Model) ForwardBackward(ex Example) (float32, []*compute.Tensor, error) {
	T := len(ex.Tokens)
	if T < 2 {
		return 0, nil, fmt.Errorf("train: example has %d tokens, need >= 2", T)
	}
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	targets := make([]int, T)
	for i := range targets {
		targets[i] = -100
	}
	for t := 0; t < T-1; t++ {
		if len(ex.LossMask) == T && !ex.LossMask[t+1] {
			continue
		}
		targets[t] = int(ex.Tokens[t+1])
	}
	_, loss, leaves := m.build(ex.Tokens, targets, positions)
	loss.Backward()
	grads := make([]*compute.Tensor, len(leaves))
	found := false
	for i, l := range leaves {
		if l.Grad != nil {
			grads[i] = l.Grad
			found = true
		}
	}
	if !found {
		return 0, nil, fmt.Errorf("train: no trainable tokens in example")
	}
	return loss.Data.F32[0], grads, nil
}
