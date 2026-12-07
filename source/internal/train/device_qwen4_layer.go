package train

import (
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func humanBytesTrain(v uint64) string {
	const unit = 1024
	if v < unit {
		return fmt.Sprintf("%d B", v)
	}
	div, exp := uint64(unit), 0
	for n := v / unit; n >= unit; n /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.2f %ciB", float64(v)/float64(div), "KMGTPE"[exp])
}

// resetScratch rewinds the backend's temporary arena when supported.
func resetScratch(be compute.Backend) {
	if r, ok := be.(interface{ ResetScratch() }); ok {
		r.ResetScratch()
	}
}

// persistentAllocs runs fn with the scratch arena suspended so buffers it
// creates (gradient accumulators, chunk state) survive ResetScratch.
func persistentAllocs(be compute.Backend, fn func() error) error {
	if s, ok := be.(interface {
		SuspendScratch()
		ResumeScratch()
	}); ok {
		s.SuspendScratch()
		defer s.ResumeScratch()
	}
	return fn()
}

// freeBufs releases every non-nil buffer and clears the handle.
func freeBufs(be compute.Backend, bufs ...*compute.Buffer) {
	for _, b := range bufs {
		if b == nil || *b == nil {
			continue
		}
		be.Free(*b)
		*b = nil
	}
}

// DeviceQwen4Layer assembles the Qwen4 block order:
// PLE? -> HC attn mix -> attention/GDN -> HC combine -> HC ffn mix -> MoE -> HC
// combine. The heavy blocks are device-resident; this layer currently
// orchestrates them through host tensor boundaries.
type DeviceQwen4Layer struct {
	be  compute.Backend
	cfg *qwen4.Config
	il  int

	ple  *DevicePLE
	hcA  *DeviceHCMix
	hcF  *DeviceHCMix
	attn *DeviceQwen4Attention
	gdn  *DeviceQwen4GDN
	moe  *DeviceMoE
}

func NewDeviceQwen4Layer(be compute.Backend, cfg *qwen4.Config, w *qwen4.Weights, il, T int, loCfg LoRAConfig, seed uint64) (*DeviceQwen4Layer, error) {
	lw := &w.Layers[il]
	d := &DeviceQwen4Layer{be: be, cfg: cfg, il: il}
	var err error
	if d.hcA, err = NewDeviceHCMix(be, cfg.NEmbd, cfg.HC, T, lw.HCAttnNorm, lw.HCAttnDown, lw.HCAttnUp, lw.HCAttnInject); err != nil {
		return nil, fmt.Errorf("hc attn: %w", err)
	}
	if d.hcF, err = NewDeviceHCMix(be, cfg.NEmbd, cfg.HC, T, lw.HCFfnNorm, lw.HCFfnDown, lw.HCFfnUp, lw.HCFfnInject); err != nil {
		d.Free()
		return nil, fmt.Errorf("hc ffn: %w", err)
	}
	if cfg.HasPLE() && il == cfg.PLELayer {
		if d.ple, err = NewDevicePLE(be, cfg, lw, T); err != nil {
			d.Free()
			return nil, fmt.Errorf("ple: %w", err)
		}
	}
	if cfg.IsRecurrent(il) {
		if d.gdn, err = NewDeviceQwen4GDN(be, cfg, lw, loCfg, seed+1); err != nil {
			d.Free()
			return nil, fmt.Errorf("gdn: %w", err)
		}
	} else {
		if d.attn, err = NewDeviceQwen4Attention(be, cfg, lw, il, loCfg, seed+1); err != nil {
			d.Free()
			return nil, fmt.Errorf("attention: %w", err)
		}
	}
	if d.moe, err = NewDeviceMoE(be, cfg, lw, T, loCfg, seed+16); err != nil {
		d.Free()
		return nil, fmt.Errorf("moe: %w", err)
	}
	if err := d.assignNames(w, loCfg); err != nil {
		d.Free()
		return nil, err
	}
	return d, nil
}

// devLins returns every adapter in the canonical Qwen4 order used by
// qwen4TargetWeights: token mixer projections, shared expert, routed experts.
func (d *DeviceQwen4Layer) devLins() []*devLin {
	var out []*devLin
	if d.attn != nil {
		a := d.attn
		out = append(out, &a.q, &a.k, &a.v, &a.o)
		if a.hasIndexer {
			out = append(out, &a.indexerQ, &a.indexerK)
		}
	} else if d.gdn != nil {
		g := d.gdn
		out = append(out, &g.qkvz, &g.out)
	}
	out = append(out, &d.moe.sharedGate, &d.moe.sharedUp, &d.moe.sharedDown)
	for e := range d.moe.gateExps {
		out = append(out, &d.moe.gateExps[e], &d.moe.upExps[e], &d.moe.downExps[e])
	}
	return out
}

func (d *DeviceQwen4Layer) assignNames(w *qwen4.Weights, loCfg LoRAConfig) error {
	names := qwen4TargetWeights(&w.Layers[d.il], d.cfg.IsRecurrent(d.il), loCfg.Targets, d.il)
	lins := d.devLins()
	if len(names) != len(lins) {
		return fmt.Errorf("train: Qwen4 device path requires the full LoRA target set: %d names for %d adapters", len(names), len(lins))
	}
	for i := range lins {
		lins[i].name = names[i].name
		lins[i].parentName = names[i].parent
		lins[i].parent = names[i].parentW
		lins[i].expert = names[i].expert
		lins[i].expertW = names[i].expertW
	}
	return nil
}

func (d *DeviceQwen4Layer) SetReplay(on bool) {
	if d.attn != nil {
		d.attn.replay = on
	}
}

// SnapshotChunkState saves the layer's chunk-start recurrent state so a
// checkpoint replay can reproduce the forward without double-applying it.
func (d *DeviceQwen4Layer) SnapshotChunkState() error {
	if d.gdn != nil && d.gdn.chunked {
		if err := d.gdn.SnapshotState(); err != nil {
			return err
		}
	}
	if d.ple != nil && d.ple.chunked {
		d.ple.SnapshotState()
	}
	return nil
}

// RestoreChunkState puts the chunk-start state back before a replay forward.
func (d *DeviceQwen4Layer) RestoreChunkState() error {
	if d.gdn != nil && d.gdn.chunked {
		if err := d.gdn.RestoreState(); err != nil {
			return err
		}
	}
	if d.ple != nil && d.ple.chunked {
		d.ple.RestoreState()
	}
	return nil
}

func (d *DeviceQwen4Layer) Free() {
	if d == nil {
		return
	}
	if d.ple != nil {
		d.ple.Free()
	}
	if d.hcA != nil {
		d.hcA.Free()
	}
	if d.hcF != nil {
		d.hcF.Free()
	}
	if d.attn != nil {
		d.attn.Free()
		d.attn = nil
	}
	if d.gdn != nil {
		d.gdn.Free()
		d.gdn = nil
	}
	if d.moe != nil {
		d.moe.Free()
	}
}

// Release frees the device activations cached by a layer forward. It is safe to
// call more than once.
func (d *DeviceQwen4Layer) Release(c *qwen4LayerCtx) {
	if c == nil {
		return
	}
	if c.attn != nil && d.attn != nil {
		d.attn.releaseCtx(c.attn)
	}
	if c.gdn != nil && d.gdn != nil {
		d.gdn.releaseCtx(c.gdn)
	}
	freeBufs(d.be, &c.mixerIn)
	if d.hcA != nil {
		d.hcA.release()
	}
	if d.hcF != nil {
		d.hcF.release()
	}
	if d.moe != nil {
		d.moe.release()
	}
	if d.ple != nil {
		d.ple.release()
	}
	c.attn, c.gdn = nil, nil
}

type qwen4LayerCtx struct {
	x, x1, x2      *compute.Tensor
	mixedA, mixedF *compute.Tensor
	injA, injF     *compute.Tensor
	y, ffn         *compute.Tensor
	attn           *qwen4AttentionCtx
	gdn            *qwen4GDNCtx
	mixerIn        compute.Buffer
}

type qwen4LayerGrads struct {
	Attn *qwen4AttentionGrads
	GDN  *qwen4GDNGrads
	MoE  *Qwen4MoEGrads
}

func combineHost(res, block, inject *compute.Tensor, hc int) *compute.Tensor {
	n, T := res.Ne(0), res.Ne(2)
	out := compute.NewF32(n, hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			w := inject.F32[s+t*hc]
			for d := 0; d < n; d++ {
				out.F32[d+s*n+t*n*hc] = res.F32[d+s*n+t*n*hc] + block.F32[d+t*n]*w
			}
		}
	}
	return out
}

func combineBackHost(g, block, inject *compute.Tensor, hc int) (dRes, dBlock, dInj *compute.Tensor) {
	n, T := block.Ne(0), block.Ne(1)
	dRes = compute.NewF32(g.Dims...)
	copy(dRes.F32, g.F32)
	dBlock = compute.NewF32(n, T)
	dInj = compute.NewF32(hc, T)
	for s := 0; s < hc; s++ {
		for t := 0; t < T; t++ {
			w := inject.F32[s+t*hc]
			for d := 0; d < n; d++ {
				gv := g.F32[d+s*n+t*n*hc]
				dBlock.F32[d+t*n] += gv * w
				dInj.F32[s+t*hc] += gv * block.F32[d+t*n]
			}
		}
	}
	return
}

func (d *DeviceQwen4Layer) Forward(table *qwen4.Weight, x *compute.Tensor, tokens []int32, positions []int32) (*qwen4LayerCtx, *compute.Tensor, error) {
	ctx := &qwen4LayerCtx{x: x}
	cur := x
	var err error
	phase := os.Getenv("QWEN4_TRACE_PHASE") != ""
	var tPle, tHcA, tMix, tHcF, tMoe time.Duration
	start := time.Now()
	if d.ple != nil {
		ids, err := d.ple.indices(tokens)
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d ple indices: %w", d.il, err)
		}
		emb, err := table.GetRows(ids)
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d ple gather: %w", d.il, err)
		}
		// The table is [ple_head_dim, ids]; multiple PLE heads per token are
		// gathered as extra columns and flattened into [n_embd, T].
		if len(emb.F32) != d.cfg.NEmbd*len(tokens) {
			return nil, nil, fmt.Errorf("layer %d ple gather: got %d values for n_embd*T=%d", d.il, len(emb.F32), d.cfg.NEmbd*len(tokens))
		}
		emb.Dims = []int{d.cfg.NEmbd, len(tokens)}
		cur, err = d.ple.Forward(cur, emb)
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d ple: %w", d.il, err)
		}
		tPle = time.Since(start)
	}
	start = time.Now()
	ctx.mixedA, ctx.injA, err = d.hcA.Forward(cur)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d hc attn: %w", d.il, err)
	}
	tHcA = time.Since(start)
	start = time.Now()
	var y *compute.Tensor
	if d.attn != nil {
		xb, err := d.be.Upload(ctx.mixedA)
		if err != nil {
			return nil, nil, err
		}
		actx, err := d.attn.Forward(xb, positions)
		if err != nil {
			d.be.Free(xb)
			return nil, nil, fmt.Errorf("layer %d attention: %w", d.il, err)
		}
		y, err = d.be.Download(actx.o)
		if err != nil {
			return nil, nil, err
		}
		ctx.attn = actx
		ctx.mixerIn = xb
	} else {
		xb, err := d.be.Upload(ctx.mixedA)
		if err != nil {
			return nil, nil, err
		}
		gctx, err := d.gdn.Forward(xb, positions)
		if err != nil {
			d.be.Free(xb)
			return nil, nil, fmt.Errorf("layer %d gdn: %w", d.il, err)
		}
		y, err = d.be.Download(gctx.y)
		if err != nil {
			return nil, nil, err
		}
		ctx.gdn = gctx
		ctx.mixerIn = xb
	}
	tMix = time.Since(start)
	ctx.y = y
	ctx.x1 = combineHost(cur, y, ctx.injA, d.cfg.HC)
	start = time.Now()
	ctx.mixedF, ctx.injF, err = d.hcF.Forward(ctx.x1)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d hc ffn: %w", d.il, err)
	}
	tHcF = time.Since(start)
	start = time.Now()
	ctx.ffn, err = d.moe.Forward(ctx.mixedF)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d moe: %w", d.il, err)
	}
	tMoe = time.Since(start)
	ctx.x2 = combineHost(ctx.x1, ctx.ffn, ctx.injF, d.cfg.HC)
	if phase {
		fmt.Fprintf(os.Stderr, "layer %d: ple=%s hcA=%s mix=%s hcF=%s moe=%s\n",
			d.il, tPle.Round(time.Millisecond), tHcA.Round(time.Millisecond), tMix.Round(time.Millisecond),
			tHcF.Round(time.Millisecond), tMoe.Round(time.Millisecond))
	}
	return ctx, ctx.x2, nil
}

func (d *DeviceQwen4Layer) Backward(ctx *qwen4LayerCtx, dX2 *compute.Tensor, positions []int32) (*compute.Tensor, *qwen4LayerGrads, error) {
	grads := &qwen4LayerGrads{}
	_, dBlockF, dInjF := combineBackHost(dX2, ctx.ffn, ctx.injF, d.cfg.HC)
	dMixedF, mg, err := d.moe.Backward(dBlockF)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d moe backward: %w", d.il, err)
	}
	grads.MoE = mg
	dX1F, err := d.hcF.Backward(dMixedF, dInjF)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d hc ffn backward: %w", d.il, err)
	}
	dX1 := addHost(dX2, dX1F)
	_, dBlockA, dInjA := combineBackHost(dX1, ctx.y, ctx.injA, d.cfg.HC)
	db, err := d.be.Upload(dBlockA)
	if err != nil {
		return nil, nil, err
	}
	var dMixedAB compute.Buffer
	if d.attn != nil {
		g, err := d.attn.Backward(ctx.attn, db, positions)
		if err != nil {
			d.be.Free(db)
			return nil, nil, fmt.Errorf("layer %d attention backward: %w", d.il, err)
		}
		grads.Attn = g
		dMixedAB = g.DX
	} else {
		g, err := d.gdn.Backward(ctx.gdn, db)
		if err != nil {
			d.be.Free(db)
			return nil, nil, fmt.Errorf("layer %d gdn backward: %w", d.il, err)
		}
		grads.GDN = g
		dMixedAB = g.DX
	}
	d.be.Free(db)
	dMixedA, err := d.be.Download(dMixedAB)
	d.be.Free(dMixedAB)
	if err != nil {
		return nil, nil, err
	}
	dX0A, err := d.hcA.Backward(dMixedA, dInjA)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d hc attn backward: %w", d.il, err)
	}
	dX0 := addHost(dX1, dX0A)
	if d.ple == nil {
		return dX0, grads, nil
	}
	dX, err := d.ple.Backward(dX0)
	if err != nil {
		return nil, nil, fmt.Errorf("layer %d ple backward: %w", d.il, err)
	}
	return dX, grads, nil
}

func addHost(a, b *compute.Tensor) *compute.Tensor {
	out := compute.NewF32(a.Dims...)
	for i := range out.F32 {
		out.F32[i] = a.F32[i] + b.F32[i]
	}
	return out
}

type paramRef struct {
	lin    *devLin
	factor int
	arena  int
	off    int64
	dims   []int
}

// DeviceQwen4Model assembles the trunk and final HC head.
type DeviceQwen4Model struct {
	be         compute.Backend
	cfg        *qwen4.Config
	w          *qwen4.Weights
	layers     []*DeviceQwen4Layer
	hcHead     *DeviceHCMix
	mtp        *DeviceQwen4MTP
	MTPWeight  float32
	outW       compute.Buffer
	ovOnce     sync.Once
	ovIndex    *qwen4DeviceOverrideIndex
	mergeBuf   []byte
	paramArena []compute.Buffer
	paramRefs  []paramRef
	gradBanks  [][]compute.Buffer
	gradViews  []map[*devLin][2]compute.Buffer
	gradUsed   []map[*devLin]bool
	StageBank  int
	StageGrads bool
	// AccumulateGrads adds staged grads into the bank instead of overwriting.
	AccumulateGrads bool
	Checkpoint      bool
	graphT          int
	ChunkSize       int
	chunkResumeAt   int
}

func NewDeviceQwen4Model(be compute.Backend, cfg *qwen4.Config, w *qwen4.Weights, T int, loCfg LoRAConfig, seed uint64) (*DeviceQwen4Model, error) {
	m := &DeviceQwen4Model{be: be, cfg: cfg, w: w, MTPWeight: defaultMTPWeight(), graphT: T}
	var err error
	if m.outW, err = be.UploadWeight(w.Output.Typ, w.Output.Raw, w.Output.Dims); err != nil {
		return nil, err
	}
	for il := 0; il < cfg.NLayer; il++ {
		l, err := NewDeviceQwen4Layer(be, cfg, w, il, T, loCfg, seed+uint64(il)*64)
		if err != nil {
			m.Free()
			return nil, fmt.Errorf("train: layer %d: %w", il, err)
		}
		m.layers = append(m.layers, l)
		// Flush each layer's weight uploads so staging buffers and the copy
		// command buffer do not grow across the whole model.
		if err := be.Sync(); err != nil {
			m.Free()
			return nil, err
		}
	}
	if m.hcHead, err = NewDeviceHCMix(be, cfg.NEmbd, cfg.HC, T, w.OutputHCNorm, w.OutputHCDown, w.OutputHCUp, nil); err != nil {
		m.Free()
		return nil, err
	}
	if w.MTP != nil {
		if m.mtp, err = NewDeviceQwen4MTP(be, cfg, w, T, loCfg, seed+uint64(cfg.NLayer+1)*64); err != nil {
			m.Free()
			return nil, err
		}
		if err := be.Sync(); err != nil {
			m.Free()
			return nil, err
		}
	}
	// Group the tens of thousands of tiny adapter parameter buffers into a few
	// aligned arenas. This keeps the Vulkan heap compact and avoids the severe
	// allocation slowdown seen with one buffer per expert factor.
	if err := m.consolidateAdapters(); err != nil {
		m.Free()
		return nil, err
	}
	if err := m.consolidateGrads(); err != nil {
		m.Free()
		return nil, err
	}
	return m, nil
}

// consolidateGrads allocates the first gradient bank.
func (m *DeviceQwen4Model) consolidateGrads() error {
	if len(m.gradViews) == 0 {
		return m.addGradBank()
	}
	return nil
}

// ensureGradBanks makes sure at least n gradient banks exist.
func (m *DeviceQwen4Model) ensureGradBanks(n int) error {
	for len(m.gradViews) < n {
		if err := m.addGradBank(); err != nil {
			return err
		}
	}
	return nil
}

// addGradBank allocates one aligned arena for adapter gradients and a shared
// view per factor.
func (m *DeviceQwen4Model) addGradBank() error {
	viewer, ok := m.be.(compute.WeightViewBackend)
	if !ok {
		return nil
	}
	nElems := func(dims []int) int {
		n := 1
		for _, d := range dims {
			n *= d
		}
		return n
	}
	type bucket struct{ count, stride int }
	buckets := map[int]*bucket{}
	lins := m.AdapterLins()
	for _, l := range lins {
		for _, dims := range [][]int{l.lora.A.Dims, l.lora.B.Dims} {
			n := nElems(dims)
			b := buckets[n]
			if b == nil {
				bytes := (n*4 + 255) &^ 255
				b = &bucket{stride: bytes / 4}
				buckets[n] = b
			}
			b.count++
		}
	}
	arenas := map[int]compute.Buffer{}
	var bankArenas []compute.Buffer
	for n, b := range buckets {
		arena, err := m.be.Upload(compute.NewF32(b.count * b.stride))
		if err != nil {
			return err
		}
		arenas[n] = arena
		bankArenas = append(bankArenas, arena)
	}
	m.gradBanks = append(m.gradBanks, bankArenas)
	pos := map[int]int{}
	bank := make(map[*devLin][2]compute.Buffer, len(lins))
	for _, l := range lins {
		var views [2]compute.Buffer
		for i, dims := range [][]int{l.lora.A.Dims, l.lora.B.Dims} {
			n := nElems(dims)
			b := buckets[n]
			idx := pos[n]
			pos[n] = idx + 1
			off := int64(idx * b.stride * 4)
			v, err := viewer.WeightView(arenas[n], off, dims)
			if err != nil {
				return err
			}
			views[i] = v
		}
		bank[l] = views
	}
	m.gradViews = append(m.gradViews, bank)
	m.gradUsed = append(m.gradUsed, map[*devLin]bool{})
	return nil
}

// ResetGradBank zeroes a staged gradient bank and clears its used set.
func (m *DeviceQwen4Model) ResetGradBank(bank int) error {
	if bank < 0 || bank >= len(m.gradBanks) {
		return fmt.Errorf("train: gradient bank %d out of range", bank)
	}
	f, ok := m.be.(compute.GradAddBackend)
	if !ok {
		return fmt.Errorf("train: backend lacks in-place gradient fill")
	}
	for _, b := range m.gradBanks[bank] {
		if b != nil {
			if err := f.FillZero(b); err != nil {
				return err
			}
		}
	}
	if bank < len(m.gradUsed) {
		clear(m.gradUsed[bank])
	}
	return nil
}

// GradUsed reports which adapters received a gradient in the given bank.
func (m *DeviceQwen4Model) GradUsed(bank int) map[*devLin]bool {
	if bank < 0 || bank >= len(m.gradUsed) {
		return nil
	}
	return m.gradUsed[bank]
}

// stageGrads copies a layer's freshly allocated gradient buffers into the
// persistent arena and frees the temporaries, then rewrites the layer result to
// point at the shared views.
func (m *DeviceQwen4Model) stageGrads(d *DeviceQwen4Layer, g *qwen4LayerGrads) error {
	pair := func(lin *devLin, a, b *compute.Buffer) error {
		if a == nil || b == nil {
			return nil
		}
		if m.StageBank < 0 || m.StageBank >= len(m.gradViews) {
			return fmt.Errorf("train: gradient stage bank %d out of range", m.StageBank)
		}
		views := m.gradViews[m.StageBank][lin]
		if views[0] == nil {
			return fmt.Errorf("train: missing gradient view")
		}
		if m.AccumulateGrads {
			acc, ok := m.be.(compute.GradAddBackend)
			if !ok {
				return fmt.Errorf("train: backend lacks in-place gradient add")
			}
			if err := acc.AddInto(views[0], *a); err != nil {
				return err
			}
			if err := acc.AddInto(views[1], *b); err != nil {
				return err
			}
		} else {
			if err := m.be.Copy(views[0], *a); err != nil {
				return err
			}
			if err := m.be.Copy(views[1], *b); err != nil {
				return err
			}
		}
		m.be.Free(*a)
		m.be.Free(*b)
		*a, *b = views[0], views[1]
		if m.StageBank < len(m.gradUsed) {
			m.gradUsed[m.StageBank][lin] = true
		}
		return nil
	}
	if g.Attn != nil {
		for _, e := range []struct {
			l    *devLin
			a, b *compute.Buffer
		}{
			{&d.attn.q, &g.Attn.DQ[0], &g.Attn.DQ[1]},
			{&d.attn.k, &g.Attn.DK[0], &g.Attn.DK[1]},
			{&d.attn.v, &g.Attn.DV[0], &g.Attn.DV[1]},
			{&d.attn.o, &g.Attn.DO[0], &g.Attn.DO[1]},
		} {
			if err := pair(e.l, e.a, e.b); err != nil {
				return err
			}
		}
	}
	if g.GDN != nil {
		for _, e := range []struct {
			l    *devLin
			a, b *compute.Buffer
		}{
			{&d.gdn.qkvz, &g.GDN.DQKV[0], &g.GDN.DQKV[1]},
			{&d.gdn.out, &g.GDN.DOUT[0], &g.GDN.DOUT[1]},
		} {
			if err := pair(e.l, e.a, e.b); err != nil {
				return err
			}
		}
	}
	if g.MoE != nil {
		for _, e := range []struct {
			l *devLin
			g *Qwen4LinearGrad
		}{
			{&d.moe.sharedGate, &g.MoE.SharedGate},
			{&d.moe.sharedUp, &g.MoE.SharedUp},
			{&d.moe.sharedDown, &g.MoE.SharedDown},
		} {
			if err := pair(e.l, &e.g.DA, &e.g.DB); err != nil {
				return err
			}
		}
		for i := range g.MoE.GateExps {
			if g.MoE.GateExps[i].DA == nil {
				continue
			}
			if err := pair(&d.moe.gateExps[i], &g.MoE.GateExps[i].DA, &g.MoE.GateExps[i].DB); err != nil {
				return err
			}
			if err := pair(&d.moe.upExps[i], &g.MoE.UpExps[i].DA, &g.MoE.UpExps[i].DB); err != nil {
				return err
			}
			if err := pair(&d.moe.downExps[i], &g.MoE.DownExps[i].DA, &g.MoE.DownExps[i].DB); err != nil {
				return err
			}
		}
		d.moe.FreeGroupedGrads()
	}
	return nil
}

// stageMTPGrads copies the MTP adapter gradients into the persistent bank.
func (m *DeviceQwen4Model) stageMTPGrads(g *qwen4MTPGrads) error {
	if g == nil || m.mtp == nil {
		return nil
	}
	pair := func(lin *devLin, a, b *compute.Buffer) error {
		if a == nil || b == nil || *a == nil || *b == nil {
			return nil
		}
		if m.StageBank < 0 || m.StageBank >= len(m.gradViews) {
			return fmt.Errorf("train: gradient stage bank %d out of range", m.StageBank)
		}
		views := m.gradViews[m.StageBank][lin]
		if views[0] == nil {
			return fmt.Errorf("train: missing gradient view")
		}
		if m.AccumulateGrads {
			acc, ok := m.be.(compute.GradAddBackend)
			if !ok {
				return fmt.Errorf("train: backend lacks in-place gradient add")
			}
			if err := acc.AddInto(views[0], *a); err != nil {
				return err
			}
			if err := acc.AddInto(views[1], *b); err != nil {
				return err
			}
		} else {
			if err := m.be.Copy(views[0], *a); err != nil {
				return err
			}
			if err := m.be.Copy(views[1], *b); err != nil {
				return err
			}
		}
		m.be.Free(*a)
		m.be.Free(*b)
		*a, *b = views[0], views[1]
		if m.StageBank < len(m.gradUsed) {
			m.gradUsed[m.StageBank][lin] = true
		}
		return nil
	}
	if g.Attn != nil {
		a := m.mtp.attn
		for _, e := range []struct {
			l    *devLin
			a, b *compute.Buffer
		}{
			{&a.q, &g.Attn.DQ[0], &g.Attn.DQ[1]},
			{&a.k, &g.Attn.DK[0], &g.Attn.DK[1]},
			{&a.v, &g.Attn.DV[0], &g.Attn.DV[1]},
			{&a.o, &g.Attn.DO[0], &g.Attn.DO[1]},
		} {
			if err := pair(e.l, e.a, e.b); err != nil {
				return err
			}
		}
	}
	if g.MoE != nil {
		for _, e := range []struct {
			l *devLin
			g *Qwen4LinearGrad
		}{
			{&m.mtp.moe.sharedGate, &g.MoE.SharedGate},
			{&m.mtp.moe.sharedUp, &g.MoE.SharedUp},
			{&m.mtp.moe.sharedDown, &g.MoE.SharedDown},
		} {
			if err := pair(e.l, &e.g.DA, &e.g.DB); err != nil {
				return err
			}
		}
		for i := range g.MoE.GateExps {
			if g.MoE.GateExps[i].DA == nil {
				continue
			}
			if err := pair(&m.mtp.moe.gateExps[i], &g.MoE.GateExps[i].DA, &g.MoE.GateExps[i].DB); err != nil {
				return err
			}
			if err := pair(&m.mtp.moe.upExps[i], &g.MoE.UpExps[i].DA, &g.MoE.UpExps[i].DB); err != nil {
				return err
			}
			if err := pair(&m.mtp.moe.downExps[i], &g.MoE.DownExps[i].DA, &g.MoE.DownExps[i].DB); err != nil {
				return err
			}
		}
		m.mtp.moe.FreeGroupedGrads()
	}
	if err := pair(&m.mtp.eh, &g.Eh[0], &g.Eh[1]); err != nil {
		return err
	}
	if err := pair(&m.mtp.head.down, &g.HeadDown[0], &g.HeadDown[1]); err != nil {
		return err
	}
	return pair(&m.mtp.head.up, &g.HeadUp[0], &g.HeadUp[1])
}

// consolidateAdapters replaces each adapter factor buffer with a shared view
// into one of a few large arenas, copying the initialized values first.
func (m *DeviceQwen4Model) consolidateAdapters() error {
	viewer, ok := m.be.(compute.WeightViewBackend)
	if !ok {
		return nil
	}
	type bucket struct{ count, stride int }
	buckets := map[int]*bucket{}
	nElems := func(dims []int) int {
		n := 1
		for _, d := range dims {
			n *= d
		}
		return n
	}
	lins := m.AdapterLins()
	for _, l := range lins {
		for _, dims := range [][]int{l.lora.A.Dims, l.lora.B.Dims} {
			n := nElems(dims)
			b := buckets[n]
			if b == nil {
				bytes := (n*4 + 255) &^ 255
				b = &bucket{stride: bytes / 4}
				buckets[n] = b
			}
			b.count++
		}
	}
	arenas := map[int]compute.Buffer{}
	arenaIdx := map[int]int{}
	for n, b := range buckets {
		arena, err := m.be.Upload(compute.NewF32(b.count * b.stride))
		if err != nil {
			return err
		}
		arenas[n] = arena
		arenaIdx[n] = len(m.paramArena)
		m.paramArena = append(m.paramArena, arena)
	}
	pos := map[int]int{}
	replace := func(l *devLin, old compute.Buffer, dims []int, dst *compute.Buffer, factor int) error {
		n := nElems(dims)
		b := buckets[n]
		idx := pos[n]
		pos[n] = idx + 1
		off := int64(idx * b.stride * 4)
		v, err := viewer.WeightView(arenas[n], off, dims)
		if err != nil {
			return err
		}
		if err := m.be.Copy(v, old); err != nil {
			return err
		}
		m.be.Free(old)
		*dst = v
		m.paramRefs = append(m.paramRefs, paramRef{lin: l, factor: factor, arena: arenaIdx[n], off: off, dims: append([]int(nil), dims...)})
		return nil
	}
	for _, l := range lins {
		if l.groupArena {
			// Routed-expert adapters stay in the DeviceMoE group arenas so the
			// grouped kernels and the optimizer share the same storage.
			continue
		}
		if err := replace(l, l.a, l.lora.A.Dims, &l.a, 0); err != nil {
			return err
		}
		if err := replace(l, l.b, l.lora.B.Dims, &l.b, 1); err != nil {
			return err
		}
	}
	return m.be.Sync()
}

func (m *DeviceQwen4Model) Free() {
	if m == nil {
		return
	}
	for _, l := range m.layers {
		l.Free()
	}
	if m.hcHead != nil {
		m.hcHead.Free()
	}
	if m.mtp != nil {
		m.mtp.Free()
	}
	if m.be != nil && m.outW != nil {
		m.be.Free(m.outW)
	}
	for _, b := range m.paramArena {
		if m.be != nil {
			m.be.Free(b)
		}
	}
	for _, bank := range m.gradBanks {
		for _, b := range bank {
			if m.be != nil {
				m.be.Free(b)
			}
		}
	}
	m.paramArena, m.gradBanks, m.gradViews = nil, nil, nil
}

type qwen4ModelCtx struct {
	layerCtx  []*qwen4LayerCtx
	xs        []*compute.Tensor
	x         *compute.Tensor
	mixed     *compute.Tensor
	hcInput   *compute.Tensor
	mtpCtx    *qwen4MTPCtx
	mtpLogits compute.Buffer
	tokenIDs  []int32
	positions []int32
}

// Checkpoint enables activation checkpointing: the forward keeps only each
// layer's input, and the backward recomputes the layer before differentiating.
func (m *DeviceQwen4Model) SetCheckpoint(on bool) { m.Checkpoint = on }

// SetQSA enables or disables the sparse QSA attention path.
func (m *DeviceQwen4Model) SetQSA(on bool) {
	for _, l := range m.layers {
		if l.attn != nil {
			l.attn.qsaEnabled = on
		}
	}
	if m.mtp != nil && m.mtp.attn != nil {
		m.mtp.attn.qsaEnabled = on
	}
}

func (m *DeviceQwen4Model) forwardLogits(tokens []int32, positions []int32, withMTP bool) (compute.Buffer, *qwen4ModelCtx, error) {
	T := len(tokens)
	emb, err := m.w.TokenEmbd.GetRows(tokens)
	if err != nil {
		return nil, nil, err
	}
	x := compute.NewF32(m.cfg.NEmbd, m.cfg.HC, T)
	for t := 0; t < T; t++ {
		src := emb.F32[t*m.cfg.NEmbd : (t+1)*m.cfg.NEmbd]
		for s := 0; s < m.cfg.HC; s++ {
			copy(x.F32[s*m.cfg.NEmbd+t*m.cfg.NEmbd*m.cfg.HC:], src)
		}
	}
	ctx := &qwen4ModelCtx{x: x}
	cur := x
	for _, l := range m.layers {
		if m.Checkpoint {
			ctx.xs = append(ctx.xs, cur)
			lc, out, err := l.Forward(m.w.PLETable, cur, tokens, positions)
			if err != nil {
				return nil, nil, err
			}
			l.Release(lc)
			if err := m.be.Sync(); err != nil {
				return nil, nil, err
			}
			resetScratch(m.be)
			cur = out
			continue
		}
		lc, out, err := l.Forward(m.w.PLETable, cur, tokens, positions)
		if err != nil {
			return nil, nil, err
		}
		ctx.layerCtx = append(ctx.layerCtx, lc)
		cur = out
	}

	ctx.hcInput = cur
	if withMTP && m.mtp != nil && m.MTPWeight > 0 {
		mtpLogits, mtpCtx, err := m.mtp.Forward(cur, tokens, positions, m.outW)
		if err != nil {
			return nil, nil, fmt.Errorf("mtp: %w", err)
		}
		ctx.mtpLogits = mtpLogits
		ctx.mtpCtx = mtpCtx
	}
	mixed, _, err := m.hcHead.Forward(cur)
	if err != nil {
		return nil, nil, fmt.Errorf("hc head: %w", err)
	}
	if m.Checkpoint {
		m.hcHead.release()
	}
	ctx.mixed = mixed
	xb, err := m.be.Upload(mixed)
	if err != nil {
		return nil, nil, err
	}
	logits, err := m.be.MatMulWeight(m.outW, xb)
	m.be.Free(xb)
	if err != nil {
		return nil, nil, err
	}
	return logits, ctx, nil
}

func (m *DeviceQwen4Model) backwardLogits(ctx *qwen4ModelCtx, dLogits, dMTPLogits compute.Buffer) ([]*qwen4LayerGrads, *qwen4MTPGrads, error) {
	var dTrunk *compute.Tensor
	var mtpGrads *qwen4MTPGrads
	if m.mtp != nil && ctx.mtpCtx != nil && dMTPLogits != nil {
		var err error
		dTrunk, mtpGrads, err = m.mtp.Backward(ctx.mtpCtx, dMTPLogits, ctx.positions, m.outW)
		m.mtp.Release(ctx.mtpCtx)
		ctx.mtpCtx = nil
		if err != nil {
			return nil, nil, fmt.Errorf("mtp backward: %w", err)
		}
		if m.Checkpoint && mtpGrads != nil && !m.StageGrads {
			// Copy before the layer loop resets the scratch arena. When
			// staging is active stageMTPGrads already adds into the bank.
			var owned *qwen4MTPGrads
			if err := persistentAllocs(m.be, func() error {
				return addMTPGrads(m.be, &owned, mtpGrads)
			}); err != nil {
				return nil, nil, err
			}
			mtpGrads = owned
		}
		if m.StageGrads {
			if err := m.stageMTPGrads(mtpGrads); err != nil {
				return nil, nil, err
			}
			if m.mtp != nil && m.mtp.moe != nil {
				m.mtp.moe.FreeGroupedGrads()
			}
		}
	}
	dMixedB, err := m.be.MatMulWeightTranspose(m.outW, dLogits)
	if err != nil {
		return nil, nil, err
	}
	dMixed, err := m.be.Download(dMixedB)
	m.be.Free(dMixedB)
	if err != nil {
		return nil, nil, err
	}

	var dX *compute.Tensor
	if m.Checkpoint {
		if _, _, err := m.hcHead.Forward(ctx.hcInput); err != nil {
			return nil, nil, fmt.Errorf("hc head recompute: %w", err)
		}
	}
	dX, err = m.hcHead.Backward(dMixed, nil)
	m.hcHead.release()
	if err != nil {
		return nil, nil, err
	}
	if dTrunk != nil {
		dX = addHost(dX, dTrunk)
	}

	grads := make([]*qwen4LayerGrads, len(m.layers))
	for i := len(m.layers) - 1; i >= 0; i-- {
		var lg *qwen4LayerGrads
		var dx *compute.Tensor
		if m.Checkpoint {
			if m.ChunkSize > 0 {
				if err := m.layers[i].RestoreChunkState(); err != nil {
					return nil, nil, err
				}
				m.layers[i].SetReplay(true)
			}
			lc, _, err := m.layers[i].Forward(m.w.PLETable, ctx.xs[i], ctx.tokenIDs, ctx.positions)
			if m.ChunkSize > 0 {
				m.layers[i].SetReplay(false)
			}
			if err != nil {
				return nil, nil, err
			}
			if err := m.be.Sync(); err != nil {
				return nil, nil, err
			}
			dx, lg, err = m.layers[i].Backward(lc, dX, ctx.positions)
			if err != nil {
				m.layers[i].Release(lc)
				return nil, nil, err
			}
			if m.StageGrads {
				if err := m.stageGrads(m.layers[i], lg); err != nil {
					m.layers[i].Release(lc)
					return nil, nil, err
				}
				if m.layers[i].moe != nil {
					m.layers[i].moe.FreeGroupedGrads()
				}
			} else if lg != nil {
				// Copy adapter gradients out of the scratch arena before the
				// reset below reuses it.
				var owned *qwen4LayerGrads
				if err := persistentAllocs(m.be, func() error {
					return addLayerGrads(m.be, &owned, lg)
				}); err != nil {
					m.layers[i].Release(lc)
					return nil, nil, err
				}
				lg = owned
			}
			m.layers[i].Release(lc)
			if err := m.be.Sync(); err != nil {
				return nil, nil, err
			}
			resetScratch(m.be)
			ctx.xs[i] = nil
		} else {
			dx, lg, err = m.layers[i].Backward(ctx.layerCtx[i], dX, ctx.positions)
			if err != nil {
				return nil, nil, err
			}
			if m.StageGrads {
				if err := m.stageGrads(m.layers[i], lg); err != nil {
					m.layers[i].Release(ctx.layerCtx[i])
					return nil, nil, err
				}
				if m.layers[i].moe != nil {
					m.layers[i].moe.FreeGroupedGrads()
				}
			}
			m.layers[i].Release(ctx.layerCtx[i])
			ctx.layerCtx[i] = nil
		}
		grads[i] = lg
		dX = dx
	}
	return grads, mtpGrads, nil
}

func (m *DeviceQwen4Model) releaseCtx(ctx *qwen4ModelCtx) {
	if ctx == nil {
		return
	}
	for i, lc := range ctx.layerCtx {
		if lc != nil {
			m.layers[i].Release(lc)
			ctx.layerCtx[i] = nil
		}
	}
	if ctx.mtpCtx != nil {
		if m.mtp != nil {
			m.mtp.Release(ctx.mtpCtx)
		}
		ctx.mtpCtx = nil
	}
	if ctx.mtpLogits != nil {
		m.be.Free(ctx.mtpLogits)
		ctx.mtpLogits = nil
	}
}

// SetChunkSize enables chunked training. The model must have been built with
// this graph length so every block's buffers match the chunk size. Pass 0 to
// disable chunking.
func (m *DeviceQwen4Model) SetChunkSize(n int) error {
	if n <= 0 {
		m.ChunkSize = 0
		return nil
	}
	if n != m.graphT {
		return fmt.Errorf("train: chunk size %d must equal the model graph T %d", n, m.graphT)
	}
	m.ChunkSize = n
	return nil
}

// SetHostKV selects host-resident F32 K/V prefix caches for chunked attention.
// Call before PrepareChunked so no device K/V cache is allocated.
func (m *DeviceQwen4Model) SetHostKV(on bool) {
	for _, l := range m.layers {
		if l.attn != nil {
			l.attn.SetHostKV(on)
		}
	}
	if m.mtp != nil {
		m.mtp.SetHostKV(on)
	}
}

// SetKVQuant selects the device K/V cache storage type for chunked attention.
// Call before PrepareChunked. Q8_0 halves-plus the cache footprint.
func (m *DeviceQwen4Model) SetKVQuant(typ quant.Type) {
	for _, l := range m.layers {
		if l.attn != nil {
			l.attn.SetKVQuant(typ)
		}
	}
	if m.mtp != nil {
		m.mtp.SetKVQuant(typ)
	}
}

// PrepareChunked allocates the persistent chunk state before the scratch arena
// is enabled. KV caches and QSA/GDN state must not be carved from the scratch
// arena, because ResetScratch rewinds it between chunks.
func (m *DeviceQwen4Model) PrepareChunked(maxSeq int) error {
	if m.ChunkSize <= 0 {
		return fmt.Errorf("train: chunked training is disabled")
	}
	for _, l := range m.layers {
		if l.attn != nil {
			l.attn.SetChunked(true)
			if err := l.attn.SetChunkCapacity(maxSeq); err != nil {
				return err
			}
			if err := l.attn.prepareStage(m.cfg, m.graphT); err != nil {
				return err
			}
			if l.attn.hasQSA && l.attn.qsaEnabled {
				r := m.cfg.CompressRatio(l.il)
				idxDim, nIdx := m.cfg.IndexerDim, m.cfg.IndexerNHead
				block := qwen4.QSABlockSize()
				budget := m.cfg.IndexerTopK / r
				if budget <= 0 {
					budget = 1
				}
				if err := l.attn.ensureQSA(maxSeq, m.graphT, r, block, budget, idxDim, nIdx, true); err != nil {
					return err
				}
			}
			l.attn.ResetChunk()
		}
		if l.gdn != nil {
			l.gdn.SetChunked(true)
			if err := l.gdn.ensureChunkState(); err != nil {
				return err
			}
			l.gdn.ResetChunk()
		}
		if l.ple != nil {
			l.ple.SetChunked(true)
			l.ple.ResetChunk()
		}
	}
	if m.mtp != nil && m.MTPWeight > 0 {
		m.mtp.SetChunked(true)
		if err := m.mtp.SetChunkCapacity(maxSeq); err != nil {
			return err
		}
		if m.mtp.attn != nil {
			if err := m.mtp.attn.prepareStage(m.cfg, m.graphT); err != nil {
				return err
			}
		}
		m.mtp.ResetChunk()
	}
	return nil
}

// prepareChunked resets the recurrent, conv and KV state for a new sequence.
func (m *DeviceQwen4Model) prepareChunked(maxSeq int) error {
	return m.PrepareChunked(maxSeq)
}

func countTargets(targets []int32) int {
	n := 0
	for _, t := range targets {
		if t != -100 {
			n++
		}
	}
	return n
}

// chunkInputs slices one chunk and pads it to graphT. Padded positions are
// masked out and only affect the final chunk's recurrent state.
func chunkInputs(tokens, targets, positions []int32, start, end, size, total int) ([]int32, []int32, []int32, float32) {
	n := end - start
	scale := float32(1)
	if total > 0 {
		scale = float32(countTargets(targets[start:end])) / float32(total)
	}
	if n == size {
		return tokens[start:end], targets[start:end], positions[start:end], scale
	}
	ct := make([]int32, size)
	cg := make([]int32, size)
	cp := make([]int32, size)
	copy(ct, tokens[start:end])
	copy(cg, targets[start:end])
	copy(cp, positions[start:end])
	for i := n; i < size; i++ {
		cg[i] = -100
		cp[i] = positions[end-1] + int32(i-n+1)
	}
	return ct, cg, cp, scale
}

func addGradBuf(be compute.Backend, dst *compute.Buffer, src compute.Buffer) error {
	if src == nil {
		return nil
	}
	if *dst == nil {
		// src may be a shared view into a MoE gradient arena. Copy it so the
		// arena can be released after this chunk is merged.
		owned, err := be.Scale(src, 1)
		if err != nil {
			return err
		}
		*dst = owned
		return nil
	}
	if adder, ok := be.(compute.GradAddBackend); ok {
		if err := adder.AddInto(*dst, src); err != nil {
			return err
		}
		be.Free(src)
		return nil
	}
	sum, err := be.Binary(compute.BinaryAdd, *dst, src)
	if err != nil {
		return err
	}
	be.Free(*dst)
	be.Free(src)
	*dst = sum
	return nil
}

func addLinearGrad(be compute.Backend, dst *Qwen4LinearGrad, src Qwen4LinearGrad) error {
	if err := addGradBuf(be, &dst.DA, src.DA); err != nil {
		return err
	}
	return addGradBuf(be, &dst.DB, src.DB)
}

func addMoEGrads(be compute.Backend, dst **Qwen4MoEGrads, src *Qwen4MoEGrads) error {
	if src == nil {
		return nil
	}
	if *dst == nil {
		*dst = &Qwen4MoEGrads{
			GateExps: make([]Qwen4LinearGrad, len(src.GateExps)),
			UpExps:   make([]Qwen4LinearGrad, len(src.UpExps)),
			DownExps: make([]Qwen4LinearGrad, len(src.DownExps)),
		}
	}
	d := *dst
	if err := addLinearGrad(be, &d.SharedGate, src.SharedGate); err != nil {
		return err
	}
	if err := addLinearGrad(be, &d.SharedUp, src.SharedUp); err != nil {
		return err
	}
	if err := addLinearGrad(be, &d.SharedDown, src.SharedDown); err != nil {
		return err
	}
	for i := range src.GateExps {
		if i >= len(d.GateExps) {
			break
		}
		if err := addLinearGrad(be, &d.GateExps[i], src.GateExps[i]); err != nil {
			return err
		}
		if err := addLinearGrad(be, &d.UpExps[i], src.UpExps[i]); err != nil {
			return err
		}
		if err := addLinearGrad(be, &d.DownExps[i], src.DownExps[i]); err != nil {
			return err
		}
	}
	return nil
}

func addLayerGrads(be compute.Backend, dst **qwen4LayerGrads, src *qwen4LayerGrads) error {
	if src == nil {
		return nil
	}
	if *dst == nil {
		*dst = &qwen4LayerGrads{}
	}
	d := *dst
	if src.Attn != nil {
		if d.Attn == nil {
			d.Attn = &qwen4AttentionGrads{}
		}
		// The layer backward already downloaded and freed DX; only the
		// adapter gradients are accumulated across chunks.
		for i := 0; i < 2; i++ {
			if err := addGradBuf(be, &d.Attn.DQ[i], src.Attn.DQ[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DK[i], src.Attn.DK[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DV[i], src.Attn.DV[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DO[i], src.Attn.DO[i]); err != nil {
				return err
			}
		}
	}
	if src.GDN != nil {
		if d.GDN == nil {
			d.GDN = &qwen4GDNGrads{}
		}
		// The layer backward already downloaded and freed DX; only the
		// adapter gradients are accumulated across chunks.
		for i := 0; i < 2; i++ {
			if err := addGradBuf(be, &d.GDN.DQKV[i], src.GDN.DQKV[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.GDN.DOUT[i], src.GDN.DOUT[i]); err != nil {
				return err
			}
		}
	}
	return addMoEGrads(be, &d.MoE, src.MoE)
}

func addMTPGrads(be compute.Backend, dst **qwen4MTPGrads, src *qwen4MTPGrads) error {
	if src == nil {
		return nil
	}
	if *dst == nil {
		*dst = &qwen4MTPGrads{}
	}
	d := *dst
	if src.Attn != nil {
		if d.Attn == nil {
			d.Attn = &qwen4AttentionGrads{}
		}
		// MTP already consumed and freed Attn.DX inside its backward; only
		// the adapter gradients are accumulated across chunks.
		for i := 0; i < 2; i++ {
			if err := addGradBuf(be, &d.Attn.DQ[i], src.Attn.DQ[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DK[i], src.Attn.DK[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DV[i], src.Attn.DV[i]); err != nil {
				return err
			}
			if err := addGradBuf(be, &d.Attn.DO[i], src.Attn.DO[i]); err != nil {
				return err
			}
		}
	}
	if err := addMoEGrads(be, &d.MoE, src.MoE); err != nil {
		return err
	}
	for i := 0; i < 2; i++ {
		if err := addGradBuf(be, &d.Eh[i], src.Eh[i]); err != nil {
			return err
		}
		if err := addGradBuf(be, &d.HeadDown[i], src.HeadDown[i]); err != nil {
			return err
		}
		if err := addGradBuf(be, &d.HeadUp[i], src.HeadUp[i]); err != nil {
			return err
		}
	}
	return nil
}

func appendLayerGradBuffers(dst []compute.Buffer, g *qwen4LayerGrads) []compute.Buffer {
	if g == nil {
		return dst
	}
	if g.Attn != nil {
		for i := 0; i < 2; i++ {
			for _, b := range []compute.Buffer{g.Attn.DQ[i], g.Attn.DK[i], g.Attn.DV[i], g.Attn.DO[i]} {
				if b != nil {
					dst = append(dst, b)
				}
			}
		}
	}
	if g.GDN != nil {
		for i := 0; i < 2; i++ {
			for _, b := range []compute.Buffer{g.GDN.DQKV[i], g.GDN.DOUT[i]} {
				if b != nil {
					dst = append(dst, b)
				}
			}
		}
	}
	if g.MoE != nil {
		for _, lg := range []Qwen4LinearGrad{g.MoE.SharedGate, g.MoE.SharedUp, g.MoE.SharedDown} {
			if lg.DA != nil {
				dst = append(dst, lg.DA)
			}
			if lg.DB != nil {
				dst = append(dst, lg.DB)
			}
		}
		for i := range g.MoE.GateExps {
			for _, lg := range []Qwen4LinearGrad{g.MoE.GateExps[i], g.MoE.UpExps[i], g.MoE.DownExps[i]} {
				if lg.DA != nil {
					dst = append(dst, lg.DA)
				}
				if lg.DB != nil {
					dst = append(dst, lg.DB)
				}
			}
		}
	}
	return dst
}

func appendMTPGradBuffers(dst []compute.Buffer, g *qwen4MTPGrads) []compute.Buffer {
	if g == nil {
		return dst
	}
	dst = appendLayerGradBuffers(dst, &qwen4LayerGrads{Attn: g.Attn, MoE: g.MoE})
	for i := 0; i < 2; i++ {
		for _, b := range []compute.Buffer{g.Eh[i], g.HeadDown[i], g.HeadUp[i]} {
			if b != nil {
				dst = append(dst, b)
			}
		}
	}
	return dst
}

func (m *DeviceQwen4Model) appendChunkStateBuffers(dst []compute.Buffer) []compute.Buffer {
	addAttn := func(d *DeviceQwen4Attention) {
		if d == nil {
			return
		}
		for _, b := range []compute.Buffer{d.kCache, d.vCache, d.kStage, d.vStage} {
			if b != nil {
				dst = append(dst, b)
			}
		}
		if d.qsa != nil {
			for _, b := range []compute.Buffer{
				d.qsa.pooled, d.qsa.pooledPos, d.qsa.qIdx, d.qsa.scores,
				d.qsa.groups, d.qsa.counts, d.qsa.raw,
				d.qsa.superPooled, d.qsa.superPos, d.qsa.superRaw,
				d.qsa.superScores, d.qsa.superGroups, d.qsa.superCounts,
			} {
				if b != nil {
					dst = append(dst, b)
				}
			}
		}
	}
	for _, l := range m.layers {
		addAttn(l.attn)
		if l.gdn != nil {
			for _, b := range []compute.Buffer{l.gdn.state, l.gdn.stateAlt, l.gdn.convHist, l.gdn.preConv} {
				if b != nil {
					dst = append(dst, b)
				}
			}
		}
	}
	if m.mtp != nil {
		addAttn(m.mtp.attn)
	}
	return dst
}

func (m *DeviceQwen4Model) keepChunkGrads(acc []*qwen4LayerGrads, mtp *qwen4MTPGrads) []compute.Buffer {
	keep := make([]compute.Buffer, 0, 4096)
	for _, g := range acc {
		keep = appendLayerGradBuffers(keep, g)
	}
	keep = appendMTPGradBuffers(keep, mtp)
	return keep
}

// forwardBackwardChunked runs one example as a sequence of graph-sized chunks,
// carrying attention/GDN/PLE state and truncating prefix gradients.
func (m *DeviceQwen4Model) forwardBackwardChunked(tokens, targets, positions []int32) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	return m.forwardBackwardChunkedAt(tokens, targets, positions, 0)
}

// ForwardBackwardChunkedAt runs graph-sized chunks from token offset start to
// the end of the example. start == 0 resets the chunk state; start > 0
// continues from the current state (for example after LoadChunkState).
func (m *DeviceQwen4Model) ForwardBackwardChunkedAt(tokens, targets, positions []int32, start int) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	return m.forwardBackwardChunkedAt(tokens, targets, positions, start)
}

// ForwardBackwardChunkedRange runs chunks over [start,end). Both offsets must
// be graph-chunk boundaries when they are not the end of the example. Loss and
// gradients are weighted against the whole example's target count, so prefix
// and suffix ranges can be accumulated into one full-example result.
func (m *DeviceQwen4Model) ForwardBackwardChunkedRange(tokens, targets, positions []int32, start, end int) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	return m.forwardBackwardChunkedRange(tokens, targets, positions, start, end, false)
}

func (m *DeviceQwen4Model) forwardBackwardChunkedAt(tokens, targets, positions []int32, start int) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	return m.forwardBackwardChunkedRange(tokens, targets, positions, start, len(tokens), false)
}

// ForwardBackwardChunkStep runs exactly one graph-sized (or final partial)
// chunk with a chunk-local loss denominator. It is used by long-context
// streaming training, where each chunk is a microstep.
func (m *DeviceQwen4Model) ForwardBackwardChunkStep(tokens, targets, positions []int32, start, end int) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	return m.forwardBackwardChunkedRange(tokens, targets, positions, start, end, true)
}

// snapshotChunkState saves the recurrent state of every stateful layer at the
// chunk boundary so activation replay can restore it before recomputing.
func (m *DeviceQwen4Model) snapshotChunkState() error {
	for _, l := range m.layers {
		if err := l.SnapshotChunkState(); err != nil {
			return err
		}
	}
	return nil
}

func (m *DeviceQwen4Model) forwardBackwardChunkedRange(tokens, targets, positions []int32, start, end int, chunkLocal bool) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	if m.ChunkSize <= 0 {
		return 0, nil, nil, fmt.Errorf("train: chunked training is disabled")
	}
	if len(tokens) == 0 || len(tokens) != len(targets) {
		return 0, nil, nil, fmt.Errorf("train: invalid chunked example")
	}
	if start < 0 || end < start || end > len(tokens) {
		return 0, nil, nil, fmt.Errorf("train: chunk range %d..%d out of bounds", start, end)
	}
	if (start > 0 && start%m.graphT != 0) || (end < len(tokens) && end%m.graphT != 0) {
		return 0, nil, nil, fmt.Errorf("train: chunk range %d..%d is not on graph-chunk boundaries", start, end)
	}
	if chunkLocal && end-start > m.graphT {
		return 0, nil, nil, fmt.Errorf("train: chunk step %d..%d exceeds graph size %d", start, end, m.graphT)
	}
	if len(positions) != len(tokens) {
		if positions != nil {
			return 0, nil, nil, fmt.Errorf("train: positions/token length mismatch")
		}
		positions = make([]int32, len(tokens))
		for i := range positions {
			positions[i] = int32(i)
		}
	}
	if start == 0 {
		if err := m.prepareChunked(len(tokens)); err != nil {
			return 0, nil, nil, err
		}
	} else {
		cur, err := m.chunkSeqLen()
		if err != nil {
			return 0, nil, nil, err
		}
		if cur != start {
			return 0, nil, nil, fmt.Errorf("train: chunk state at %d, continuation starts at %d", cur, start)
		}
	}
	size := m.graphT
	total := countTargets(targets)
	if chunkLocal {
		total = countTargets(targets[start:end])
	}
	bankMode := m.Checkpoint && m.ChunkSize > 0 && m.AccumulateGrads && m.StageGrads
	savedStage := m.StageGrads
	if !bankMode {
		m.StageGrads = false
	}
	defer func() {
		m.StageGrads = savedStage
	}()
	acc := make([]*qwen4LayerGrads, len(m.layers))
	var mtpAcc *qwen4MTPGrads
	var loss float32
	for pos := start; pos < end; pos += size {
		stop := pos + size
		if stop > end {
			stop = end
		}
		if m.Checkpoint {
			if err := m.snapshotChunkState(); err != nil {
				return 0, nil, nil, err
			}
		}
		m.be.BeginScope()
		ct, cg, cp, scale := chunkInputs(tokens, targets, positions, pos, stop, size, total)
		l, lg, mg, err := m.forwardBackwardScaled(ct, cg, cp, scale)
		if err != nil {
			return 0, nil, nil, err
		}
		if os.Getenv("QWEN4_TRACE_CHUNK") != "" {
			fmt.Fprintf(os.Stderr, "chunk %d..%d: scaled_loss=%g scale=%g targets=%d total=%d\n",
				pos, stop, l, scale, countTargets(targets[pos:stop]), total)
		}
		loss += l
		if bankMode {
			// The bank already accumulated every layer and chunk; the last
			// chunk's grads are views into it.
			acc = lg
			mtpAcc = mg
		} else if m.Checkpoint && pos == start {
			// backwardLogits already copied the adapter grads out of the
			// scratch arena; adopt them instead of copying again.
			acc = lg
			mtpAcc = mg
			for i := range m.layers {
				if m.layers[i].moe != nil {
					m.layers[i].moe.FreeGroupedGrads()
				}
			}
			if m.mtp != nil && m.mtp.moe != nil {
				m.mtp.moe.FreeGroupedGrads()
			}
		} else if err := persistentAllocs(m.be, func() error {
			for i := range lg {
				if err := addLayerGrads(m.be, &acc[i], lg[i]); err != nil {
					return err
				}
				if m.layers[i].moe != nil {
					m.layers[i].moe.FreeGroupedGrads()
				}
			}
			if err := addMTPGrads(m.be, &mtpAcc, mg); err != nil {
				return err
			}
			if m.mtp != nil && m.mtp.moe != nil {
				m.mtp.moe.FreeGroupedGrads()
			}
			return nil
		}); err != nil {
			return 0, nil, nil, err
		}
		keep := m.keepChunkGrads(acc, mtpAcc)
		keep = m.appendChunkStateBuffers(keep)
		m.be.EndScope(keep...)
		if err := m.be.Sync(); err != nil {
			return 0, nil, nil, err
		}
		if os.Getenv("QWEN4_TRACE_MEM") != "" {
			if mem, ok := m.be.(interface{ DeviceMemory() (uint64, uint64) }); ok {
				live, peak := mem.DeviceMemory()
				fmt.Fprintf(os.Stderr, "chunk %d..%d: device_live=%s device_peak=%s\n",
					pos, stop, humanBytesTrain(live), humanBytesTrain(peak))
			}
		}
		resetScratch(m.be)
	}
	m.chunkResumeAt = 0
	if savedStage && !bankMode {
		for i := range acc {
			if acc[i] != nil {
				if err := m.stageGrads(m.layers[i], acc[i]); err != nil {
					return 0, nil, nil, err
				}
			}
		}
		if err := m.stageMTPGrads(mtpAcc); err != nil {
			return 0, nil, nil, err
		}
	}
	return loss, acc, mtpAcc, nil
}

// ForwardBackward runs one training example and returns the combined trunk+MTP
// loss and the adapter gradients. When chunked training is enabled, the
// example is split into graph-sized chunks with truncated prefix gradients.
func (m *DeviceQwen4Model) ForwardBackward(tokens []int32, targets []int32, positions []int32) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	if m.ChunkSize > 0 {
		return m.forwardBackwardChunkedAt(tokens, targets, positions, m.chunkResumeAt)
	}
	return m.forwardBackwardScaled(tokens, targets, positions, 1)
}

// forwardBackwardScaled is ForwardBackward with an extra loss/gradient scale,
// used to weight chunks by their target count.
func (m *DeviceQwen4Model) forwardBackwardScaled(tokens []int32, targets []int32, positions []int32, scale float32) (float32, []*qwen4LayerGrads, *qwen4MTPGrads, error) {
	withMTP := m.mtp != nil && m.MTPWeight > 0
	logits, ctx, err := m.forwardLogits(tokens, positions, withMTP)
	if err != nil {
		return 0, nil, nil, err
	}
	defer m.releaseCtx(ctx)
	lb, dl, err := m.be.CrossEntropy(logits, targets, -100)
	m.be.Free(logits)
	if err != nil {
		return 0, nil, nil, err
	}
	lt, err := m.be.Download(lb)
	m.be.Free(lb)
	if err != nil {
		m.be.Free(dl)
		return 0, nil, nil, err
	}
	total := lt.F32[0]
	var dMTP compute.Buffer
	if withMTP && ctx.mtpLogits != nil {
		mb, ml, err := m.be.CrossEntropy(ctx.mtpLogits, targets, -100)
		m.be.Free(ctx.mtpLogits)
		ctx.mtpLogits = nil
		if err != nil {
			m.be.Free(dl)
			return 0, nil, nil, err
		}
		mt, err := m.be.Download(mb)
		m.be.Free(mb)
		if err != nil {
			m.be.Free(dl)
			m.be.Free(ml)
			return 0, nil, nil, err
		}
		total += m.MTPWeight * mt.F32[0]
		dMTP, err = m.be.Scale(ml, m.MTPWeight)
		m.be.Free(ml)
		if err != nil {
			m.be.Free(dl)
			return 0, nil, nil, err
		}
	}
	if scale != 1 {
		total *= scale
		if dl, err = scaleReplace(m.be, dl, scale); err != nil {
			if dMTP != nil {
				m.be.Free(dMTP)
			}
			return 0, nil, nil, err
		}
		if dMTP != nil {
			if dMTP, err = scaleReplace(m.be, dMTP, scale); err != nil {
				m.be.Free(dl)
				return 0, nil, nil, err
			}
		}
	}
	ctx.tokenIDs = tokens
	ctx.positions = positions
	grads, mtpGrads, err := m.backwardLogits(ctx, dl, dMTP)
	m.be.Free(dl)
	if dMTP != nil {
		m.be.Free(dMTP)
	}
	if err != nil {
		return 0, nil, nil, err
	}
	return total, grads, mtpGrads, nil
}

// Logits runs the device graph and returns the full [vocab,T] trunk logits.
func (m *DeviceQwen4Model) Logits(tokens []int32, positions []int32) (*compute.Tensor, error) {
	logits, ctx, err := m.forwardLogits(tokens, positions, false)
	if err != nil {
		return nil, err
	}
	defer m.releaseCtx(ctx)
	out, err := m.be.Download(logits)
	m.be.Free(logits)
	return out, err
}

func (m *DeviceQwen4Model) evalExample(tokens []int32, targets []int32, positions []int32, withMTP bool) (float32, error) {
	if m.ChunkSize > 0 {
		return m.evalExampleChunked(tokens, targets, positions, withMTP)
	}
	return m.evalScaled(tokens, targets, positions, withMTP, 1)
}

func (m *DeviceQwen4Model) evalScaled(tokens []int32, targets []int32, positions []int32, withMTP bool, scale float32) (float32, error) {
	logits, ctx, err := m.forwardLogits(tokens, positions, withMTP)
	if err != nil {
		return 0, err
	}
	defer m.releaseCtx(ctx)
	lb, dl, err := m.be.CrossEntropy(logits, targets, -100)
	m.be.Free(logits)
	m.be.Free(dl)
	if err != nil {
		return 0, err
	}
	lt, err := m.be.Download(lb)
	m.be.Free(lb)
	if err != nil {
		return 0, err
	}
	total := lt.F32[0]
	if withMTP && ctx.mtpLogits != nil {
		mb, ml, err := m.be.CrossEntropy(ctx.mtpLogits, targets, -100)
		m.be.Free(ctx.mtpLogits)
		ctx.mtpLogits = nil
		m.be.Free(ml)
		if err != nil {
			return 0, err
		}
		mt, err := m.be.Download(mb)
		m.be.Free(mb)
		if err != nil {
			return 0, err
		}
		total += m.MTPWeight * mt.F32[0]
	}
	return total * scale, nil
}

func (m *DeviceQwen4Model) evalExampleChunked(tokens []int32, targets []int32, positions []int32, withMTP bool) (float32, error) {
	if len(tokens) == 0 || len(tokens) != len(targets) {
		return 0, fmt.Errorf("train: invalid chunked eval example")
	}
	if len(positions) != len(tokens) {
		positions = make([]int32, len(tokens))
		for i := range positions {
			positions[i] = int32(i)
		}
	}
	if err := m.prepareChunked(len(tokens)); err != nil {
		return 0, err
	}
	savedCP := m.Checkpoint
	m.Checkpoint = false
	defer func() { m.Checkpoint = savedCP }()
	total := countTargets(targets)
	var loss float32
	for start := 0; start < len(tokens); start += m.graphT {
		end := start + m.graphT
		if end > len(tokens) {
			end = len(tokens)
		}
		ct, cg, cp, scale := chunkInputs(tokens, targets, positions, start, end, m.graphT, total)
		l, err := m.evalScaled(ct, cg, cp, withMTP, scale)
		if err != nil {
			return 0, err
		}
		loss += l
	}
	return loss, nil
}

// EvalLoss returns the mean cross-entropy over data without updating params.
func (m *DeviceQwen4Model) EvalLoss(data []Example) (float32, error) {
	if len(data) == 0 {
		return 0, nil
	}
	withMTP := m.mtp != nil && m.MTPWeight > 0
	var sum float32
	var n int
	for _, ex := range data {
		tokens, targets := exampleTargets(ex)
		if len(tokens) < 2 {
			continue
		}
		positions := make([]int32, len(tokens))
		for i := range positions {
			positions[i] = int32(i)
		}
		loss, err := m.evalExample(tokens, targets, positions, withMTP)
		if err != nil {
			return 0, err
		}
		sum += loss
		n++
	}
	return sum / float32(n), nil
}

func (d *DeviceQwen4Layer) adapterGrads(g *qwen4LayerGrads) []adapterGrad {
	var out []adapterGrad
	if g == nil {
		return out
	}
	if d.attn != nil && g.Attn != nil {
		a := d.attn
		out = append(out,
			adapterGrad{&a.q, g.Attn.DQ[0], g.Attn.DQ[1]},
			adapterGrad{&a.k, g.Attn.DK[0], g.Attn.DK[1]},
			adapterGrad{&a.v, g.Attn.DV[0], g.Attn.DV[1]},
			adapterGrad{&a.o, g.Attn.DO[0], g.Attn.DO[1]},
		)
	}
	if d.gdn != nil && g.GDN != nil {
		x := d.gdn
		out = append(out,
			adapterGrad{&x.qkvz, g.GDN.DQKV[0], g.GDN.DQKV[1]},
			adapterGrad{&x.out, g.GDN.DOUT[0], g.GDN.DOUT[1]},
		)
	}
	if g.MoE != nil {
		out = append(out,
			adapterGrad{&d.moe.sharedGate, g.MoE.SharedGate.DA, g.MoE.SharedGate.DB},
			adapterGrad{&d.moe.sharedUp, g.MoE.SharedUp.DA, g.MoE.SharedUp.DB},
			adapterGrad{&d.moe.sharedDown, g.MoE.SharedDown.DA, g.MoE.SharedDown.DB},
		)
		for e := range g.MoE.GateExps {
			if g.MoE.GateExps[e].DA == nil {
				continue
			}
			out = append(out,
				adapterGrad{&d.moe.gateExps[e], g.MoE.GateExps[e].DA, g.MoE.GateExps[e].DB},
				adapterGrad{&d.moe.upExps[e], g.MoE.UpExps[e].DA, g.MoE.UpExps[e].DB},
				adapterGrad{&d.moe.downExps[e], g.MoE.DownExps[e].DA, g.MoE.DownExps[e].DB},
			)
		}
	}
	return out
}

// AdapterLins returns every device adapter in canonical order.
func (m *DeviceQwen4Model) AdapterLins() []*devLin {
	var out []*devLin
	for _, l := range m.layers {
		out = append(out, l.devLins()...)
	}
	if m.mtp != nil {
		out = append(out, m.mtp.devLins()...)
	}
	return out
}

// Params returns the host LoRA tensors [A,B] per adapter in AdapterLins order.
func (m *DeviceQwen4Model) Params() []*compute.Tensor {
	var out []*compute.Tensor
	for _, l := range m.AdapterLins() {
		out = append(out, l.lora.A, l.lora.B)
	}
	return out
}

// SyncAdapters downloads the trained device adapters into their host tensors.
// Arena-backed adapters are fetched one arena at a time instead of one tiny
// download per expert.
func (m *DeviceQwen4Model) SyncAdapters() error {
	covered := make(map[*devLin]bool, len(m.AdapterLins()))
	byArena := make([][]paramRef, len(m.paramArena))
	for _, ref := range m.paramRefs {
		byArena[ref.arena] = append(byArena[ref.arena], ref)
		covered[ref.lin] = true
	}
	for i, refs := range byArena {
		if len(refs) == 0 {
			continue
		}
		if os.Getenv("QWEN4_TRACE_SYNC") != "" {
			fmt.Fprintf(os.Stderr, "sync arena %d: %d elems, %d refs\n", i, m.paramArena[i].NumElements(), len(refs))
		}
		t, err := m.be.Download(m.paramArena[i])
		if err != nil {
			return err
		}
		for _, ref := range refs {
			n := 1
			for _, d := range ref.dims {
				n *= d
			}
			off := ref.off / 4
			dst := ref.lin.lora.A
			if ref.factor == 1 {
				dst = ref.lin.lora.B
			}
			copy(dst.F32, t.F32[off:off+int64(n)])
		}
	}
	for _, l := range m.layers {
		if l.moe == nil || !l.moe.grouped {
			continue
		}
		if err := l.moe.syncGroupedAdapters(); err != nil {
			return err
		}
		for _, lin := range l.devLins() {
			covered[lin] = true
		}
	}
	if m.mtp != nil && m.mtp.moe.grouped {
		if err := m.mtp.moe.syncGroupedAdapters(); err != nil {
			return err
		}
		for _, lin := range m.mtp.devLins() {
			covered[lin] = true
		}
	}
	for _, l := range m.AdapterLins() {
		if covered[l] {
			continue
		}
		a, err := m.be.Download(l.a)
		if err != nil {
			return err
		}
		copy(l.lora.A.F32, a.F32)
		b, err := m.be.Download(l.b)
		if err != nil {
			return err
		}
		copy(l.lora.B.F32, b.F32)
	}
	return nil
}

// PushAdapters uploads the host LoRA tensors into the device adapters.
func (m *DeviceQwen4Model) PushAdapters() error {
	for _, l := range m.AdapterLins() {
		if err := uploadInto(m.be, l.a, l.lora.A); err != nil {
			return err
		}
		if err := uploadInto(m.be, l.b, l.lora.B); err != nil {
			return err
		}
	}
	return m.be.Sync()
}

// Overrides merges every adapter into its frozen base and returns GGUF tensor
// replacements keyed by name. Routed expert views are merged into a copy of
// their parent 3D tensor.
type qwen4DeviceOverrideIndex struct {
	byName  map[string]*devLin
	experts map[string][]*devLin
	parents map[string]*qwen38.Weight
}

func (m *DeviceQwen4Model) overrideIndex() *qwen4DeviceOverrideIndex {
	m.ovOnce.Do(func() {
		idx := &qwen4DeviceOverrideIndex{
			byName:  make(map[string]*devLin),
			experts: make(map[string][]*devLin),
			parents: make(map[string]*qwen38.Weight),
		}
		for _, l := range m.AdapterLins() {
			if l.expertW {
				idx.experts[l.parentName] = append(idx.experts[l.parentName], l)
				idx.parents[l.parentName] = l.parent
				continue
			}
			idx.byName[l.name] = l
		}
		m.ovIndex = idx
	})
	return m.ovIndex
}

// TensorOverride returns the merged replacement for one GGUF tensor. Expert
// parents are copied and merged one at a time for the streaming writer.
func (m *DeviceQwen4Model) TensorOverride(name string) (qwen38.Override, bool, error) {
	idx := m.overrideIndex()
	if l, ok := idx.byName[name]; ok {
		t, raw, err := l.lora.MergeToQuant(l.w.Typ, l.w.Raw, l.w.Dims)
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
	for _, l := range list {
		off := int64(l.expert) * size
		if off+size > int64(len(raw)) {
			return qwen38.Override{}, false, fmt.Errorf("train: qwen4: expert %s offset out of range", l.name)
		}
		_, merged, err := l.lora.MergeToQuant(l.w.Typ, raw[off:off+size], l.w.Dims)
		if err != nil {
			return qwen38.Override{}, false, err
		}
		copy(raw[off:off+size], merged)
	}
	return qwen38.Override{Type: parent.Typ, Raw: raw}, true, nil
}

func (m *DeviceQwen4Model) Overrides() (map[string]qwen38.Override, error) {
	if err := m.SyncAdapters(); err != nil {
		return nil, err
	}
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

// WriteMerged streams a merged GGUF from a shard set without retaining every
// expert-parent override.
func (m *DeviceQwen4Model) WriteMerged(base *gguf.Set, outPath string) error {
	if err := m.SyncAdapters(); err != nil {
		return err
	}
	return qwen4.RewriteGGUFSetFunc(base, m.TensorOverride, outPath)
}

// SaveDeviceState streams the adapters, AdamW moments and step counter to path.
func (m *DeviceQwen4Model) SaveDeviceState(path string, opt *DeviceAdamW) error {
	if err := m.SyncAdapters(); err != nil {
		return err
	}
	params := m.Params()
	st, err := newCheckpointStream(path, opt.StepCount(), len(params), 4*len(opt.order))
	if err != nil {
		return err
	}
	for _, t := range params {
		if err := st.WriteTensor(t); err != nil {
			st.Abort()
			return err
		}
	}
	if err := opt.ForEachMoment(st.WriteTensor); err != nil {
		st.Abort()
		return err
	}
	return st.Commit()
}

// LoadDeviceState restores adapters, AdamW moments and the step counter.
func (m *DeviceQwen4Model) LoadDeviceState(path string, opt *DeviceAdamW) (int, error) {
	ck, err := LoadDeviceCheckpoint(path)
	if err != nil {
		return 0, err
	}
	params := m.Params()
	if len(ck.Params) != len(params) {
		return 0, fmt.Errorf("train: checkpoint has %d adapter tensors, want %d", len(ck.Params), len(params))
	}
	for i := range params {
		if len(ck.Params[i].F32) != len(params[i].F32) {
			return 0, fmt.Errorf("train: adapter tensor %d size mismatch", i)
		}
		copy(params[i].F32, ck.Params[i].F32)
	}
	if err := m.PushAdapters(); err != nil {
		return 0, err
	}
	if err := opt.Restore(ck.Step, ck.Moments); err != nil {
		return 0, err
	}
	return ck.Step, nil
}
