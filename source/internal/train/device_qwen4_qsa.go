package train

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// qsaSelectForLayer is the correctness-first per-query selector. It shares the
// compressed state and scoring code with the inference path so blockwise
// selection can be compared against exactly the same reference.
func qsaSelectForLayer(cfg *qwen4.Config, lw *qwen4.LayerWeights, r int, qRaw, kRaw *compute.Tensor, positions []int32) ([][]int32, error) {
	state := qwen4.NewQSAStateDims(cfg.IndexerDim, r)
	if err := state.AppendKeys(cfg, lw, kRaw, positions); err != nil {
		return nil, err
	}
	qIdx, err := qwen4.PrepareIndexerQ(cfg, lw, qRaw, positions)
	if err != nil {
		return nil, err
	}
	if block := qwen4.QSABlockSize(); block > 1 {
		return qwen4.QSASelectBlockwise(cfg, lw, state, qIdx, positions, block, 0)
	}
	return qwen4.QSASelectPerQuery(cfg, lw, state, qIdx, positions, 0)
}

// qsaForward runs the sparse attention path and returns the attention output.
func (d *DeviceQwen4Attention) qsaForward(ctx *qwen4AttentionCtx, positions []int32) (compute.Buffer, [][]int32, error) {
	be := d.be
	cfg := d.cfg
	hd := cfg.HeadDim
	T := ctx.qR.Dims()[2]
	d.qsaSeqLen = T
	r := cfg.CompressRatio(d.il)
	qb, uQ, err := d.indexerQ.forward(ctx.x)
	if err != nil {
		return nil, nil, err
	}
	kb, uK, err := d.indexerK.forward(ctx.x)
	if err != nil {
		be.Free(qb)
		be.Free(uQ)
		return nil, nil, err
	}
	var sel [][]int32
	var qbe compute.Qwen4QSABackend
	if qwen4.QSADeviceEnabled() {
		if got, ok := be.(compute.Qwen4QSABackend); ok {
			qbe = got
			sel, err = d.qsaDeviceSelect(qbe, qb, kb, positions)
			if err != nil {
				be.Free(qb)
				be.Free(uQ)
				be.Free(kb)
				be.Free(uK)
				return nil, nil, err
			}
		}
	}
	if sel == nil {
		var qRaw, kRaw *compute.Tensor
		qRaw, err = be.Download(qb)
		if err == nil {
			kRaw, err = be.Download(kb)
		}
		if err == nil {
			sel, err = qsaSelectForLayer(cfg, d.lw, r, qRaw, kRaw, positions)
		}
	}
	be.Free(qb)
	be.Free(uQ)
	be.Free(kb)
	be.Free(uK)
	if err != nil {
		return nil, nil, err
	}
	if d.kvHost && d.kvQuant == quant.TypeQ8_0 {
		if qbe == nil {
			return nil, nil, fmt.Errorf("train: host Q8 QSA requires the device selector")
		}
		out, err := d.qsaHostAttention(ctx, qbe, sel)
		return out, sel, err
	}
	if qbe != nil {
		out, ok, err := d.qsaDeviceAttention(ctx, qbe, sel)
		if err != nil {
			return nil, nil, err
		}
		if ok {
			return out, sel, nil
		}
	}
	if d.kvQuant != quant.TypeF32 {
		return nil, nil, fmt.Errorf("train: quantized KV requires the device QSA attention path")
	}
	if d.chunked {
		return nil, nil, fmt.Errorf("train: chunked QSA selection exceeds the device attention limit")
	}
	host := compute.NewF32(hd, cfg.NHead, T)
	qView, err := be.Reshape(ctx.qR, []int{hd * cfg.NHead, T})
	if err != nil {
		return nil, nil, err
	}
	kView, err := be.Reshape(ctx.kR, []int{hd * cfg.NHeadKV, T})
	if err != nil {
		return nil, nil, err
	}
	vView, err := be.Reshape(ctx.vn, []int{hd * cfg.NHeadKV, T})
	if err != nil {
		return nil, nil, err
	}
	for i, idxs := range sel {
		if len(idxs) == 0 {
			continue
		}
		qTok, err := be.GetRows(qView, []int32{int32(i)})
		if err != nil {
			return nil, nil, err
		}
		q3, _ := be.Reshape(qTok, []int{hd, cfg.NHead, 1})
		kSel, err := be.GetRows(kView, idxs)
		if err != nil {
			be.Free(qTok)
			return nil, nil, err
		}
		k3, _ := be.Reshape(kSel, []int{hd, cfg.NHeadKV, len(idxs)})
		vSel, err := be.GetRows(vView, idxs)
		if err != nil {
			be.Free(qTok)
			be.Free(kSel)
			return nil, nil, err
		}
		v3, _ := be.Reshape(vSel, []int{hd, cfg.NHeadKV, len(idxs)})
		attn, err := be.Attention(q3, k3, v3, cfg.NHead, cfg.NHeadKV, d.scale, false)
		be.Free(qTok)
		be.Free(kSel)
		be.Free(vSel)
		if err != nil {
			return nil, nil, err
		}
		t, err := be.Download(attn)
		be.Free(attn)
		if err != nil {
			return nil, nil, err
		}
		copy(host.F32[i*hd*cfg.NHead:(i+1)*hd*cfg.NHead], t.F32)
	}
	out, err := be.Upload(host)
	if err != nil {
		return nil, nil, err
	}
	return out, sel, nil
}

// qsaBackward propagates through the per-query sparse attention.
func (d *DeviceQwen4Attention) qsaBackward(ctx *qwen4AttentionCtx, dOut compute.Buffer) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	be := d.be
	cfg := d.cfg
	hd := cfg.HeadDim
	T := ctx.qR.Dims()[2]
	if ctx.qsaHost {
		qbe, ok := be.(compute.Qwen4QSABackend)
		if !ok {
			return nil, nil, nil, fmt.Errorf("train: backend lacks Qwen4QSABackend")
		}
		return d.qsaHostBackward(ctx, qbe, dOut)
	}
	if ctx.qsaDevice {
		if qbe, ok := be.(compute.Qwen4QSABackend); ok {
			caps := be.Capabilities()
			if caps.Float32Atomics || caps.HostFallback {
				return d.qsaDeviceBackward(ctx, qbe, dOut)
			}
		}
	}
	if d.chunked {
		return nil, nil, nil, fmt.Errorf("train: chunked QSA backward requires device scatter")
	}
	if d.kvQuant != quant.TypeF32 {
		return nil, nil, nil, fmt.Errorf("train: quantized KV requires the device QSA backward path")
	}
	dHost, err := be.Download(dOut)
	if err != nil {
		return nil, nil, nil, err
	}
	dQ := compute.NewF32(hd, cfg.NHead, T)
	dK := compute.NewF32(hd, cfg.NHeadKV, T)
	dV := compute.NewF32(hd, cfg.NHeadKV, T)
	qView, _ := be.Reshape(ctx.qR, []int{hd * cfg.NHead, T})
	kView, _ := be.Reshape(ctx.kR, []int{hd * cfg.NHeadKV, T})
	vView, _ := be.Reshape(ctx.vn, []int{hd * cfg.NHeadKV, T})
	for i, idxs := range ctx.qsaSel {
		if len(idxs) == 0 {
			continue
		}
		qTok, _ := be.GetRows(qView, []int32{int32(i)})
		q3, _ := be.Reshape(qTok, []int{hd, cfg.NHead, 1})
		kSel, _ := be.GetRows(kView, idxs)
		k3, _ := be.Reshape(kSel, []int{hd, cfg.NHeadKV, len(idxs)})
		vSel, _ := be.GetRows(vView, idxs)
		v3, _ := be.Reshape(vSel, []int{hd, cfg.NHeadKV, len(idxs)})
		dTok := &compute.Tensor{Dims: []int{hd, cfg.NHead, 1}, F32: append([]float32(nil), dHost.F32[i*hd*cfg.NHead:(i+1)*hd*cfg.NHead]...)}
		dTokB, _ := be.Upload(dTok)
		dq, dk, dv, err := be.AttentionBackward(q3, k3, v3, dTokB, cfg.NHead, cfg.NHeadKV, d.scale, false)
		be.Free(qTok)
		be.Free(kSel)
		be.Free(vSel)
		be.Free(dTokB)
		if err != nil {
			return nil, nil, nil, err
		}
		tdq, err := be.Download(dq)
		be.Free(dq)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(dQ.F32[i*hd*cfg.NHead:(i+1)*hd*cfg.NHead], tdq.F32)
		tdk, err := be.Download(dk)
		be.Free(dk)
		if err != nil {
			return nil, nil, nil, err
		}
		tdv, err := be.Download(dv)
		be.Free(dv)
		if err != nil {
			return nil, nil, nil, err
		}
		for j, p := range idxs {
			for x := 0; x < hd*cfg.NHeadKV; x++ {
				dK.F32[int(p)*hd*cfg.NHeadKV+x] += tdk.F32[j*hd*cfg.NHeadKV+x]
				dV.F32[int(p)*hd*cfg.NHeadKV+x] += tdv.F32[j*hd*cfg.NHeadKV+x]
			}
		}
	}
	dQB, err := be.Upload(dQ)
	if err != nil {
		return nil, nil, nil, err
	}
	dKB, err := be.Upload(dK)
	if err != nil {
		be.Free(dQB)
		return nil, nil, nil, err
	}
	dVB, err := be.Upload(dV)
	if err != nil {
		be.Free(dQB)
		be.Free(dKB)
		return nil, nil, nil, err
	}
	return dQB, dKB, dVB, nil
}

// devQSAState holds the resident state for the device pool/score/top-k path.
type devQSAState struct {
	pooled, pooledPos, qIdx, scores, groups, counts compute.Buffer
	raw, superPooled, superPos, superRaw            compute.Buffer
	superScores, superGroups, superCounts           compute.Buffer
	capacity, seqCap, nGroups, nBlocks, budget      int
	rawCount                                        int
	groupPos                                        int32
	maxGroups                                       int
	nSupers, superRawCount, maxSupers               int
	superGroupPos                                   int32
	superBudget                                     int
}

func (s *devQSAState) release(be compute.Backend) {
	if s == nil {
		return
	}
	freeBufs(be, &s.pooled, &s.pooledPos, &s.qIdx, &s.scores, &s.groups, &s.counts, &s.raw,
		&s.superPooled, &s.superPos, &s.superRaw, &s.superScores, &s.superGroups, &s.superCounts)
	*s = devQSAState{}
}

func (d *DeviceQwen4Attention) ensureQSA(maxSeq, T, r, block, budget, idxDim, nIdx int, chunked bool) error {
	if d.qsa == nil {
		d.qsa = &devQSAState{}
	}
	s := d.qsa
	maxGroups := maxSeq/r + 2
	nBlocks := (T + block - 1) / block
	if int64(nBlocks)*int64(maxGroups) > 64<<20 {
		return fmt.Errorf("train: QSA device score buffer would need %d elements; set QWEN4_QSA_BLOCK", int64(nBlocks)*int64(maxGroups))
	}
	reuse := s.pooled != nil && s.capacity >= maxGroups && s.seqCap >= T &&
		s.nBlocks >= nBlocks && s.budget == budget && (!chunked || (s.raw != nil && s.superRaw != nil))
	if reuse {
		s.maxGroups = maxGroups
		s.nBlocks = nBlocks
		return nil
	}
	s.release(d.be)
	s.capacity = maxGroups
	s.maxGroups = maxGroups
	s.seqCap = T
	s.nBlocks = nBlocks
	s.budget = budget
	var err error
	if s.pooled, err = d.be.Upload(compute.NewF32(idxDim, s.capacity)); err != nil {
		s.release(d.be)
		return err
	}
	if s.pooledPos, err = d.be.Upload(compute.NewF32(s.capacity)); err != nil {
		s.release(d.be)
		return err
	}
	if s.qIdx, err = d.be.Upload(compute.NewF32(idxDim, nIdx, T)); err != nil {
		s.release(d.be)
		return err
	}
	if s.scores, err = d.be.Upload(compute.NewF32(nBlocks, s.capacity)); err != nil {
		s.release(d.be)
		return err
	}
	if s.groups, err = d.be.Upload(compute.NewF32(nBlocks, budget)); err != nil {
		s.release(d.be)
		return err
	}
	if s.counts, err = d.be.Upload(compute.NewF32(nBlocks)); err != nil {
		s.release(d.be)
		return err
	}
	if chunked {
		if s.raw, err = d.be.Upload(compute.NewF32(idxDim, r)); err != nil {
			s.release(d.be)
			return err
		}
		superR := r * 64
		s.maxSupers = maxSeq/superR + 2
		if s.superPooled, err = d.be.Upload(compute.NewF32(idxDim, s.maxSupers)); err != nil {
			s.release(d.be)
			return err
		}
		if s.superPos, err = d.be.Upload(compute.NewF32(s.maxSupers)); err != nil {
			s.release(d.be)
			return err
		}
		if s.superRaw, err = d.be.Upload(compute.NewF32(idxDim, superR)); err != nil {
			s.release(d.be)
			return err
		}
		s.superBudget = qwen4.QSASuperBudget(budget, qwen4.QSASuperSize())
		if s.superScores, err = d.be.Upload(compute.NewF32(nBlocks, s.maxSupers)); err != nil {
			s.release(d.be)
			return err
		}
		if s.superGroups, err = d.be.Upload(compute.NewF32(nBlocks, s.superBudget)); err != nil {
			s.release(d.be)
			return err
		}
		if s.superCounts, err = d.be.Upload(compute.NewF32(nBlocks)); err != nil {
			s.release(d.be)
			return err
		}
	}
	return nil
}

func (d *DeviceQwen4Attention) refineGroups(qIdx, pooled compute.Buffer, positions []int32, b, block, r, nGroups, budget, idxDim, nIdx int, cand []int32) ([]int32, error) {
	viewer, ok := d.be.(compute.WeightViewBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks weight views")
	}
	if len(cand) == 0 {
		return nil, nil
	}
	b0 := b * block
	if b0 >= len(positions) {
		b0 = len(positions) - 1
	}
	qView, err := viewer.WeightView(qIdx, 0, []int{nIdx * idxDim, len(positions)})
	if err != nil {
		return nil, err
	}
	qRows, err := d.be.GetRows(qView, []int32{int32(b0)})
	if err != nil {
		return nil, err
	}
	q, err := d.be.Download(qRows)
	d.be.Free(qRows)
	if err != nil {
		return nil, err
	}
	pView, err := viewer.WeightView(pooled, 0, []int{idxDim, d.qsa.capacity})
	if err != nil {
		return nil, err
	}
	idx := make([]int32, len(cand))
	for i, g := range cand {
		idx[i] = g
	}
	pRows, err := d.be.GetRows(pView, idx)
	if err != nil {
		return nil, err
	}
	p, err := d.be.Download(pRows)
	d.be.Free(pRows)
	if err != nil {
		return nil, err
	}
	nComplete := int(positions[b0]) / r
	inv := float32(1 / math.Sqrt(float64(idxDim)))
	type scored struct {
		s float32
		g int32
	}
	ss := make([]scored, 0, len(cand))
	for ci, g := range cand {
		if int(g) >= nComplete || int(g) >= nGroups {
			continue
		}
		var sum float32
		for h := 0; h < nIdx; h++ {
			var dot float32
			for dd := 0; dd < idxDim; dd++ {
				dot += q.F32[h*idxDim+dd] * p.F32[ci*idxDim+dd]
			}
			if dot > 0 {
				sum += dot
			}
		}
		ss = append(ss, scored{s: sum * inv, g: g})
	}
	sort.Slice(ss, func(i, j int) bool {
		if ss[i].s == ss[j].s {
			return ss[i].g < ss[j].g
		}
		return ss[i].s > ss[j].s
	})
	if len(ss) > budget {
		ss = ss[:budget]
	}
	out := make([]int32, len(ss))
	for i := range ss {
		out[i] = ss[i].g
	}
	return out, nil
}

// qsaDeviceSelect runs the resident pool/prepare/score/top-k path and expands
// the selected groups into per-query token indices for the attention path.
func (d *DeviceQwen4Attention) qsaDeviceSelect(qbe compute.Qwen4QSABackend, qRaw, kRaw compute.Buffer, positions []int32) ([][]int32, error) {
	cfg := d.cfg
	T := len(positions)
	idxDim, nIdx := cfg.IndexerDim, cfg.IndexerNHead
	r := cfg.CompressRatio(d.il)
	block := qwen4.QSABlockSize()
	budget := cfg.IndexerTopK / r
	if budget <= 0 {
		budget = 1
	}
	nrot := cfg.NRot
	if nrot > idxDim {
		nrot = idxDim
	}
	maxSeq := T
	baseGroup, rawCount, groupPos := 0, 0, int32(0)
	if d.chunked {
		maxSeq = d.qsaMaxSeq
		if maxSeq < T {
			maxSeq = T
		}
		if d.qsa != nil {
			baseGroup = d.qsa.nGroups
			rawCount = d.qsa.rawCount
			groupPos = d.qsa.groupPos
		}
	}
	if err := d.ensureQSA(maxSeq, T, r, block, budget, idxDim, nIdx, d.chunked); err != nil {
		return nil, err
	}
	qcPool := compute.Qwen4QSAConfig{
		IdxDim: idxDim, NHead: nIdx, R: r, NGroups: d.qsa.maxGroups, SeqLen: T,
		BlockSize: block, Budget: budget, RotDims: nrot, RopeTheta: cfg.RopeTheta, Eps: cfg.RmsEps,
	}
	if d.chunked {
		if !d.replay {
			newRaw, newPos, err := qbe.QSAPoolChunk(kRaw, d.indexerKNormB, d.qsa.raw, d.qsa.pooled, d.qsa.pooledPos, positions, qcPool, baseGroup, rawCount, groupPos)
			if err != nil {
				return nil, err
			}
			d.qsa.nGroups = baseGroup + (rawCount+T)/r
			d.qsa.rawCount = newRaw
			d.qsa.groupPos = newPos
			if err := d.superPool(qbe, kRaw, positions, qcPool); err != nil {
				return nil, err
			}
		}
	} else {
		if err := qbe.QSAPool(kRaw, d.indexerKNormB, d.qsa.pooled, d.qsa.pooledPos, positions, qcPool, 0); err != nil {
			return nil, err
		}
		d.qsa.nGroups = T / r
		d.qsa.rawCount = 0
		d.qsa.groupPos = 0
	}
	qc := qcPool
	qc.NGroups = d.qsa.nGroups
	if err := qbe.QSAPrepareQ(qRaw, d.indexerQNormB, d.qsa.qIdx, positions, qc); err != nil {
		return nil, err
	}
	sel := make([][]int32, T)
	if qwen4.QSAHierarchyEnabledFor(d.qsa.nGroups) && d.qsa.nSupers > 0 {
		superR := r * qwen4.QSASuperSize()
		superCfg := qc
		superCfg.R = superR
		superCfg.NGroups = d.qsa.nSupers
		superCfg.Budget = d.qsa.superBudget
		if err := qbe.QSAScore(d.qsa.qIdx, d.qsa.superPooled, d.qsa.superScores, positions, superCfg); err != nil {
			return nil, err
		}
		if err := qbe.QSATopK(d.qsa.superScores, d.qsa.superGroups, d.qsa.superCounts, superCfg); err != nil {
			return nil, err
		}
		sg, err := d.be.Download(d.qsa.superGroups)
		if err != nil {
			return nil, err
		}
		sc, err := d.be.Download(d.qsa.superCounts)
		if err != nil {
			return nil, err
		}
		superSize := qwen4.QSASuperSize()
		for b := 0; b < d.qsa.nBlocks; b++ {
			keep := int(sc.F32[b])
			if keep > d.qsa.superBudget {
				keep = d.qsa.superBudget
			}
			cand := make([]int32, 0, budget*2)
			seen := map[int32]struct{}{}
			for k := 0; k < keep; k++ {
				base := int(sg.F32[b*d.qsa.superBudget+k]) * superSize
				for g := base; g < base+superSize && g < d.qsa.nGroups; g++ {
					g32 := int32(g)
					if _, ok := seen[g32]; ok {
						continue
					}
					seen[g32] = struct{}{}
					cand = append(cand, g32)
				}
			}
			gs, err := d.refineGroups(d.qsa.qIdx, d.qsa.pooled, positions, b, block, r,
				d.qsa.nGroups, budget, idxDim, nIdx, cand)
			if err != nil {
				return nil, err
			}
			b0 := b * block
			nComplete := int(positions[b0]) / r
			for i := b0; i < b0+block && i < T; i++ {
				sel[i] = qwen4.QSASelectionFromGroups(r, gs, nComplete, int(positions[i]), 0)
			}
		}
		return sel, nil
	}
	if err := qbe.QSAScore(d.qsa.qIdx, d.qsa.pooled, d.qsa.scores, positions, qc); err != nil {
		return nil, err
	}
	if err := qbe.QSATopK(d.qsa.scores, d.qsa.groups, d.qsa.counts, qc); err != nil {
		return nil, err
	}
	groups, err := d.be.Download(d.qsa.groups)
	if err != nil {
		return nil, err
	}
	counts, err := d.be.Download(d.qsa.counts)
	if err != nil {
		return nil, err
	}
	for b := 0; b < d.qsa.nBlocks; b++ {
		keep := int(counts.F32[b])
		if keep > budget {
			keep = budget
		}
		gs := make([]int32, keep)
		for k := 0; k < keep; k++ {
			gs[k] = int32(groups.F32[b*budget+k])
		}
		b0 := b * block
		nComplete := int(positions[b0]) / r
		for i := b0; i < b0+block && i < T; i++ {
			sel[i] = qwen4.QSASelectionFromGroups(r, gs, nComplete, int(positions[i]), 0)
		}
	}
	return sel, nil
}

// packQSASelection flattens per-query token selections for the device path.
func packQSASelection(be compute.Backend, sel [][]int32) (compute.Buffer, compute.Buffer, int, int, error) {
	idx := make([]float32, 0)
	off := make([]float32, len(sel)+1)
	maxSel := 0
	for i, list := range sel {
		if len(list) > maxSel {
			maxSel = len(list)
		}
		for _, v := range list {
			idx = append(idx, float32(v))
		}
		off[i+1] = float32(len(idx))
	}
	idxB, err := be.Upload(&compute.Tensor{Dims: []int{len(idx)}, F32: idx})
	if err != nil {
		return nil, nil, 0, 0, err
	}
	offB, err := be.Upload(&compute.Tensor{Dims: []int{len(off)}, F32: off})
	if err != nil {
		be.Free(idxB)
		return nil, nil, 0, 0, err
	}
	return idxB, offB, len(idx), maxSel, nil
}

func (d *DeviceQwen4Attention) qsaAttnConfig(totalSel, maxSel int) compute.Qwen4QSAConfig {
	cfg := d.cfg
	return compute.Qwen4QSAConfig{
		HeadDim: cfg.HeadDim, NHead: cfg.NHead, NHeadKV: cfg.NHeadKV,
		SeqLen: d.qsaSeqLen, TotalSel: totalSel, MaxSel: maxSel,
	}
}

// qsaDeviceAttention runs selected attention directly from the full device
// K/V cache using the compact selection index list.
func (d *DeviceQwen4Attention) qsaDeviceAttention(ctx *qwen4AttentionCtx, qbe compute.Qwen4QSABackend, sel [][]int32) (compute.Buffer, bool, error) {
	idxB, offB, total, maxSel, err := packQSASelection(d.be, sel)
	if err != nil {
		return nil, false, err
	}
	if total == 0 || maxSel > 2304 {
		d.be.Free(idxB)
		d.be.Free(offB)
		return nil, false, nil
	}
	cfg := d.cfg
	hd, nKV := cfg.HeadDim, cfg.NHeadKV
	out, err := d.be.Upload(compute.NewF32(hd, cfg.NHead, d.qsaSeqLen))
	if err != nil {
		d.be.Free(idxB)
		d.be.Free(offB)
		return nil, false, err
	}
	kvLen := d.qsaSeqLen
	if d.chunked {
		kvLen = d.kvLen
	}
	qc := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: cfg.NHead, NHeadKV: nKV,
		SeqLen: d.qsaSeqLen, TotalSel: total, MaxSel: maxSel, KVCacheLen: kvLen,
	}
	kc, vc := ctx.kR, ctx.vn
	if ctx.kAttn != nil {
		kc, vc = ctx.kAttn, ctx.vAttn
	}
	if err := qbe.QSAAttnIndexed(ctx.qR, kc, vc, idxB, offB, out, qc, d.scale); err != nil {
		d.be.Free(idxB)
		d.be.Free(offB)
		d.be.Free(out)
		return nil, false, err
	}
	ctx.qsaSelIdx = idxB
	ctx.qsaSelOff = offB
	ctx.qsaKSel = nil
	ctx.qsaVSel = nil
	ctx.qsaTotal = total
	ctx.qsaMaxSel = maxSel
	ctx.qsaDevice = true
	return out, true, nil
}

// qsaDeviceBackward runs indexed selected attention backward. Only the
// current chunk's K/V gradients are materialised.
func (d *DeviceQwen4Attention) qsaDeviceBackward(ctx *qwen4AttentionCtx, qbe compute.Qwen4QSABackend, dOut compute.Buffer) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	cfg := d.cfg
	hd, nKV, T := cfg.HeadDim, cfg.NHeadKV, d.qsaSeqLen
	kvLen := T
	if d.chunked {
		kvLen = d.kvLen
	}
	qc := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: cfg.NHead, NHeadKV: nKV,
		SeqLen: T, TotalSel: ctx.qsaTotal, MaxSel: ctx.qsaMaxSel, KVCacheLen: kvLen,
	}
	dQ, err := d.be.Upload(compute.NewF32(hd, cfg.NHead, T))
	if err != nil {
		return nil, nil, nil, err
	}
	dK, err := d.be.Upload(compute.NewF32(hd, nKV, T))
	if err != nil {
		d.be.Free(dQ)
		return nil, nil, nil, err
	}
	dV, err := d.be.Upload(compute.NewF32(hd, nKV, T))
	if err != nil {
		d.be.Free(dQ)
		d.be.Free(dK)
		return nil, nil, nil, err
	}
	kc, vc := ctx.kR, ctx.vn
	if ctx.kAttn != nil {
		kc, vc = ctx.kAttn, ctx.vAttn
	}
	if err := qbe.QSAAttnBackIndexed(ctx.qR, kc, vc, ctx.qsaSelIdx, ctx.qsaSelOff, dOut, dQ, dK, dV, qc, d.scale); err != nil {
		d.be.Free(dQ)
		d.be.Free(dK)
		d.be.Free(dV)
		return nil, nil, nil, err
	}
	return dQ, dK, dV, nil
}

// qsaHostUnion builds the per-block shared selection ranges used by the host
// Q8 path. For block-shared selection each query's list is a prefix of the last
// query's list; when that holds the rows are shared, otherwise the queries fall
// back to contiguous per-query copies.
func qsaHostUnion(sel [][]int32, block int) (start, count []float32, abs []int32, maxCount int, err error) {
	if block < 1 {
		block = 1
	}
	T := len(sel)
	start = make([]float32, T)
	count = make([]float32, T)
	for b0 := 0; b0 < T; b0 += block {
		b1 := b0 + block
		if b1 > T {
			b1 = T
		}
		union := sel[b1-1]
		prefix := true
		for i := b0; i < b1 && prefix; i++ {
			if len(sel[i]) > len(union) {
				prefix = false
				break
			}
			for j := range sel[i] {
				if sel[i][j] != union[j] {
					prefix = false
					break
				}
			}
		}
		if prefix {
			base := len(abs)
			abs = append(abs, union...)
			for i := b0; i < b1; i++ {
				start[i] = float32(base)
				count[i] = float32(len(sel[i]))
				if len(sel[i]) > maxCount {
					maxCount = len(sel[i])
				}
			}
			continue
		}
		for i := b0; i < b1; i++ {
			start[i] = float32(len(abs))
			count[i] = float32(len(sel[i]))
			if len(sel[i]) > maxCount {
				maxCount = len(sel[i])
			}
			abs = append(abs, sel[i]...)
		}
	}
	if maxCount > 2304 {
		return nil, nil, nil, 0, fmt.Errorf("train: host QSA selection %d exceeds the kernel limit", maxCount)
	}
	return start, count, abs, maxCount, nil
}

// qsaHostAttention gathers the per-block union of selected Q8 rows into the
// staging buffer and runs compact attention. The K/V prefix lives in host RAM.
func (d *DeviceQwen4Attention) qsaHostAttention(ctx *qwen4AttentionCtx, qbe compute.Qwen4QSABackend, sel [][]int32) (compute.Buffer, error) {
	cfg := d.cfg
	T := len(sel)
	hd, nKV := cfg.HeadDim, cfg.NHeadKV
	start, count, abs, maxCount, err := qsaHostUnion(sel, qwen4.QSABlockSize())
	if err != nil {
		return nil, err
	}
	out, err := d.be.Upload(compute.NewF32(hd, cfg.NHead, T))
	if err != nil {
		return nil, err
	}
	if len(abs) == 0 {
		return out, nil
	}
	if err := d.ensureStage(len(abs)); err != nil {
		d.be.Free(out)
		return nil, err
	}
	kvbe, ok := d.be.(compute.Qwen4KVBackend)
	if !ok {
		d.be.Free(out)
		return nil, fmt.Errorf("train: backend lacks Qwen4KVBackend")
	}
	if err := d.kHost.stage(kvbe, d.kStage, hd, nKV, 0, abs, d.stageScratchK); err != nil {
		d.be.Free(out)
		return nil, err
	}
	if err := d.vHost.stage(kvbe, d.vStage, hd, nKV, 0, abs, d.stageScratchV); err != nil {
		d.be.Free(out)
		return nil, err
	}
	startB, err := d.be.Upload(&compute.Tensor{Dims: []int{T}, F32: start})
	if err != nil {
		d.be.Free(out)
		return nil, err
	}
	countB, err := d.be.Upload(&compute.Tensor{Dims: []int{T}, F32: count})
	if err != nil {
		d.be.Free(out)
		d.be.Free(startB)
		return nil, err
	}
	absF := make([]float32, len(abs))
	for i, v := range abs {
		absF[i] = float32(v)
	}
	absB, err := d.be.Upload(&compute.Tensor{Dims: []int{len(absF)}, F32: absF})
	if err != nil {
		d.be.Free(out)
		d.be.Free(startB)
		d.be.Free(countB)
		return nil, err
	}
	qc := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: cfg.NHead, NHeadKV: nKV,
		SeqLen: T, TotalSel: len(abs), MaxSel: maxCount,
	}
	if err := qbe.QSAAttnCompact(ctx.qR, d.kStage, d.vStage, startB, countB, out, qc, d.scale); err != nil {
		d.be.Free(out)
		d.be.Free(startB)
		d.be.Free(countB)
		d.be.Free(absB)
		return nil, err
	}
	ctx.qsaHost = true
	ctx.qsaStart, ctx.qsaCount, ctx.qsaAbs = startB, countB, absB
	ctx.qsaStageK, ctx.qsaStageV = d.kStage, d.vStage
	ctx.qsaCompactTotal, ctx.qsaCompactMax = len(abs), maxCount
	return out, nil
}

// qsaHostBackward runs compact attention backward over the staged union. Only
// current-chunk K/V gradients are materialised.
func (d *DeviceQwen4Attention) qsaHostBackward(ctx *qwen4AttentionCtx, qbe compute.Qwen4QSABackend, dOut compute.Buffer) (compute.Buffer, compute.Buffer, compute.Buffer, error) {
	cfg := d.cfg
	hd, nKV, T := cfg.HeadDim, cfg.NHeadKV, d.qsaSeqLen
	dQ, err := d.be.Upload(compute.NewF32(hd, cfg.NHead, T))
	if err != nil {
		return nil, nil, nil, err
	}
	dK, err := d.be.Upload(compute.NewF32(hd, nKV, T))
	if err != nil {
		d.be.Free(dQ)
		return nil, nil, nil, err
	}
	dV, err := d.be.Upload(compute.NewF32(hd, nKV, T))
	if err != nil {
		d.be.Free(dQ)
		d.be.Free(dK)
		return nil, nil, nil, err
	}
	qc := compute.Qwen4QSAConfig{
		HeadDim: hd, NHead: cfg.NHead, NHeadKV: nKV,
		SeqLen: T, TotalSel: ctx.qsaCompactTotal, MaxSel: ctx.qsaCompactMax,
	}
	if err := qbe.QSAAttnBackCompact(ctx.qR, ctx.qsaStageK, ctx.qsaStageV, ctx.qsaStart, ctx.qsaCount,
		ctx.qsaAbs, dOut, dQ, dK, dV, qc, d.kvLen-T, d.scale); err != nil {
		d.be.Free(dQ)
		d.be.Free(dK)
		d.be.Free(dV)
		return nil, nil, nil, err
	}
	return dQ, dK, dV, nil
}

func (d *DeviceQwen4Attention) superPool(qbe compute.Qwen4QSABackend, kRaw compute.Buffer, positions []int32, qc compute.Qwen4QSAConfig) error {
	r := qc.R
	superR := r * qwen4.QSASuperSize()
	if len(positions) < superR {
		return nil
	}
	superCfg := qc
	superCfg.R = superR
	superCfg.NGroups = d.qsa.maxSupers
	newRaw, newPos, err := qbe.QSAPoolChunk(kRaw, d.indexerKNormB, d.qsa.superRaw,
		d.qsa.superPooled, d.qsa.superPos, positions, superCfg, d.qsa.nSupers,
		d.qsa.superRawCount, d.qsa.superGroupPos)
	if err != nil {
		return err
	}
	d.qsa.nSupers += (d.qsa.superRawCount + len(positions)) / superR
	d.qsa.superRawCount = newRaw
	d.qsa.superGroupPos = newPos
	return nil
}

// qsaDeviceAppendKeys feeds the indexer keys of a dense chunk into the
// persistent QSA pool state. It mirrors the host path, which appends keys even
// when the chunk is still on dense attention.
func (d *DeviceQwen4Attention) qsaDeviceAppendKeys(qbe compute.Qwen4QSABackend, x compute.Buffer, positions []int32) error {
	cfg := d.cfg
	T := len(positions)
	idxDim, nIdx := cfg.IndexerDim, cfg.IndexerNHead
	r := cfg.CompressRatio(d.il)
	block := qwen4.QSABlockSize()
	budget := cfg.IndexerTopK / r
	if budget <= 0 {
		budget = 1
	}
	nrot := cfg.NRot
	if nrot > idxDim {
		nrot = idxDim
	}
	maxSeq := d.qsaMaxSeq
	if maxSeq < T {
		maxSeq = T
	}
	if err := d.ensureQSA(maxSeq, T, r, block, budget, idxDim, nIdx, true); err != nil {
		return err
	}
	baseGroup, rawCount, groupPos := d.qsa.nGroups, d.qsa.rawCount, d.qsa.groupPos
	kRaw, uK, err := d.indexerK.forward(x)
	if err != nil {
		return err
	}
	defer d.be.Free(uK)
	qc := compute.Qwen4QSAConfig{
		IdxDim: idxDim, NHead: nIdx, R: r, NGroups: d.qsa.maxGroups, SeqLen: T,
		BlockSize: block, Budget: budget, RotDims: nrot, RopeTheta: cfg.RopeTheta, Eps: cfg.RmsEps,
	}
	newRaw, newPos, err := qbe.QSAPoolChunk(kRaw, d.indexerKNormB, d.qsa.raw, d.qsa.pooled, d.qsa.pooledPos, positions, qc, baseGroup, rawCount, groupPos)
	if err != nil {
		return err
	}
	d.qsa.nGroups = baseGroup + (rawCount+T)/r
	d.qsa.rawCount = newRaw
	d.qsa.groupPos = newPos
	return d.superPool(qbe, kRaw, positions, qc)
}
