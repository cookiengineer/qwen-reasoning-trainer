package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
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
	if qwen4.QSADeviceEnabled() {
		if qbe, ok := be.(compute.Qwen4QSABackend); ok {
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
	capacity, seqCap, nGroups, nBlocks, budget      int
}

func (s *devQSAState) release(be compute.Backend) {
	if s == nil {
		return
	}
	freeBufs(be, &s.pooled, &s.pooledPos, &s.qIdx, &s.scores, &s.groups, &s.counts)
	*s = devQSAState{}
}

func (d *DeviceQwen4Attention) ensureQSA(T, r, block, budget, idxDim, nIdx int) error {
	if d.qsa == nil {
		d.qsa = &devQSAState{}
	}
	s := d.qsa
	nGroups := T / r
	nBlocks := (T + block - 1) / block
	if int64(nBlocks)*int64(nGroups) > 64<<20 {
		return fmt.Errorf("train: QSA device score buffer would need %d elements; set QWEN4_QSA_BLOCK", int64(nBlocks)*int64(nGroups))
	}
	if s.pooled != nil && s.capacity >= nGroups && s.seqCap >= T && s.nBlocks >= nBlocks && s.budget == budget {
		s.nGroups = nGroups
		s.nBlocks = nBlocks
		return nil
	}
	s.release(d.be)
	s.capacity = nGroups + 2
	s.seqCap = T
	s.nGroups = nGroups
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
	return nil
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
	if err := d.ensureQSA(T, r, block, budget, idxDim, nIdx); err != nil {
		return nil, err
	}
	qc := compute.Qwen4QSAConfig{
		IdxDim: idxDim, NHead: nIdx, R: r, NGroups: d.qsa.nGroups, SeqLen: T,
		BlockSize: block, Budget: budget, RotDims: nrot, RopeTheta: cfg.RopeTheta, Eps: cfg.RmsEps,
	}
	if err := qbe.QSAPool(kRaw, d.indexerKNormB, d.qsa.pooled, d.qsa.pooledPos, positions, qc, 0); err != nil {
		return nil, err
	}
	if err := qbe.QSAPrepareQ(qRaw, d.indexerQNormB, d.qsa.qIdx, positions, qc); err != nil {
		return nil, err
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
	sel := make([][]int32, T)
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
