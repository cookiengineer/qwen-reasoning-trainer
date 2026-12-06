package train

import (
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// qsaSelectForLayer is the real selector with an explicit compress ratio.
func qsaSelectForLayer(cfg *qwen4.Config, lw *qwen4.LayerWeights, r int, qRaw, kRaw *compute.Tensor, positions []int32) ([][]int32, error) {
	idxDim, nIdx := cfg.IndexerDim, cfg.IndexerNHead
	T := len(positions)
	if idxDim <= 0 || nIdx <= 0 || r <= 0 {
		return nil, fmt.Errorf("qsa: invalid config")
	}
	qIdx := compute.NewF32(idxDim, nIdx, T)
	for t := 0; t < T; t++ {
		for h := 0; h < nIdx; h++ {
			base := h*idxDim + t*nIdx*idxDim
			for d := 0; d < idxDim; d++ {
				qIdx.F32[d+h*idxDim+t*nIdx*idxDim] = qRaw.F32[base+d]
			}
		}
	}
	qIdx = compute.RMSNorm(qIdx, lw.IndexerQNorm, cfg.RmsEps)
	nrot := cfg.NRot
	if nrot > idxDim {
		nrot = idxDim
	}
	var err error
	qIdx, err = compute.RoPENeoX(qIdx, positions, cfg.RopeTheta, nrot)
	if err != nil {
		return nil, err
	}
	pooled := make([]float32, 0)
	pooledPos := make([]int32, 0)
	raw := make([]float32, r*idxDim)
	rawCount := 0
	groupPos := int32(0)
	for i := 0; i < T; i++ {
		if rawCount == 0 {
			groupPos = positions[i]
		}
		copy(raw[rawCount*idxDim:(rawCount+1)*idxDim], kRaw.F32[i*idxDim:(i+1)*idxDim])
		rawCount++
		if rawCount != r {
			continue
		}
		mean := compute.NewF32(idxDim, 1, 1)
		for d := 0; d < idxDim; d++ {
			var sum float32
			for j := 0; j < r; j++ {
				sum += raw[j*idxDim+d]
			}
			mean.F32[d] = sum / float32(r)
		}
		mean = compute.RMSNorm(mean, lw.IndexerKNorm, cfg.RmsEps)
		mean, err = compute.RoPENeoX(mean, []int32{groupPos}, cfg.RopeTheta, nrot)
		if err != nil {
			return nil, err
		}
		pooled = append(pooled, mean.F32...)
		pooledPos = append(pooledPos, groupPos)
		rawCount = 0
	}
	nGroups := len(pooled) / idxDim
	budget := cfg.IndexerTopK / r
	if budget <= 0 {
		budget = 1
	}
	invIdx := float32(1 / math.Sqrt(float64(idxDim)))
	scores := make([]float32, nGroups)
	order := make([]int, nGroups)
	out := make([][]int32, T)
	for i := 0; i < T; i++ {
		p := int(positions[i])
		nComplete := p / r
		if nComplete > nGroups {
			nComplete = nGroups
		}
		for g := 0; g < nComplete; g++ {
			var sum float32
			for h := 0; h < nIdx; h++ {
				var dot float32
				for d := 0; d < idxDim; d++ {
					dot += qIdx.F32[d+h*idxDim+i*nIdx*idxDim] * pooled[g*idxDim+d]
				}
				if dot > 0 {
					sum += dot
				}
			}
			scores[g] = sum * invIdx
			order[g] = g
		}
		sort.Slice(order[:nComplete], func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
		keep := budget
		if keep > nComplete {
			keep = nComplete
		}
		sel := make([]int32, 0, keep*r+r)
		for k := 0; k < keep; k++ {
			g := order[k]
			for j := 0; j < r; j++ {
				sel = append(sel, int32(g*r+j))
			}
		}
		for idx := nComplete * r; idx < p; idx++ {
			sel = append(sel, int32(idx))
		}
		out[i] = sel
	}
	return out, nil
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
	qRaw, err := be.Download(qb)
	be.Free(qb)
	be.Free(uQ)
	if err != nil {
		return nil, nil, err
	}
	kb, uK, err := d.indexerK.forward(ctx.x)
	if err != nil {
		return nil, nil, err
	}
	kRaw, err := be.Download(kb)
	be.Free(kb)
	be.Free(uK)
	if err != nil {
		return nil, nil, err
	}
	sel, err := qsaSelectForLayer(cfg, d.lw, r, qRaw, kRaw, positions)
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
