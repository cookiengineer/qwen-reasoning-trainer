package cpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func qsaBlocks(cfg compute.Qwen4QSAConfig) int {
	if cfg.BlockSize <= 0 || cfg.SeqLen <= 0 {
		return 0
	}
	return (cfg.SeqLen + cfg.BlockSize - 1) / cfg.BlockSize
}

func qsaCheck(cfg compute.Qwen4QSAConfig) error {
	if cfg.IdxDim <= 0 || cfg.R <= 0 || cfg.NGroups < 0 || cfg.SeqLen <= 0 {
		return fmt.Errorf("cpu: invalid QSA config")
	}
	if cfg.RotDims <= 0 || cfg.RotDims > cfg.IdxDim || cfg.RotDims%2 != 0 {
		return fmt.Errorf("cpu: invalid QSA rope dimensions %d", cfg.RotDims)
	}
	return nil
}

// QSAPool implements compute.Qwen4QSABackend.
func (b *Backend) QSAPool(kRaw, kNorm, pooled, pooledPos compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig, baseGroup int) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	tk, err := tensor(kRaw)
	if err != nil {
		return err
	}
	tn, err := tensor(kNorm)
	if err != nil {
		return err
	}
	tp, err := tensor(pooled)
	if err != nil {
		return err
	}
	tpp, err := tensor(pooledPos)
	if err != nil {
		return err
	}
	groups := cfg.SeqLen / cfg.R
	if len(positions) < cfg.SeqLen || len(tk.F32) != cfg.IdxDim*cfg.SeqLen ||
		len(tn.F32) < cfg.IdxDim || len(tp.F32) < cfg.IdxDim*cfg.NGroups ||
		len(tpp.F32) < cfg.NGroups || baseGroup < 0 || baseGroup+groups > cfg.NGroups {
		return compute.ErrShape
	}
	for g := 0; g < groups; g++ {
		pos := positions[g*cfg.R]
		mean := compute.NewF32(cfg.IdxDim, 1, 1)
		for d := 0; d < cfg.IdxDim; d++ {
			var sum float32
			for j := 0; j < cfg.R; j++ {
				sum += tk.F32[(g*cfg.R+j)*cfg.IdxDim+d]
			}
			mean.F32[d] = sum / float32(cfg.R)
		}
		mean = compute.RMSNorm(mean, tn.F32, cfg.Eps)
		mean, err = compute.RoPENeoX(mean, []int32{pos}, cfg.RopeTheta, cfg.RotDims)
		if err != nil {
			return err
		}
		copy(tp.F32[(baseGroup+g)*cfg.IdxDim:], mean.F32)
		tpp.F32[baseGroup+g] = float32(pos)
	}
	return nil
}

// QSAPrepareQ implements compute.Qwen4QSABackend.
func (b *Backend) QSAPrepareQ(qRaw, qNorm, qIdx compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	tr, err := tensor(qRaw)
	if err != nil {
		return err
	}
	tn, err := tensor(qNorm)
	if err != nil {
		return err
	}
	to, err := tensor(qIdx)
	if err != nil {
		return err
	}
	if len(positions) < cfg.SeqLen || len(tr.F32) != cfg.NHead*cfg.IdxDim*cfg.SeqLen ||
		len(tn.F32) < cfg.IdxDim || len(to.F32) < cfg.IdxDim*cfg.NHead*cfg.SeqLen {
		return compute.ErrShape
	}
	tmp := compute.NewF32(cfg.IdxDim, cfg.NHead, cfg.SeqLen)
	for t := 0; t < cfg.SeqLen; t++ {
		for h := 0; h < cfg.NHead; h++ {
			base := h*cfg.IdxDim + t*cfg.NHead*cfg.IdxDim
			for d := 0; d < cfg.IdxDim; d++ {
				tmp.F32[d+h*cfg.IdxDim+t*cfg.NHead*cfg.IdxDim] = tr.F32[base+d]
			}
		}
	}
	tmp = compute.RMSNorm(tmp, tn.F32, cfg.Eps)
	tmp, err = compute.RoPENeoX(tmp, positions[:cfg.SeqLen], cfg.RopeTheta, cfg.RotDims)
	if err != nil {
		return err
	}
	copy(to.F32, tmp.F32)
	return nil
}

// QSAScore implements compute.Qwen4QSABackend.
func (b *Backend) QSAScore(qIdx, pooled, scores compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig) error {
	if err := qsaCheck(cfg); err != nil {
		return err
	}
	if cfg.BlockSize <= 0 {
		return fmt.Errorf("cpu: invalid QSA block size")
	}
	tq, err := tensor(qIdx)
	if err != nil {
		return err
	}
	tp, err := tensor(pooled)
	if err != nil {
		return err
	}
	ts, err := tensor(scores)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if len(tq.F32) < cfg.IdxDim*cfg.NHead*cfg.SeqLen || len(tp.F32) < cfg.IdxDim*cfg.NGroups ||
		len(ts.F32) < nBlocks*cfg.NGroups || len(positions) < cfg.SeqLen {
		return compute.ErrShape
	}
	invIdx := float32(1 / math.Sqrt(float64(cfg.IdxDim)))
	for b := 0; b < nBlocks; b++ {
		q := b * cfg.BlockSize
		if q >= cfg.SeqLen {
			q = cfg.SeqLen - 1
		}
		nComplete := int(positions[q]) / cfg.R
		if nComplete > cfg.NGroups {
			nComplete = cfg.NGroups
		}
		for g := 0; g < cfg.NGroups; g++ {
			if g >= nComplete {
				ts.F32[b*cfg.NGroups+g] = float32(math.Inf(-1))
				continue
			}
			var sum float32
			for h := 0; h < cfg.NHead; h++ {
				qbase := h*cfg.IdxDim + q*cfg.NHead*cfg.IdxDim
				pbase := g * cfg.IdxDim
				var dot float32
				for d := 0; d < cfg.IdxDim; d++ {
					dot += tq.F32[qbase+d] * tp.F32[pbase+d]
				}
				if dot > 0 {
					sum += dot
				}
			}
			ts.F32[b*cfg.NGroups+g] = sum * invIdx
		}
	}
	return nil
}

// QSATopK implements compute.Qwen4QSABackend.
func (b *Backend) QSATopK(scores, groups, counts compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if cfg.Budget <= 0 || cfg.BlockSize <= 0 || cfg.NGroups < 0 || cfg.SeqLen <= 0 {
		return fmt.Errorf("cpu: invalid QSA top-k config")
	}
	ts, err := tensor(scores)
	if err != nil {
		return err
	}
	tg, err := tensor(groups)
	if err != nil {
		return err
	}
	tc, err := tensor(counts)
	if err != nil {
		return err
	}
	nBlocks := qsaBlocks(cfg)
	if len(ts.F32) < nBlocks*cfg.NGroups || len(tg.F32) < nBlocks*cfg.Budget || len(tc.F32) < nBlocks {
		return compute.ErrShape
	}
	type cand struct {
		score float32
		g     int
	}
	for b := 0; b < nBlocks; b++ {
		cands := make([]cand, 0, cfg.NGroups)
		for g := 0; g < cfg.NGroups; g++ {
			s := ts.F32[b*cfg.NGroups+g]
			if math.IsInf(float64(s), -1) {
				continue
			}
			cands = append(cands, cand{score: s, g: g})
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].score == cands[j].score {
				return cands[i].g < cands[j].g
			}
			return cands[i].score > cands[j].score
		})
		keep := cfg.Budget
		if keep > len(cands) {
			keep = len(cands)
		}
		for k := 0; k < keep; k++ {
			tg.F32[b*cfg.Budget+k] = float32(cands[k].g)
		}
		tc.F32[b] = float32(keep)
	}
	return nil
}

func qsaAttnCheck(cfg compute.Qwen4QSAConfig) error {
	if cfg.HeadDim <= 0 || cfg.NHead <= 0 || cfg.NHeadKV <= 0 || cfg.NHead%cfg.NHeadKV != 0 ||
		cfg.SeqLen <= 0 || cfg.TotalSel < 0 || cfg.KVCacheLen < 0 ||
		(cfg.KVCacheLen > 0 && cfg.KVCacheLen < cfg.SeqLen) {
		return fmt.Errorf("cpu: invalid QSA attention config")
	}
	return nil
}

func qsaKVLen(cfg compute.Qwen4QSAConfig) int {
	if cfg.KVCacheLen > 0 {
		return cfg.KVCacheLen
	}
	return cfg.SeqLen
}

// QSAGather implements compute.Qwen4QSABackend.
func (b *Backend) QSAGather(kc, vc, selIdx, selOff, kSel, vSel compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tk, err := tensor(kc)
	if err != nil {
		return err
	}
	tv, err := tensor(vc)
	if err != nil {
		return err
	}
	ti, err := tensor(selIdx)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	tks, err := tensor(kSel)
	if err != nil {
		return err
	}
	tvs, err := tensor(vSel)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	if len(tk.F32) < row*kvLen || len(tv.F32) < row*kvLen ||
		len(ti.F32) < cfg.TotalSel || len(to.F32) < cfg.SeqLen+1 ||
		len(tks.F32) < row*cfg.TotalSel || len(tvs.F32) < row*cfg.TotalSel {
		return compute.ErrShape
	}
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > cfg.TotalSel {
			return compute.ErrShape
		}
		for j := start; j < end; j++ {
			tok := int(ti.F32[j])
			if tok < 0 || tok >= kvLen {
				return compute.ErrShape
			}
			copy(tks.F32[j*row:(j+1)*row], tk.F32[tok*row:(tok+1)*row])
			copy(tvs.F32[j*row:(j+1)*row], tv.F32[tok*row:(tok+1)*row])
		}
	}
	return nil
}

// QSAAttn implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttn(q, kSel, vSel, selOff, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tks, err := tensor(kSel)
	if err != nil {
		return err
	}
	tvs, err := tensor(vSel)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	tout, err := tensor(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(tks.F32) < row*cfg.TotalSel ||
		len(tvs.F32) < row*cfg.TotalSel || len(to.F32) < cfg.SeqLen+1 ||
		len(tout.F32) < hd*nHead*cfg.SeqLen {
		return compute.ErrShape
	}
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > cfg.TotalSel {
			return compute.ErrShape
		}
		n := end - start
		if n == 0 {
			continue
		}
		qq := compute.NewF32(hd, nHead, 1)
		kk := compute.NewF32(hd, nKV, n)
		vv := compute.NewF32(hd, nKV, n)
		for h := 0; h < nHead; h++ {
			copy(qq.F32[h*hd:(h+1)*hd], tq.F32[i*nHead*hd+h*hd:i*nHead*hd+(h+1)*hd])
		}
		for j := start; j < end; j++ {
			copy(kk.F32[(j-start)*row:(j-start+1)*row], tks.F32[j*row:(j+1)*row])
			copy(vv.F32[(j-start)*row:(j-start+1)*row], tvs.F32[j*row:(j+1)*row])
		}
		attn, err := compute.Attention(qq, kk, vv, nHead, nKV, scale, false)
		if err != nil {
			return err
		}
		copy(tout.F32[i*nHead*hd:i*nHead*hd+hd*nHead], attn.F32)
	}
	return nil
}

// QSAAttnBack implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBack(q, kSel, vSel, selOff, dOut, dQ, dKSel, dVSel compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tks, err := tensor(kSel)
	if err != nil {
		return err
	}
	tvs, err := tensor(vSel)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	td, err := tensor(dOut)
	if err != nil {
		return err
	}
	tdq, err := tensor(dQ)
	if err != nil {
		return err
	}
	tdks, err := tensor(dKSel)
	if err != nil {
		return err
	}
	tdvs, err := tensor(dVSel)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(tks.F32) < row*cfg.TotalSel ||
		len(tvs.F32) < row*cfg.TotalSel || len(to.F32) < cfg.SeqLen+1 ||
		len(td.F32) < hd*nHead*cfg.SeqLen || len(tdq.F32) < hd*nHead*cfg.SeqLen ||
		len(tdks.F32) < row*cfg.TotalSel || len(tdvs.F32) < row*cfg.TotalSel {
		return compute.ErrShape
	}
	for i := range tdq.F32 {
		tdq.F32[i] = 0
	}
	for i := range tdks.F32 {
		tdks.F32[i] = 0
	}
	for i := range tdvs.F32 {
		tdvs.F32[i] = 0
	}
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > cfg.TotalSel {
			return compute.ErrShape
		}
		n := end - start
		if n == 0 {
			continue
		}
		qq := compute.NewF32(hd, nHead, 1)
		kk := compute.NewF32(hd, nKV, n)
		vv := compute.NewF32(hd, nKV, n)
		dd := compute.NewF32(hd, nHead, 1)
		for h := 0; h < nHead; h++ {
			copy(qq.F32[h*hd:(h+1)*hd], tq.F32[i*nHead*hd+h*hd:i*nHead*hd+(h+1)*hd])
			copy(dd.F32[h*hd:(h+1)*hd], td.F32[i*nHead*hd+h*hd:i*nHead*hd+(h+1)*hd])
		}
		for j := start; j < end; j++ {
			copy(kk.F32[(j-start)*row:(j-start+1)*row], tks.F32[j*row:(j+1)*row])
			copy(vv.F32[(j-start)*row:(j-start+1)*row], tvs.F32[j*row:(j+1)*row])
		}
		qb, _ := b.Upload(qq)
		kb, _ := b.Upload(kk)
		vb, _ := b.Upload(vv)
		db, _ := b.Upload(dd)
		dqb, dkb, dvb, err := b.AttentionBackward(qb, kb, vb, db, nHead, nKV, scale, false)
		b.Free(qb)
		b.Free(kb)
		b.Free(vb)
		b.Free(db)
		if err != nil {
			return err
		}
		dq, err := b.Download(dqb)
		b.Free(dqb)
		if err != nil {
			return err
		}
		dk, err := b.Download(dkb)
		b.Free(dkb)
		if err != nil {
			return err
		}
		dv, err := b.Download(dvb)
		b.Free(dvb)
		if err != nil {
			return err
		}
		copy(tdq.F32[i*nHead*hd:i*nHead*hd+hd*nHead], dq.F32)
		for j := start; j < end; j++ {
			copy(tdks.F32[j*row:(j+1)*row], dk.F32[(j-start)*row:(j-start+1)*row])
			copy(tdvs.F32[j*row:(j+1)*row], dv.F32[(j-start)*row:(j-start+1)*row])
		}
	}
	return nil
}

// QSAScatter implements compute.Qwen4QSABackend.
func (b *Backend) QSAScatter(selIdx, selOff, dKSel, dVSel, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	ti, err := tensor(selIdx)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	tdks, err := tensor(dKSel)
	if err != nil {
		return err
	}
	tdvs, err := tensor(dVSel)
	if err != nil {
		return err
	}
	tdk, err := tensor(dK)
	if err != nil {
		return err
	}
	tdv, err := tensor(dV)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	if len(ti.F32) < cfg.TotalSel || len(to.F32) < cfg.SeqLen+1 ||
		len(tdks.F32) < row*cfg.TotalSel || len(tdvs.F32) < row*cfg.TotalSel ||
		len(tdk.F32) < row*kvLen || len(tdv.F32) < row*kvLen {
		return compute.ErrShape
	}
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > cfg.TotalSel {
			return compute.ErrShape
		}
		for j := start; j < end; j++ {
			tok := int(ti.F32[j])
			if tok < 0 || tok >= kvLen {
				return compute.ErrShape
			}
			for e := 0; e < row; e++ {
				tdk.F32[tok*row+e] += tdks.F32[j*row+e]
				tdv.F32[tok*row+e] += tdvs.F32[j*row+e]
			}
		}
	}
	return nil
}

// QSAScatterChunk implements compute.Qwen4QSABackend. It drops selected
// tokens that belong to the cache prefix and scatters the chunk-local tokens.
func (b *Backend) QSAScatterChunk(selIdx, selOff, dKSel, dVSel, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, tokenBase int) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	ti, err := tensor(selIdx)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	tdks, err := tensor(dKSel)
	if err != nil {
		return err
	}
	tdvs, err := tensor(dVSel)
	if err != nil {
		return err
	}
	tdk, err := tensor(dK)
	if err != nil {
		return err
	}
	tdv, err := tensor(dV)
	if err != nil {
		return err
	}
	row := cfg.HeadDim * cfg.NHeadKV
	if tokenBase < 0 || len(ti.F32) < cfg.TotalSel || len(to.F32) < cfg.SeqLen+1 ||
		len(tdks.F32) < row*cfg.TotalSel || len(tdvs.F32) < row*cfg.TotalSel ||
		len(tdk.F32) < row*cfg.SeqLen || len(tdv.F32) < row*cfg.SeqLen {
		return compute.ErrShape
	}
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > cfg.TotalSel {
			return compute.ErrShape
		}
		for j := start; j < end; j++ {
			tok := int(ti.F32[j])
			if tok < tokenBase || tok >= tokenBase+cfg.SeqLen {
				continue
			}
			local := tok - tokenBase
			for e := 0; e < row; e++ {
				tdk.F32[local*row+e] += tdks.F32[j*row+e]
				tdv.F32[local*row+e] += tdvs.F32[j*row+e]
			}
		}
	}
	return nil
}

// AllocKV implements compute.Qwen4KVBackend. The CPU backend stores logical
// float32 values and keeps the encoded Q8_0 bytes for checkpoint round-trips.
func (b *Backend) AllocKV(headDim, nKVHeads, capacity int, typ quant.Type) (compute.Buffer, error) {
	if headDim <= 0 || nKVHeads <= 0 || capacity <= 0 {
		return nil, compute.ErrShape
	}
	elems := headDim * nKVHeads * capacity
	switch typ {
	case quant.TypeF32:
	case quant.TypeQ8_0:
		if (headDim*nKVHeads)%32 != 0 {
			return nil, fmt.Errorf("cpu: q8_0 KV cache needs headDim*nHeadKV %% 32, got %d", headDim*nKVHeads)
		}
	default:
		return nil, fmt.Errorf("cpu: unsupported KV cache type %s", typ)
	}
	size, err := typ.Size(int64(elems))
	if err != nil {
		return nil, err
	}
	t := compute.NewF32(headDim, capacity, nKVHeads)
	t.Type = typ
	buf := &buffer{t: t}
	if typ != quant.TypeF32 {
		buf.raw = make([]byte, size)
	}
	return buf, nil
}

func kvBytesPerToken(hd, nKV int) int {
	return (hd * nKV / 32) * 34
}

// WriteKV implements compute.Qwen4KVBackend.
func (b *Backend) WriteKV(cache compute.Buffer, byteOffset int, data []byte) error {
	cb, ok := cache.(*buffer)
	if !ok {
		return fmt.Errorf("cpu: foreign buffer")
	}
	if byteOffset < 0 || len(data) == 0 {
		return compute.ErrShape
	}
	if cb.t.Type == quant.TypeF32 {
		if byteOffset%4 != 0 || byteOffset+len(data) > len(cb.t.F32)*4 {
			return compute.ErrShape
		}
		for i := 0; i+4 <= len(data); i += 4 {
			cb.t.F32[byteOffset/4+i/4] = math.Float32frombits(binary.LittleEndian.Uint32(data[i:]))
		}
		return nil
	}
	if cb.raw == nil || byteOffset+len(data) > len(cb.raw) {
		return compute.ErrShape
	}
	copy(cb.raw[byteOffset:], data)
	start := byteOffset / 34 * 34
	if err := quant.DecodeQ8_0KV(cb.raw[start:], cb.t.F32[start/34*32:]); err != nil {
		return err
	}
	return nil
}

// ReadKV implements compute.Qwen4KVBackend.
func (b *Backend) ReadKV(cache compute.Buffer, byteOffset, n int) ([]byte, error) {
	cb, ok := cache.(*buffer)
	if !ok {
		return nil, fmt.Errorf("cpu: foreign buffer")
	}
	if byteOffset < 0 || n < 0 {
		return nil, compute.ErrShape
	}
	if cb.t.Type == quant.TypeF32 {
		if byteOffset+n > len(cb.t.F32)*4 {
			return nil, compute.ErrShape
		}
		out := make([]byte, n)
		for i := 0; i+4 <= n; i += 4 {
			binary.LittleEndian.PutUint32(out[i:], math.Float32bits(cb.t.F32[byteOffset/4+i/4]))
		}
		return out, nil
	}
	if cb.raw == nil || byteOffset+n > len(cb.raw) {
		return nil, compute.ErrShape
	}
	out := make([]byte, n)
	copy(out, cb.raw[byteOffset:byteOffset+n])
	return out, nil
}

// KVAppend implements compute.Qwen4KVBackend. src is always float32; a Q8_0
// destination is encoded, stored, and reflected back into the logical values.
func (b *Backend) KVAppend(dst, src compute.Buffer, hd, nKV, prefix, chunk int) error {
	cb, ok := dst.(*buffer)
	if !ok {
		return fmt.Errorf("cpu: foreign buffer")
	}
	td := cb.t
	ts, err := tensor(src)
	if err != nil {
		return err
	}
	row := hd * nKV
	if prefix < 0 || chunk < 0 || len(ts.F32) < row*chunk || len(td.F32) < row*(prefix+chunk) {
		return compute.ErrShape
	}
	if td.Type == quant.TypeQ8_0 {
		if (hd*nKV)%32 != 0 {
			return fmt.Errorf("cpu: q8_0 KV append needs headDim*nHeadKV %% 32")
		}
		per := kvBytesPerToken(hd, nKV)
		off := prefix * per
		enc := make([]byte, chunk*per)
		if err := quant.EncodeQ8_0KV(ts.F32[:chunk*row], enc); err != nil {
			return err
		}
		if cb.raw == nil || off+len(enc) > len(cb.raw) {
			return compute.ErrShape
		}
		copy(cb.raw[off:], enc)
		return quant.DecodeQ8_0KV(enc, td.F32[prefix*row:(prefix+chunk)*row])
	}
	copy(td.F32[prefix*row:(prefix+chunk)*row], ts.F32[:chunk*row])
	return nil
}

// QSAPoolChunk implements compute.Qwen4QSABackend.
func (b *Backend) QSAPoolChunk(kRaw, kNorm, raw, pooled, pooledPos compute.Buffer, positions []int32, cfg compute.Qwen4QSAConfig, baseGroup, rawCount int, groupPos int32) (int, int32, error) {
	if err := qsaCheck(cfg); err != nil {
		return 0, 0, err
	}
	if rawCount < 0 || rawCount >= cfg.R || baseGroup < 0 {
		return 0, 0, compute.ErrShape
	}
	tk, err := tensor(kRaw)
	if err != nil {
		return 0, 0, err
	}
	tn, err := tensor(kNorm)
	if err != nil {
		return 0, 0, err
	}
	tr, err := tensor(raw)
	if err != nil {
		return 0, 0, err
	}
	tp, err := tensor(pooled)
	if err != nil {
		return 0, 0, err
	}
	tpp, err := tensor(pooledPos)
	if err != nil {
		return 0, 0, err
	}
	total := rawCount + cfg.SeqLen
	newGroups := total / cfg.R
	newRawCount := total % cfg.R
	if len(positions) < cfg.SeqLen || len(tk.F32) != cfg.IdxDim*cfg.SeqLen ||
		len(tn.F32) < cfg.IdxDim || len(tr.F32) < cfg.IdxDim*cfg.R ||
		len(tp.F32) < cfg.IdxDim*cfg.NGroups || len(tpp.F32) < cfg.NGroups ||
		baseGroup+newGroups > cfg.NGroups {
		return 0, 0, compute.ErrShape
	}
	for g := 0; g < newGroups; g++ {
		firstChunk := g*cfg.R - rawCount
		var posv int32
		if g == 0 && rawCount > 0 {
			posv = groupPos
		} else {
			if firstChunk < 0 || firstChunk >= cfg.SeqLen {
				return 0, 0, compute.ErrShape
			}
			posv = positions[firstChunk]
		}
		mean := compute.NewF32(cfg.IdxDim, 1, 1)
		for d := 0; d < cfg.IdxDim; d++ {
			var sum float32
			for j := 0; j < cfg.R; j++ {
				combined := g*cfg.R + j
				if combined < rawCount {
					sum += tr.F32[combined*cfg.IdxDim+d]
				} else {
					sum += tk.F32[(combined-rawCount)*cfg.IdxDim+d]
				}
			}
			mean.F32[d] = sum / float32(cfg.R)
		}
		mean = compute.RMSNorm(mean, tn.F32, cfg.Eps)
		mean, err = compute.RoPENeoX(mean, []int32{posv}, cfg.RopeTheta, cfg.RotDims)
		if err != nil {
			return 0, 0, err
		}
		copy(tp.F32[(baseGroup+g)*cfg.IdxDim:], mean.F32)
		tpp.F32[baseGroup+g] = float32(posv)
	}
	if newRawCount == 0 {
		return 0, 0, nil
	}
	if newGroups == 0 {
		if rawCount+cfg.SeqLen > cfg.R {
			return 0, 0, compute.ErrShape
		}
		copy(tr.F32[rawCount*cfg.IdxDim:(rawCount+cfg.SeqLen)*cfg.IdxDim], tk.F32[:cfg.SeqLen*cfg.IdxDim])
		pos := groupPos
		if rawCount == 0 {
			pos = positions[0]
		}
		return rawCount + cfg.SeqLen, pos, nil
	}
	start := newGroups*cfg.R - rawCount
	if start < 0 || start+newRawCount > cfg.SeqLen {
		return 0, 0, compute.ErrShape
	}
	copy(tr.F32[:newRawCount*cfg.IdxDim], tk.F32[start*cfg.IdxDim:(start+newRawCount)*cfg.IdxDim])
	return newRawCount, positions[start], nil
}

// QSAAttnIndexed implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnIndexed(q, kc, vc, selIdx, selOff, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tk, err := tensor(kc)
	if err != nil {
		return err
	}
	tv, err := tensor(vc)
	if err != nil {
		return err
	}
	ti, err := tensor(selIdx)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	td, err := tensor(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(tk.F32) < row*kvLen ||
		len(tv.F32) < row*kvLen || len(td.F32) < hd*nHead*cfg.SeqLen ||
		len(to.F32) < cfg.SeqLen+1 {
		return compute.ErrShape
	}
	group := nHead / nKV
	logits := make([]float64, cfg.MaxSel)
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > len(ti.F32) {
			return compute.ErrShape
		}
		n := end - start
		if n > cfg.MaxSel {
			return compute.ErrShape
		}
		if n == 0 {
			continue
		}
		for h := 0; h < nHead; h++ {
			kv := h / group
			qb := (i*nHead + h) * hd
			best := math.Inf(-1)
			for j := 0; j < n; j++ {
				tok := int(ti.F32[start+j])
				if tok < 0 || tok >= kvLen {
					return compute.ErrShape
				}
				kb := tok*row + kv*hd
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(tq.F32[qb+d]) * float64(tk.F32[kb+d])
				}
				dot *= float64(scale)
				logits[j] = dot
				if dot > best {
					best = dot
				}
			}
			var sum float64
			for j := 0; j < n; j++ {
				e := math.Exp(logits[j] - best)
				logits[j] = e
				sum += e
			}
			for d := 0; d < hd; d++ {
				var acc float64
				for j := 0; j < n; j++ {
					tok := int(ti.F32[start+j])
					vb := tok*row + kv*hd
					acc += logits[j] * float64(tv.F32[vb+d])
				}
				td.F32[qb+d] = float32(acc / sum)
			}
		}
	}
	return nil
}

// QSAAttnBackIndexed implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBackIndexed(q, kc, vc, selIdx, selOff, dOut, dQ, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tk, err := tensor(kc)
	if err != nil {
		return err
	}
	tv, err := tensor(vc)
	if err != nil {
		return err
	}
	ti, err := tensor(selIdx)
	if err != nil {
		return err
	}
	to, err := tensor(selOff)
	if err != nil {
		return err
	}
	td, err := tensor(dOut)
	if err != nil {
		return err
	}
	tdq, err := tensor(dQ)
	if err != nil {
		return err
	}
	tdk, err := tensor(dK)
	if err != nil {
		return err
	}
	tdv, err := tensor(dV)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	kvLen := qsaKVLen(cfg)
	tokenBase := kvLen - cfg.SeqLen
	if tokenBase < 0 {
		return compute.ErrShape
	}
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(tk.F32) < row*kvLen ||
		len(tv.F32) < row*kvLen || len(td.F32) < hd*nHead*cfg.SeqLen ||
		len(tdq.F32) < hd*nHead*cfg.SeqLen || len(tdk.F32) < row*cfg.SeqLen ||
		len(tdv.F32) < row*cfg.SeqLen || len(to.F32) < cfg.SeqLen+1 {
		return compute.ErrShape
	}
	group := nHead / nKV
	logits := make([]float64, cfg.MaxSel)
	dp := make([]float64, cfg.MaxSel)
	for i := 0; i < cfg.SeqLen; i++ {
		start, end := int(to.F32[i]), int(to.F32[i+1])
		if start < 0 || end < start || end > len(ti.F32) {
			return compute.ErrShape
		}
		n := end - start
		if n > cfg.MaxSel {
			return compute.ErrShape
		}
		if n == 0 {
			continue
		}
		for h := 0; h < nHead; h++ {
			kv := h / group
			qb := (i*nHead + h) * hd
			best := math.Inf(-1)
			for j := 0; j < n; j++ {
				tok := int(ti.F32[start+j])
				if tok < 0 || tok >= kvLen {
					return compute.ErrShape
				}
				kb := tok*row + kv*hd
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(tq.F32[qb+d]) * float64(tk.F32[kb+d])
				}
				dot *= float64(scale)
				logits[j] = dot
				if dot > best {
					best = dot
				}
			}
			var sum float64
			for j := 0; j < n; j++ {
				e := math.Exp(logits[j] - best)
				logits[j] = e
				sum += e
			}
			for j := 0; j < n; j++ {
				logits[j] /= sum
			}
			var pd float64
			for j := 0; j < n; j++ {
				tok := int(ti.F32[start+j])
				vb := tok*row + kv*hd
				var acc float64
				for d := 0; d < hd; d++ {
					acc += float64(td.F32[qb+d]) * float64(tv.F32[vb+d])
				}
				dp[j] = acc
				pd += logits[j] * acc
			}
			for d := 0; d < hd; d++ {
				tdq.F32[qb+d] = 0
			}
			for j := 0; j < n; j++ {
				tok := int(ti.F32[start+j])
				local := tok - tokenBase
				kb := tok*row + kv*hd
				dDot := logits[j] * (dp[j] - pd) * float64(scale)
				for d := 0; d < hd; d++ {
					tdq.F32[qb+d] += float32(dDot * float64(tk.F32[kb+d]))
					if local >= 0 && local < cfg.SeqLen {
						ob := local*row + kv*hd
						tdk.F32[ob+d] += float32(dDot * float64(tq.F32[qb+d]))
						tdv.F32[ob+d] += float32(logits[j] * float64(td.F32[qb+d]))
					}
				}
			}
		}
	}
	return nil
}

// QSAAttnCompact implements compute.Qwen4QSABackend. Query i reads count[i]
// contiguous compact rows starting at start[i].
func (b *Backend) QSAAttnCompact(q, kc, vc, start, count, out compute.Buffer, cfg compute.Qwen4QSAConfig, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tk, err := tensor(kc)
	if err != nil {
		return err
	}
	tv, err := tensor(vc)
	if err != nil {
		return err
	}
	ts, err := tensor(start)
	if err != nil {
		return err
	}
	tc, err := tensor(count)
	if err != nil {
		return err
	}
	to, err := tensor(out)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(ts.F32) < cfg.SeqLen ||
		len(tc.F32) < cfg.SeqLen || len(to.F32) < hd*nHead*cfg.SeqLen ||
		len(tk.F32) < row*cfg.TotalSel || len(tv.F32) < row*cfg.TotalSel {
		return compute.ErrShape
	}
	group := nHead / nKV
	logits := make([]float64, cfg.MaxSel)
	for i := 0; i < cfg.SeqLen; i++ {
		base := int(ts.F32[i])
		n := int(tc.F32[i])
		if base < 0 || n < 0 || base+n > cfg.TotalSel {
			return compute.ErrShape
		}
		if n == 0 {
			continue
		}
		if n > cfg.MaxSel {
			return compute.ErrShape
		}
		for h := 0; h < nHead; h++ {
			kv := h / group
			qb := (i*nHead + h) * hd
			best := math.Inf(-1)
			for j := 0; j < n; j++ {
				kb := (base+j)*row + kv*hd
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(tq.F32[qb+d]) * float64(tk.F32[kb+d])
				}
				dot *= float64(scale)
				logits[j] = dot
				if dot > best {
					best = dot
				}
			}
			var sum float64
			for j := 0; j < n; j++ {
				e := math.Exp(logits[j] - best)
				logits[j] = e
				sum += e
			}
			for d := 0; d < hd; d++ {
				var acc float64
				for j := 0; j < n; j++ {
					vb := (base+j)*row + kv*hd
					acc += logits[j] * float64(tv.F32[vb+d])
				}
				to.F32[qb+d] = float32(acc / sum)
			}
		}
	}
	return nil
}

// QSAAttnBackCompact implements compute.Qwen4QSABackend.
func (b *Backend) QSAAttnBackCompact(q, kc, vc, start, count, abs, dOut, dQ, dK, dV compute.Buffer, cfg compute.Qwen4QSAConfig, tokenBase int, scale float32) error {
	if err := qsaAttnCheck(cfg); err != nil {
		return err
	}
	tq, err := tensor(q)
	if err != nil {
		return err
	}
	tk, err := tensor(kc)
	if err != nil {
		return err
	}
	tv, err := tensor(vc)
	if err != nil {
		return err
	}
	ts, err := tensor(start)
	if err != nil {
		return err
	}
	tc, err := tensor(count)
	if err != nil {
		return err
	}
	ta, err := tensor(abs)
	if err != nil {
		return err
	}
	td, err := tensor(dOut)
	if err != nil {
		return err
	}
	tdq, err := tensor(dQ)
	if err != nil {
		return err
	}
	tdk, err := tensor(dK)
	if err != nil {
		return err
	}
	tdv, err := tensor(dV)
	if err != nil {
		return err
	}
	hd, nHead, nKV := cfg.HeadDim, cfg.NHead, cfg.NHeadKV
	row := hd * nKV
	if len(tq.F32) < hd*nHead*cfg.SeqLen || len(ts.F32) < cfg.SeqLen ||
		len(tc.F32) < cfg.SeqLen || len(ta.F32) < cfg.TotalSel ||
		len(td.F32) < hd*nHead*cfg.SeqLen || len(tdq.F32) < hd*nHead*cfg.SeqLen ||
		len(tdk.F32) < row*cfg.SeqLen || len(tdv.F32) < row*cfg.SeqLen ||
		len(tk.F32) < row*cfg.TotalSel || len(tv.F32) < row*cfg.TotalSel || tokenBase < 0 {
		return compute.ErrShape
	}
	group := nHead / nKV
	logits := make([]float64, cfg.MaxSel)
	dp := make([]float64, cfg.MaxSel)
	for i := 0; i < cfg.SeqLen; i++ {
		base := int(ts.F32[i])
		n := int(tc.F32[i])
		if base < 0 || n < 0 || base+n > cfg.TotalSel {
			return compute.ErrShape
		}
		if n == 0 {
			continue
		}
		if n > cfg.MaxSel {
			return compute.ErrShape
		}
		for h := 0; h < nHead; h++ {
			kv := h / group
			qb := (i*nHead + h) * hd
			best := math.Inf(-1)
			for j := 0; j < n; j++ {
				kb := (base+j)*row + kv*hd
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(tq.F32[qb+d]) * float64(tk.F32[kb+d])
				}
				dot *= float64(scale)
				logits[j] = dot
				if dot > best {
					best = dot
				}
			}
			var sum float64
			for j := 0; j < n; j++ {
				e := math.Exp(logits[j] - best)
				logits[j] = e
				sum += e
			}
			var pd float64
			for j := 0; j < n; j++ {
				vb := (base+j)*row + kv*hd
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(td.F32[qb+d]) * float64(tv.F32[vb+d])
				}
				dp[j] = dot
				pd += (logits[j] / sum) * dot
			}
			for d := 0; d < hd; d++ {
				tdq.F32[qb+d] = 0
			}
			for j := 0; j < n; j++ {
				p := logits[j] / sum
				dDot := p * (dp[j] - pd) * float64(scale)
				kb := (base+j)*row + kv*hd
				for d := 0; d < hd; d++ {
					tdq.F32[qb+d] += float32(dDot * float64(tk.F32[kb+d]))
				}
				tok := int(ta.F32[base+j])
				if tok < tokenBase || tok >= tokenBase+cfg.SeqLen {
					continue
				}
				local := tok - tokenBase
				ob := local*row + kv*hd
				for d := 0; d < hd; d++ {
					tdk.F32[ob+d] += float32(dDot * float64(tq.F32[qb+d]))
					tdv.F32[ob+d] += float32(p * float64(td.F32[qb+d]))
				}
			}
		}
	}
	return nil
}
