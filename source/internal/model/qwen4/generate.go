package qwen4

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// SpecStats reports MTP draft acceptance for one speculative generation.
type SpecStats struct {
	Rounds   int
	Drafted  int
	Accepted int
}

// Rate is the accepted-draft fraction; it is zero when nothing was drafted.
func (s *SpecStats) Rate() float64 {
	if s == nil || s.Drafted == 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Drafted)
}

// GenerateOptions controls greedy generation. DraftMax is only used when
// Speculative is true and the model has an MTP block.
type GenerateOptions struct {
	MaxTokens   int
	Speculative bool
	DraftMax    int
	IsEOS       func(int32) bool
	SpecStats   *SpecStats
}

// Generate runs greedy decoding with optional MTP speculative drafting. The
// speculative path verifies drafts against the live trunk one token at a time,
// so it produces exactly the same token sequence as plain greedy decoding.
func (m *Model) Generate(prompt []int32, opts GenerateOptions) ([]int32, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("qwen4: empty prompt")
	}
	if opts.MaxTokens <= 0 {
		return nil, nil
	}
	isEOS := opts.IsEOS
	if isEOS == nil {
		isEOS = func(int32) bool { return false }
	}
	st := NewState(m.Cfg)
	res, err := m.Forward(prompt, ForwardOptions{State: st, LastTokenOnly: true, CaptureHidden: true})
	if err != nil {
		return nil, err
	}
	generated := make([]int32, 0, opts.MaxTokens)
	pos := len(prompt)
	spec := opts.Speculative && m.W.MTP != nil
	draftMax := opts.DraftMax
	if draftMax < 1 {
		draftMax = 1
	}
	n, hc := m.Cfg.NEmbd, m.Cfg.HC
	type mtpStep struct {
		tok  int32
		prev []float32
		pos  int32
	}
	var history []mtpStep
	if spec && res.NextN != nil {
		// Prime MTP on the prompt. Position zero uses the expanded embedding.
		if e, eerr := m.W.TokenEmbd.GetRows([]int32{prompt[0]}); eerr == nil {
			prev := make([]float32, n*hc)
			for s := 0; s < hc; s++ {
				copy(prev[s*n:(s+1)*n], e.F32)
			}
			history = append(history, mtpStep{tok: prompt[0], prev: prev, pos: 0})
		}
		for t := 1; t < len(prompt); t++ {
			history = append(history, mtpStep{
				tok:  prompt[t],
				prev: columnNextN(res.NextN, n, hc, t-1),
				pos:  int32(t),
			})
		}
	}
	prevNext := lastNextN(res.NextN, n, hc)
	stMTP := NewState(m.Cfg)
	rebuildMTP := spec
	appendStep := func(t int32) error {
		generated = append(generated, t)
		pos++
		r, ferr := m.Forward([]int32{t}, ForwardOptions{
			State:         st,
			Positions:     []int32{int32(pos - 1)},
			LastTokenOnly: true,
			CaptureHidden: true,
		})
		if ferr != nil {
			return ferr
		}
		res = r
		prevNext = lastNextN(r.NextN, n, hc)
		return nil
	}
	for len(generated) < opts.MaxTokens {
		next := argmaxTensor(res.Logits)
		if isEOS(next) {
			break
		}
		if !spec {
			if err := appendStep(next); err != nil {
				return nil, err
			}
			continue
		}
		if rebuildMTP {
			stMTP = NewState(m.Cfg)
			for _, h := range history {
				if _, err := m.ForwardMTP(h.tok, hiddenHC(h.prev, n, hc), h.pos, stMTP); err != nil {
					return nil, err
				}
			}
			rebuildMTP = false
		}
		drafts := make([]int32, 0, draftMax)
		curTok, curPos := next, pos
		curHidden := hiddenHC(prevNext, n, hc)
		for d := 0; d < draftMax-1; d++ {
			mr, merr := m.ForwardMTP(curTok, curHidden, int32(curPos), stMTP)
			if merr != nil {
				return nil, merr
			}
			cand := argmaxTensor(mr.Logits)
			if isEOS(cand) {
				break
			}
			drafts = append(drafts, cand)
			curTok, curPos, curHidden = cand, curPos+1, mr.NextN
		}
		draftTok, draftPos, draftHidden := curTok, curPos, curHidden
		verify := append([]int32{next}, drafts...)
		verifyPos := make([]int32, len(verify))
		for i := range verifyPos {
			verifyPos[i] = int32(pos + i)
		}
		verifySt := st.Clone()
		verifyRes, verr := m.Forward(verify, ForwardOptions{
			State:         verifySt,
			Positions:     verifyPos,
			CaptureHidden: true,
		})
		if verr != nil {
			return nil, verr
		}
		accepted := 1
		for i, d := range drafts {
			if argmaxColumn(verifyRes.Logits, i, m.Cfg.NVocab) == d {
				accepted++
				continue
			}
			break
		}
		if opts.SpecStats != nil {
			opts.SpecStats.Rounds++
			opts.SpecStats.Drafted += len(drafts)
			opts.SpecStats.Accepted += accepted - 1
		}
		stop := false
		if accepted == len(verify) {
			st = verifySt
			if len(drafts) > 0 {
				if _, merr := m.ForwardMTP(draftTok, draftHidden, int32(draftPos), stMTP); merr != nil {
					return nil, merr
				}
			} else {
				rebuildMTP = true
			}
			for i, t := range verify {
				if len(generated) >= opts.MaxTokens {
					stop = true
					break
				}
				generated = append(generated, t)
				prev := prevNext
				if i > 0 {
					prev = columnNextN(verifyRes.NextN, n, hc, i-1)
				}
				history = append(history, mtpStep{tok: t, prev: append([]float32(nil), prev...), pos: int32(pos + i)})
				if isEOS(t) {
					stop = true
					break
				}
			}
			prevNext = lastNextN(verifyRes.NextN, n, hc)
			res = verifyRes
			res.Logits = lastColumn(verifyRes.Logits, m.Cfg.NVocab, len(verify)-1)
			pos += accepted
		} else {
			rebuildMTP = true
			acceptedTokens := verify[:accepted]
			for i, t := range acceptedTokens {
				if len(generated) >= opts.MaxTokens {
					stop = true
					break
				}
				generated = append(generated, t)
				history = append(history, mtpStep{tok: t, prev: append([]float32(nil), prevNext...), pos: int32(pos + i)})
				r, ferr := m.Forward([]int32{t}, ForwardOptions{
					State:         st,
					Positions:     []int32{int32(pos + i)},
					LastTokenOnly: true,
					CaptureHidden: true,
				})
				if ferr != nil {
					return nil, ferr
				}
				res = r
				prevNext = lastNextN(r.NextN, n, hc)
				if isEOS(t) {
					stop = true
					break
				}
			}
			pos += accepted
		}
		if stop {
			break
		}
	}
	return generated, nil
}

func argmaxTensor(t *compute.Tensor) int32 {
	var best int32
	var bestV float32
	for i, v := range t.F32 {
		if i == 0 || v > bestV {
			best, bestV = int32(i), v
		}
	}
	return best
}

func argmaxColumn(t *compute.Tensor, col, vocab int) int32 {
	row := t.F32[col*vocab : (col+1)*vocab]
	var best int32
	var bestV float32
	for i, v := range row {
		if i == 0 || v > bestV {
			best, bestV = int32(i), v
		}
	}
	return best
}

func lastColumn(t *compute.Tensor, vocab, col int) *compute.Tensor {
	return &compute.Tensor{Dims: []int{vocab, 1}, Type: t.Type, F32: t.F32[col*vocab : (col+1)*vocab]}
}

func lastNextN(t *compute.Tensor, n, hc int) []float32 {
	if t == nil {
		return nil
	}
	T := t.Ne(2)
	out := make([]float32, n*hc)
	copy(out, t.F32[(T-1)*n*hc:T*n*hc])
	return out
}

func hiddenHC(v []float32, n, hc int) *compute.Tensor {
	return &compute.Tensor{Dims: []int{n, hc, 1}, F32: v}
}

func columnNextN(t *compute.Tensor, n, hc, col int) []float32 {
	out := make([]float32, n*hc)
	copy(out, t.F32[col*n*hc:(col+1)*n*hc])
	return out
}
