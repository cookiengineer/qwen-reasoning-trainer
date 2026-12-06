package qwen4

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// GenerateOptions controls greedy generation. DraftMax is only used when
// Speculative is true and the model has an MTP block.
type GenerateOptions struct {
	MaxTokens   int
	Speculative bool
	DraftMax    int
	IsEOS       func(int32) bool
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
		stMTP := NewState(m.Cfg)
		for _, h := range history {
			if _, err := m.ForwardMTP(h.tok, hiddenHC(h.prev, n, hc), h.pos, stMTP); err != nil {
				return nil, err
			}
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
		// First provisional token.
		history = append(history, mtpStep{tok: next, prev: append([]float32(nil), prevNext...), pos: int32(pos)})
		if err := appendStep(next); err != nil {
			return nil, err
		}
		if isEOS(next) || len(generated) >= opts.MaxTokens {
			break
		}
		for _, d := range drafts {
			if argmaxTensor(res.Logits) != d {
				break
			}
			history = append(history, mtpStep{tok: d, prev: append([]float32(nil), prevNext...), pos: int32(pos)})
			if err := appendStep(d); err != nil {
				return nil, err
			}
			if isEOS(d) || len(generated) >= opts.MaxTokens {
				break
			}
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
