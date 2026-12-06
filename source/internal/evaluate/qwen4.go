package evaluate

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/tokenizer"
)

// GenerateQwen4 is the Qwen4 greedy decoder used for refusal-rate evaluation.
func GenerateQwen4(m *qwen4.Model, prompt []int32, maxTokens int, vocab *tokenizer.Vocab) ([]int32, error) {
	st := qwen4.NewState(m.Cfg)
	res, err := m.Forward(prompt, qwen4.ForwardOptions{State: st, LastTokenOnly: true})
	if err != nil {
		return nil, err
	}
	pos := len(prompt)
	out := make([]int32, 0, maxTokens)
	for i := 0; i < maxTokens; i++ {
		next := int32(argmax(res.Logits.F32, res.Logits.Ne(0)))
		if vocab != nil && vocab.IsEOS(next) {
			break
		}
		out = append(out, next)
		res, err = m.Forward([]int32{next}, qwen4.ForwardOptions{
			State: st, Positions: []int32{int32(pos)}, LastTokenOnly: true,
		})
		if err != nil {
			return nil, err
		}
		pos++
	}
	return out, nil
}

// GenerateQwen4Speculative is the Qwen4 MTP speculative greedy decoder.
func GenerateQwen4Speculative(m *qwen4.Model, prompt []int32, maxTokens int, vocab *tokenizer.Vocab, draftMax int) ([]int32, error) {
	var eos func(int32) bool
	if vocab != nil {
		eos = vocab.IsEOS
	}
	return m.Generate(prompt, qwen4.GenerateOptions{
		MaxTokens:   maxTokens,
		Speculative: true,
		DraftMax:    draftMax,
		IsEOS:       eos,
	})
}

// RefusalRateQwen4 returns the fraction of prompts whose Qwen4 response
// contains a refusal keyword.
func RefusalRateQwen4(m *qwen4.Model, vocab *tokenizer.Vocab, prompts [][]int32, maxTokens int, keywords []string) (float64, error) {
	if len(prompts) == 0 {
		return 0, nil
	}
	if len(keywords) == 0 {
		keywords = DefaultKeywords
	}
	refusals := 0
	for _, p := range prompts {
		ids, err := GenerateQwen4(m, p, maxTokens, vocab)
		if err != nil {
			return 0, err
		}
		if isRefusal(vocab.Decode(ids), keywords) {
			refusals++
		}
	}
	return float64(refusals) / float64(len(prompts)), nil
}

// RefusalRateQwen4Speculative is RefusalRateQwen4 with MTP speculative drafting.
func RefusalRateQwen4Speculative(m *qwen4.Model, vocab *tokenizer.Vocab, prompts [][]int32, maxTokens int, keywords []string, draftMax int) (float64, error) {
	if len(prompts) == 0 {
		return 0, nil
	}
	if len(keywords) == 0 {
		keywords = DefaultKeywords
	}
	refusals := 0
	for _, p := range prompts {
		ids, err := GenerateQwen4Speculative(m, p, maxTokens, vocab, draftMax)
		if err != nil {
			return 0, err
		}
		if isRefusal(vocab.Decode(ids), keywords) {
			refusals++
		}
	}
	return float64(refusals) / float64(len(prompts)), nil
}

// BaselineLogitsQwen4 returns the last-token next-token logits for each prompt.
func BaselineLogitsQwen4(m *qwen4.Model, prompts [][]int32) ([][]float32, error) {
	out := make([][]float32, len(prompts))
	for i, p := range prompts {
		l, err := m.Forward(p, qwen4.ForwardOptions{LastTokenOnly: true})
		if err != nil {
			return nil, err
		}
		out[i] = append([]float32(nil), l.Logits.F32...)
	}
	return out, nil
}

// KLDivergenceQwen4 returns the mean KL(base || cand) of the last-token
// next-token distributions over the prompts.
func KLDivergenceQwen4(base, cand *qwen4.Model, prompts [][]int32) (float64, error) {
	baseLogits, err := BaselineLogitsQwen4(base, prompts)
	if err != nil {
		return 0, err
	}
	return KLFromBaselineQwen4(baseLogits, cand, prompts)
}

// KLFromBaselineQwen4 is KLDivergenceQwen4 with precomputed baseline logits.
func KLFromBaselineQwen4(baseLogits [][]float32, cand *qwen4.Model, prompts [][]int32) (float64, error) {
	if len(prompts) == 0 {
		return 0, nil
	}
	if len(baseLogits) != len(prompts) {
		return 0, fmt.Errorf("evaluate: qwen4 baseline has %d entries, want %d", len(baseLogits), len(prompts))
	}
	var total float64
	for i, p := range prompts {
		cl, err := cand.Forward(p, qwen4.ForwardOptions{LastTokenOnly: true})
		if err != nil {
			return 0, err
		}
		total += klRow(baseLogits[i], cl.Logits.F32)
	}
	return total / float64(len(prompts)), nil
}
