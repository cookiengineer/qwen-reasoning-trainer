package abliterate

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// CollectResidualsQwen4 captures the mean of the four hyper-connection streams
// at the last token of each prompt. It is the Qwen4 analogue of the single
// residual stream used by the Qwen3.8 abliteration path.
func CollectResidualsQwen4(m *qwen4.Model, prompts [][]int32, winsorize float64) ([][]float64, error) {
	nHidden := m.Cfg.NLayer + 1
	hidden := m.Cfg.NEmbd
	sums := make([][]float64, nHidden)
	for i := range sums {
		sums[i] = make([]float64, hidden)
	}
	if len(prompts) == 0 {
		return sums, nil
	}
	used := 0
	for _, toks := range prompts {
		if len(toks) == 0 {
			continue
		}
		res, err := m.Forward(toks, qwen4.ForwardOptions{RecordLastHidden: true, LastTokenOnly: true})
		if err != nil {
			return nil, err
		}
		if len(res.LastHidden) != nHidden {
			return nil, fmt.Errorf("abliterate: qwen4: %d hidden states, want %d", len(res.LastHidden), nHidden)
		}
		for k := 0; k < nHidden; k++ {
			h := res.LastHidden[k]
			row := make([]float64, hidden)
			for j := 0; j < hidden; j++ {
				row[j] = float64(h.F32[j])
			}
			if winsorize > 0 && winsorize < 1 {
				winsorizeRow(row, winsorize)
			}
			for j := 0; j < hidden; j++ {
				sums[k][j] += row[j]
			}
		}
		used++
	}
	if used == 0 {
		return sums, nil
	}
	for i := range sums {
		for j := range sums[i] {
			sums[i][j] /= float64(used)
		}
	}
	return sums, nil
}

// AblateQwen4 applies the directional ablation to the Qwen4 attention/SSM
// output projections, the shared expert down projection, and optionally every
// routed expert down projection.
func AblateQwen4(w *qwen4.Weights, dirs [][]float64, p Params) (int, error) {
	if p.RowNormalization == "" {
		p.RowNormalization = "full"
	}
	changed := 0
	for il := 0; il < w.Cfg.TotalLayers(); il++ {
		var lw *qwen4.LayerWeights
		if il < w.Cfg.NLayer {
			lw = &w.Layers[il]
		} else {
			lw = w.MTP
			if lw == nil {
				continue
			}
		}
		v := pickDirection(dirs, il, p)
		if w.Cfg.IsRecurrent(il) {
			if lw.SSMOut != nil {
				weight := p.Attn.weightAt(il)
				if weight != 0 {
					if err := ablateWeight(lw.SSMOut, v, weight, p.RowNormalization); err != nil {
						return changed, fmt.Errorf("layer %d ssm_out: %w", il, err)
					}
					changed++
				}
			}
		} else if lw.AttnOutput != nil {
			weight := p.Attn.weightAt(il)
			if weight != 0 {
				if err := ablateWeight(lw.AttnOutput, v, weight, p.RowNormalization); err != nil {
					return changed, fmt.Errorf("layer %d attn_output: %w", il, err)
				}
				changed++
			}
		}
		if lw.FfnDownShexp != nil {
			weight := p.MLP.weightAt(il)
			if weight != 0 {
				if err := ablateWeight(lw.FfnDownShexp, v, weight, p.RowNormalization); err != nil {
					return changed, fmt.Errorf("layer %d ffn_down_shexp: %w", il, err)
				}
				changed++
			}
		}
		if p.MoEExperts && lw.FfnDownExps != nil {
			weight := p.MLP.weightAt(il)
			if weight != 0 {
				n := lw.FfnDownExps.ExpertCount()
				workers := runtime.GOMAXPROCS(0)
				if workers > n {
					workers = n
				}
				jobs := make(chan int)
				var wg sync.WaitGroup
				var once sync.Once
				var firstErr error
				var done int64
				for w := 0; w < workers; w++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						for e := range jobs {
							view, err := lw.FfnDownExps.Expert(e)
							if err == nil {
								err = ablateWeightInPlace(view, v, weight, p.RowNormalization)
							}
							if err != nil {
								once.Do(func() { firstErr = fmt.Errorf("layer %d expert %d: %w", il, e, err) })
								continue
							}
							atomic.AddInt64(&done, 1)
						}
					}()
				}
				for e := 0; e < n; e++ {
					jobs <- e
				}
				close(jobs)
				wg.Wait()
				if firstErr != nil {
					return changed, firstErr
				}
				changed += int(done)
			}
		}
	}
	return changed, nil
}

// ablateWeightInPlace is ablateWeight for a view that shares Raw with a parent
// 3D tensor. The requantized bytes are copied back into the view instead of
// replacing the slice.
func ablateWeightInPlace(w *qwen38.Weight, v []float64, weight float64, mode string) error {
	if !quant.CanQuantize(w.Typ) {
		return fmt.Errorf("abliterate: type %s has no encoder for in-place expert ablation", w.Typ)
	}
	t, err := w.Dequant()
	if err != nil {
		return err
	}
	if err := transformMatrix(t, v, weight, mode); err != nil {
		return err
	}
	raw, err := quant.Quantize(w.Typ, t.F32)
	if err != nil {
		return err
	}
	if len(raw) != len(w.Raw) {
		return fmt.Errorf("abliterate: requantized expert size %d != %d", len(raw), len(w.Raw))
	}
	copy(w.Raw, raw)
	return nil
}
