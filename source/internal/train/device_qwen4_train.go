package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

// DeviceQwen4Trainer drives a DeviceQwen4Model with a device-resident AdamW.
// Routed-expert adapters are sparse (only selected experts produce gradients),
// so accumulation is keyed by adapter pointer rather than by position.
type DeviceQwen4Trainer struct {
	Model *DeviceQwen4Model
	Opt   *DeviceAdamW
	Cfg   DeviceTrainerConfig

	chunkExample int
	chunkOffset  int
}

// ChunkExample returns the example index of the next long-context chunk.
func (t *DeviceQwen4Trainer) ChunkExample() int { return t.chunkExample }

// ChunkOffset returns the token offset of the next long-context chunk.
func (t *DeviceQwen4Trainer) ChunkOffset() int { return t.chunkOffset }

func (t *DeviceQwen4Trainer) addGrad(acc map[*devLin]adapterGrad, order *[]*devLin, g adapterGrad) error {
	if g.lin == nil || g.dA == nil || g.dB == nil {
		return nil
	}
	old, ok := acc[g.lin]
	if !ok {
		acc[g.lin] = g
		*order = append(*order, g.lin)
		return nil
	}
	da, err := t.Model.be.Binary(compute.BinaryAdd, old.dA, g.dA)
	t.Model.be.Free(old.dA)
	t.Model.be.Free(g.dA)
	if err != nil {
		return err
	}
	db, err := t.Model.be.Binary(compute.BinaryAdd, old.dB, g.dB)
	t.Model.be.Free(old.dB)
	t.Model.be.Free(g.dB)
	if err != nil {
		return err
	}
	acc[g.lin] = adapterGrad{lin: g.lin, dA: da, dB: db}
	return nil
}

// Run executes the resident training loop, returning the logged mean losses.
func (t *DeviceQwen4Trainer) Run(data []Example, sched func(step int) float32, onStep func(step int, loss float32)) ([]float32, error) {
	if t.Model == nil || t.Opt == nil {
		return nil, fmt.Errorf("train: Qwen4 device trainer requires model and optimizer")
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("train: empty dataset")
	}
	if t.Cfg.ChunkStream {
		return t.runChunkStream(data, sched, onStep)
	}
	accum := t.Cfg.Accum
	if accum < 1 {
		accum = 1
	}
	// Each microstep stages into its own gradient bank, so accumulation never
	// holds per-example temporaries.
	if err := persistentAllocs(t.Model.be, func() error {
		return t.Model.ensureGradBanks(accum)
	}); err != nil {
		return nil, err
	}
	t.Model.StageGrads = true
	t.Model.AccumulateGrads = t.Model.ChunkSize > 0 && t.Model.Checkpoint
	be := t.Model.be
	var history []float32
	start := t.Cfg.StartStep
	if start < 0 {
		start = 0
	}
	if start >= t.Cfg.Steps {
		return history, nil
	}
	for step := start; step < t.Cfg.Steps; step++ {
		banks := make([]map[*devLin]adapterGrad, accum)
		orders := make([][]*devLin, accum)
		accLoss := float32(0)
		used := 0
		for a := 0; a < accum; a++ {
			ex := data[(step*accum+a)%len(data)]
			tokens, targets := exampleTargets(ex)
			if len(tokens) < 2 {
				continue
			}
			positions := make([]int32, len(tokens))
			for i := range positions {
				positions[i] = int32(i)
			}
			t.Model.StageBank = a
			if t.Model.AccumulateGrads {
				if err := t.Model.ResetGradBank(a); err != nil {
					return history, err
				}
			}
			loss, layerGrads, mtpGrads, err := t.Model.ForwardBackward(tokens, targets, positions)
			if err != nil {
				return history, err
			}
			accLoss += loss
			used++
			bank := map[*devLin]adapterGrad{}
			var order []*devLin
			add := func(gs []adapterGrad) {
				for _, g := range gs {
					if g.lin == nil || g.dA == nil || g.dB == nil {
						continue
					}
					bank[g.lin] = g
					order = append(order, g.lin)
				}
			}
			for i, lg := range layerGrads {
				add(t.Model.layers[i].adapterGrads(lg))
			}
			if t.Model.mtp != nil {
				add(t.Model.mtp.adapterGrads(mtpGrads))
			}
			banks[a], orders[a] = bank, order
		}
		if used == 0 {
			continue
		}
		meanLoss := accLoss / float32(used)
		seen := map[*devLin]bool{}
		var grads []adapterGrad
		for a := 0; a < accum; a++ {
			for _, lin := range orders[a] {
				if seen[lin] {
					continue
				}
				seen[lin] = true
				var sum adapterGrad
				owned := false
				for b := 0; b < accum; b++ {
					g, ok := banks[b][lin]
					if !ok {
						continue
					}
					if sum.lin == nil {
						sum = g
						continue
					}
					dA, err := be.Binary(compute.BinaryAdd, sum.dA, g.dA)
					if err != nil {
						return history, err
					}
					dB, err := be.Binary(compute.BinaryAdd, sum.dB, g.dB)
					if err != nil {
						be.Free(dA)
						return history, err
					}
					if owned {
						be.Free(sum.dA)
						be.Free(sum.dB)
					}
					sum.dA, sum.dB, owned = dA, dB, true
				}
				if sum.lin != nil {
					grads = append(grads, sum)
				}
			}
		}
		if accum > 1 {
			inv := 1 / float32(used)
			var err error
			for i := range grads {
				if grads[i].dA, err = scaleReplace(be, grads[i].dA, inv); err != nil {
					return history, err
				}
				if grads[i].dB, err = scaleReplace(be, grads[i].dB, inv); err != nil {
					return history, err
				}
			}
		}
		if t.Cfg.MaxGradNorm > 0 {
			if _, err := clipGrads(be, grads, t.Cfg.MaxGradNorm); err != nil {
				return history, err
			}
		}
		if err := t.Opt.Step(grads, sched(step)); err != nil {
			return history, err
		}
		for i := range grads {
			be.Free(grads[i].dA)
			be.Free(grads[i].dB)
		}
		history = append(history, meanLoss)
		if onStep != nil {
			onStep(step, meanLoss)
		}
	}
	return history, nil
}

// runChunkStream trains long examples one graph-sized chunk at a time. The
// chunk state is the only recurrent carry; every optimizer step consumes Accum
// chunks and can be checkpointed at its boundary.
func (t *DeviceQwen4Trainer) runChunkStream(data []Example, sched func(step int) float32, onStep func(step int, loss float32)) ([]float32, error) {
	m := t.Model
	if m == nil || t.Opt == nil {
		return nil, fmt.Errorf("train: Qwen4 chunk stream requires model and optimizer")
	}
	if m.ChunkSize <= 0 {
		return nil, fmt.Errorf("train: chunk stream requires chunked training")
	}
	accum := t.Cfg.Accum
	if accum < 1 {
		accum = 1
	}
	examples := len(data)
	exampleIdx := t.Cfg.ResumeExample
	if exampleIdx < 0 || exampleIdx >= examples {
		exampleIdx = t.Cfg.StartStep % examples
	}
	off := t.Cfg.ResumeOffset
	if off < 0 {
		off = 0
	}
	if off > 0 && off%m.ChunkSize != 0 {
		return nil, fmt.Errorf("train: resume offset %d is not a chunk boundary", off)
	}
	start := t.Cfg.StartStep
	if start < 0 {
		start = 0
	}
	prevStage, prevAcc := m.StageGrads, m.AccumulateGrads
	bankMode := m.Checkpoint
	if bankMode {
		if err := persistentAllocs(m.be, func() error { return m.ensureGradBanks(1) }); err != nil {
			return nil, err
		}
		m.StageGrads = true
		m.AccumulateGrads = true
		m.StageBank = 0
	} else {
		m.StageGrads = false
		m.AccumulateGrads = false
	}
	defer func() {
		m.StageGrads, m.AccumulateGrads = prevStage, prevAcc
	}()
	var history []float32
	for step := start; step < t.Cfg.Steps; step++ {
		acc := make([]*qwen4LayerGrads, len(m.layers))
		var accMTP *qwen4MTPGrads
		var stepLoss float32
		used := 0
		if bankMode {
			if err := m.ResetGradBank(0); err != nil {
				return history, err
			}
		}
		for a := 0; a < accum; a++ {
			if exampleIdx < 0 || exampleIdx >= examples {
				exampleIdx = 0
			}
			tokens, targets := exampleTargets(data[exampleIdx])
			T := len(tokens)
			if T < 2 {
				exampleIdx = (exampleIdx + 1) % examples
				off = 0
				continue
			}
			if off >= T {
				exampleIdx = (exampleIdx + 1) % examples
				off = 0
				continue
			}
			positions := make([]int32, T)
			for i := range positions {
				positions[i] = int32(i)
			}
			end := off + m.ChunkSize
			if end > T {
				end = T
			}
			m.be.BeginScope()
			loss, lg, mg, err := m.ForwardBackwardChunkStep(tokens, targets, positions, off, end)
			if err != nil {
				return history, err
			}
			stepLoss += loss
			used++
			if !bankMode {
				if err := persistentAllocs(m.be, func() error {
					for i := range lg {
						if err := addLayerGrads(m.be, &acc[i], lg[i]); err != nil {
							return err
						}
						if m.layers[i].moe != nil {
							m.layers[i].moe.FreeGroupedGrads()
						}
					}
					if err := addMTPGrads(m.be, &accMTP, mg); err != nil {
						return err
					}
					if m.mtp != nil && m.mtp.moe != nil {
						m.mtp.moe.FreeGroupedGrads()
					}
					return nil
				}); err != nil {
					return history, err
				}
			}
			keep := m.keepChunkGrads(acc, accMTP)
			keep = m.appendChunkStateBuffers(keep)
			m.be.EndScope(keep...)
			if err := m.be.Sync(); err != nil {
				return history, err
			}
			resetScratch(m.be)
			off = end
			if off >= T {
				exampleIdx = (exampleIdx + 1) % examples
				off = 0
			}
		}
		if used == 0 {
			continue
		}
		var grads []adapterGrad
		if bankMode {
			usedSet := m.GradUsed(0)
			for _, lin := range m.AdapterLins() {
				if !usedSet[lin] {
					continue
				}
				v := m.gradViews[0][lin]
				if v[0] == nil || v[1] == nil {
					continue
				}
				grads = append(grads, adapterGrad{lin: lin, dA: v[0], dB: v[1]})
			}
		} else {
			for i, g := range acc {
				if g == nil {
					continue
				}
				for _, ag := range m.layers[i].adapterGrads(g) {
					if ag.dA != nil && ag.dB != nil {
						grads = append(grads, ag)
					}
				}
			}
			if m.mtp != nil && accMTP != nil {
				for _, ag := range m.mtp.adapterGrads(accMTP) {
					if ag.dA != nil && ag.dB != nil {
						grads = append(grads, ag)
					}
				}
			}
		}
		if len(grads) == 0 {
			continue
		}
		if used > 1 {
			inv := 1 / float32(used)
			var err error
			for i := range grads {
				if grads[i].dA, err = scaleReplace(m.be, grads[i].dA, inv); err != nil {
					return history, err
				}
				if grads[i].dB, err = scaleReplace(m.be, grads[i].dB, inv); err != nil {
					return history, err
				}
			}
		}
		if t.Cfg.MaxGradNorm > 0 {
			if _, err := clipGrads(m.be, grads, t.Cfg.MaxGradNorm); err != nil {
				return history, err
			}
		}
		if err := t.Opt.Step(grads, sched(step)); err != nil {
			return history, err
		}
		for i := range grads {
			m.be.Free(grads[i].dA)
			m.be.Free(grads[i].dB)
		}
		meanLoss := stepLoss / float32(used)
		history = append(history, meanLoss)
		t.chunkExample = exampleIdx
		t.chunkOffset = off
		if onStep != nil {
			onStep(step, meanLoss)
		}
	}
	return history, nil
}
