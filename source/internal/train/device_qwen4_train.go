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
}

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
	accum := t.Cfg.Accum
	if accum < 1 {
		accum = 1
	}
	// Staged gradients share a persistent arena and are only safe when one
	// example produces the step's gradients. Multi-example accumulation keeps
	// the per-example temporaries instead.
	t.Model.StageGrads = accum == 1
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
		acc := map[*devLin]adapterGrad{}
		var order []*devLin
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
			loss, layerGrads, err := t.Model.ForwardBackward(tokens, targets, positions)
			if err != nil {
				return history, err
			}
			accLoss += loss
			used++
			for i, lg := range layerGrads {
				for _, g := range t.Model.layers[i].adapterGrads(lg) {
					if err := t.addGrad(acc, &order, g); err != nil {
						return history, err
					}
				}
			}
		}
		if used == 0 {
			continue
		}
		meanLoss := accLoss / float32(used)
		grads := make([]adapterGrad, 0, len(order))
		for _, lin := range order {
			grads = append(grads, acc[lin])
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
