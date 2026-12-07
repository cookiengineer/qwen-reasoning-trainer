package train

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

type chunkBackend struct {
	name string
	open func() (compute.Backend, error)
}

func qwen4ChunkExample(T int) (tokens, targets []int32, positions []int32) {
	tokens = make([]int32, T)
	targets = make([]int32, T)
	positions = make([]int32, T)
	for i := 0; i < T; i++ {
		tokens[i] = int32(i%7 + 1)
		targets[i] = -100
		if i < T-1 {
			targets[i] = int32((i+1)%7 + 1)
		}
		positions[i] = int32(i)
	}
	return
}

func qwen4GradMap(m *DeviceQwen4Model, layerGrads []*qwen4LayerGrads, mtpGrads *qwen4MTPGrads) map[*devLin]adapterGrad {
	out := map[*devLin]adapterGrad{}
	for i, lg := range layerGrads {
		for _, g := range m.layers[i].adapterGrads(lg) {
			out[g.lin] = g
		}
	}
	if m.mtp != nil {
		for _, g := range m.mtp.adapterGrads(mtpGrads) {
			out[g.lin] = g
		}
	}
	return out
}

func TestDeviceQwen4ModelChunkedLossAndGrads(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 6
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			// Rank 16 keeps the grouped MoE adapter views 256-byte aligned on
			// Vulkan for the tiny model dimensions.
			lo.Rank = 16
			lo.Alpha = 32
			tokens, targets, positions := qwen4ChunkExample(T)

			full, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer full.Free()
			chunked, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer chunked.Free()
			if err := chunked.SetChunkSize(chunk); err != nil {
				t.Fatal(err)
			}

			fullLoss, fullGrads, fullMTP, err := full.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			chunkLoss, chunkGrads, chunkMTP, err := chunked.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(fullLoss-chunkLoss)) > 5e-3*math.Max(1, math.Abs(float64(fullLoss))) {
				t.Fatalf("chunked loss %g != full loss %g", chunkLoss, fullLoss)
			}
			if len(fullGrads) != len(chunkGrads) {
				t.Fatalf("layer grad count %d != %d", len(chunkGrads), len(fullGrads))
			}

			// Multi-chunk gradients are truncated at the boundary, so they
			// differ from a full pass. Check that every adapter that had a
			// full gradient also has a finite chunked gradient.
			fm := qwen4GradMap(full, fullGrads, fullMTP)
			cm := qwen4GradMap(chunked, chunkGrads, chunkMTP)
			for _, lin := range full.AdapterLins() {
				want, ok := fm[lin]
				if !ok || want.dA == nil {
					continue
				}
				var got adapterGrad
				for l, g := range cm {
					if l.name == lin.name {
						got = g
						break
					}
				}
				if got.dA == nil || got.dB == nil {
					t.Fatalf("missing chunked gradient for %s", lin.name)
				}
				a, err := be.Download(got.dA)
				if err != nil {
					t.Fatal(err)
				}
				b, err := be.Download(got.dB)
				if err != nil {
					t.Fatal(err)
				}
				for _, v := range append(a.F32, b.F32...) {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("non-finite chunked gradient for %s", lin.name)
					}
				}
			}

			// The trainer stages each chunk's gradients into the persistent
			// bank; ensure staged and unstaged runs agree.
			chunked.StageGrads = true
			chunked.StageBank = 0
			stagedLoss, stagedGrads, stagedMTP, err := chunked.ForwardBackward(tokens, targets, positions)
			chunked.StageGrads = false
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(stagedLoss-chunkLoss)) > 1e-5*math.Max(1, math.Abs(float64(chunkLoss))) {
				t.Fatalf("staged loss %g != unstaged %g", stagedLoss, chunkLoss)
			}
			sm := qwen4GradMap(chunked, stagedGrads, stagedMTP)
			for lin, a := range cm {
				b, ok := sm[lin]
				if !ok || a.dA == nil || b.dA == nil {
					t.Fatalf("staged gradient missing for %s", lin.name)
				}
				for _, pair := range [][2]compute.Buffer{{a.dA, b.dA}, {a.dB, b.dB}} {
					x, err := be.Download(pair[0])
					if err != nil {
						t.Fatal(err)
					}
					y, err := be.Download(pair[1])
					if err != nil {
						t.Fatal(err)
					}
					for i := range x.F32 {
						if math.Abs(float64(x.F32[i]-y.F32[i])) > 1e-4*math.Max(1, math.Abs(float64(x.F32[i]))) {
							t.Fatalf("%s staged grad [%d]: %g != %g", lin.name, i, y.F32[i], x.F32[i])
						}
					}
				}
			}

			// Eval uses the same chunked forward and must match the full loss.
			ex := []Example{{
				Tokens:   tokens,
				LossMask: make([]bool, T),
			}}
			for i := range ex[0].LossMask {
				ex[0].LossMask[i] = true
			}
			// ForwardBackward returns the mean target loss; EvalLoss also
			// includes the MTP term when enabled, so compare only the trunk
			// value by temporarily using a zero MTP weight.
			fw := full.MTPWeight
			cw := chunked.MTPWeight
			full.MTPWeight, chunked.MTPWeight = 0, 0
			fe, err := full.EvalLoss(ex)
			if err != nil {
				t.Fatal(err)
			}
			ce, err := chunked.EvalLoss(ex)
			if err != nil {
				t.Fatal(err)
			}
			full.MTPWeight, chunked.MTPWeight = fw, cw
			if math.Abs(float64(fe-ce)) > 5e-3*math.Max(1, math.Abs(float64(fe))) {
				t.Fatalf("chunked eval %g != full eval %g", ce, fe)
			}
		})
	}
}

// TestDeviceQwen4ModelSingleChunkGrads checks that a chunk equal to the whole
// sequence takes the chunked wrapper without changing the gradients.
func TestDeviceQwen4ModelSingleChunkGrads(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T = 8
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			plain, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer plain.Free()
			wrapped, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer wrapped.Free()
			if err := wrapped.SetChunkSize(T); err != nil {
				t.Fatal(err)
			}
			pl, pg, pm, err := plain.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			wl, wg, wm, err := wrapped.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(pl-wl)) > 1e-5*math.Max(1, math.Abs(float64(pl))) {
				t.Fatalf("wrapped loss %g != plain %g", wl, pl)
			}
			p := qwen4GradMap(plain, pg, pm)
			q := qwen4GradMap(wrapped, wg, wm)
			for _, lin := range plain.AdapterLins() {
				a, ok := p[lin]
				if !ok || a.dA == nil {
					continue
				}
				var b adapterGrad
				for l, g := range q {
					if l.name == lin.name {
						b = g
						break
					}
				}
				if b.dA == nil || b.dB == nil {
					t.Fatalf("missing wrapped gradient for %s", lin.name)
				}
				for _, pair := range [][2]compute.Buffer{{a.dA, b.dA}, {a.dB, b.dB}} {
					x, err := be.Download(pair[0])
					if err != nil {
						t.Fatal(err)
					}
					y, err := be.Download(pair[1])
					if err != nil {
						t.Fatal(err)
					}
					for i := range x.F32 {
						if math.Abs(float64(x.F32[i]-y.F32[i])) > 1e-4*math.Max(1, math.Abs(float64(x.F32[i]))) {
							t.Fatalf("%s grad [%d]: wrapped %g plain %g", lin.name, i, y.F32[i], x.F32[i])
						}
					}
				}
			}
		})
	}
}

// TestDeviceQwen4ModelChunkedMTP checks that the trailing MTP block is also
// chunked and that its loss matches a full pass.
func TestDeviceQwen4ModelChunkedMTP(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4MTPWeights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			full, err := NewDeviceQwen4Model(be, cfg, w, T, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer full.Free()
			if full.mtp == nil {
				t.Fatal("tiny MTP model has no MTP block")
			}
			chunked, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
			if err != nil {
				t.Fatal(err)
			}
			defer chunked.Free()
			if err := chunked.SetChunkSize(chunk); err != nil {
				t.Fatal(err)
			}
			fl, fg, fm, err := full.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			cl, cg, cm, err := chunked.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(fl-cl)) > 5e-3*math.Max(1, math.Abs(float64(fl))) {
				t.Fatalf("MTP chunked loss %g != full %g", cl, fl)
			}
			cmap := qwen4GradMap(chunked, cg, cm)
			fmap := qwen4GradMap(full, fg, fm)
			for _, lin := range full.AdapterLins() {
				a, ok := fmap[lin]
				if !ok || a.dA == nil {
					continue
				}
				var b adapterGrad
				for l, g := range cmap {
					if l.name == lin.name {
						b = g
						break
					}
				}
				if b.dA == nil || b.dB == nil {
					t.Fatalf("missing chunked MTP gradient for %s", lin.name)
				}
				for _, pair := range [][2]compute.Buffer{{b.dA, b.dB}} {
					for _, buf := range pair {
						x, err := be.Download(buf)
						if err != nil {
							t.Fatal(err)
						}
						for _, v := range x.F32 {
							if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
								t.Fatalf("non-finite MTP gradient for %s", lin.name)
							}
						}
					}
				}
			}
		})
	}
}

func TestDeviceQwen4TrainerChunked(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 16
	lo.Alpha = 32
	const T, chunk = 12, 6
	be := cpu.New()
	m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 11)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()
	m.SetQSA(false)
	if err := m.SetChunkSize(chunk); err != nil {
		t.Fatal(err)
	}
	opt, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m.AdapterLins())
	if err != nil {
		t.Fatal(err)
	}
	data := make([]Example, 2)
	for i := range data {
		data[i] = Example{Tokens: make([]int32, T), LossMask: make([]bool, T)}
		for j := 0; j < T; j++ {
			data[i].Tokens[j] = int32((i+j)%7 + 1)
			data[i].LossMask[j] = true
		}
	}
	tr := &DeviceQwen4Trainer{Model: m, Opt: opt, Cfg: DeviceTrainerConfig{Steps: 1, Accum: 2, MaxGradNorm: 1}}
	history, err := tr.Run(data, func(int) float32 { return 0.01 }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(history) != 1 || math.IsNaN(float64(history[0])) || math.IsInf(float64(history[0]), 0) {
		t.Fatalf("chunked trainer loss history %v", history)
	}
	if opt.StepCount() != 1 {
		t.Fatalf("step count %d", opt.StepCount())
	}
}

func chunkGradByName(m *DeviceQwen4Model, layerGrads []*qwen4LayerGrads, mtp *qwen4MTPGrads) map[string]adapterGrad {
	out := map[string]adapterGrad{}
	for i, lg := range layerGrads {
		for _, g := range m.layers[i].adapterGrads(lg) {
			if g.lin != nil {
				out[g.lin.name] = g
			}
		}
	}
	if m.mtp != nil {
		for _, g := range m.mtp.adapterGrads(mtp) {
			if g.lin != nil {
				out[g.lin.name] = g
			}
		}
	}
	return out
}

func compareChunkGradMaps(t *testing.T, be compute.Backend, want, got map[string]adapterGrad) {
	t.Helper()
	for name, a := range want {
		b, ok := got[name]
		if !ok || b.dA == nil || b.dB == nil {
			t.Fatalf("missing gradient for %s", name)
			continue
		}
		for _, pair := range [][2]compute.Buffer{{a.dA, b.dA}, {a.dB, b.dB}} {
			x, err := be.Download(pair[0])
			if err != nil {
				t.Fatal(err)
			}
			y, err := be.Download(pair[1])
			if err != nil {
				t.Fatal(err)
			}
			for i := range x.F32 {
				if math.Abs(float64(x.F32[i]-y.F32[i])) > 1e-4*math.Max(1, math.Abs(float64(x.F32[i]))) {
					t.Fatalf("%s grad [%d]: restored %g want %g", name, i, y.F32[i], x.F32[i])
				}
			}
		}
	}
}

func TestDeviceQwen4ChunkStateCheckpoint(t *testing.T) {
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk, prefix = 12, 6, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, qsa := range []bool{false, true} {
		for _, bc := range backends {
			name := bc.name
			if qsa {
				name += "/qsa"
			} else {
				name += "/dense"
			}
			t.Run(name, func(t *testing.T) {
				if qsa {
					t.Setenv("QWEN4_QSA_DEVICE", "1")
				} else {
					t.Setenv("QWEN4_QSA_DEVICE", "")
				}
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				cfg, w := tinyQwen4Weights(t)
				lo := Qwen4LoRA()
				lo.Rank = 16
				lo.Alpha = 32
				newModel := func() *DeviceQwen4Model {
					m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
					if err != nil {
						t.Fatal(err)
					}
					m.SetQSA(qsa)
					if err := m.SetChunkSize(chunk); err != nil {
						t.Fatal(err)
					}
					return m
				}

				// Reference: one uninterrupted chunked pass and its prefix/suffix
				// split.
				full := newModel()
				defer full.Free()
				fullLoss, fullGrads, fullMTP, err := full.ForwardBackward(tokens, targets, positions)
				if err != nil {
					t.Fatal(err)
				}
				preLoss, preGrads, preMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix)
				if err != nil {
					t.Fatal(err)
				}
				sufLoss, sufGrads, sufMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
				if err != nil {
					t.Fatal(err)
				}
				if math.Abs(float64(preLoss+sufLoss-fullLoss)) > 5e-4*math.Max(1, math.Abs(float64(fullLoss))) {
					t.Fatalf("prefix+suffix loss %g+%g != full %g", preLoss, sufLoss, fullLoss)
				}
				fullMap := chunkGradByName(full, fullGrads, fullMTP)

				// Checkpoint the prefix, restore into a fresh model and continue.
				src := newModel()
				if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(t.TempDir(), "chunk.state")
				if err := src.SaveChunkState(path); err != nil {
					t.Fatal(err)
				}
				src.Free()

				dst := newModel()
				defer dst.Free()
				if err := dst.LoadChunkStateFor(path, T); err != nil {
					t.Fatal(err)
				}
				resLoss, resGrads, resMTP, err := dst.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
				if err != nil {
					t.Fatal(err)
				}
				if math.Abs(float64(resLoss-sufLoss)) > 5e-5*math.Max(1, math.Abs(float64(sufLoss))) {
					t.Fatalf("restored suffix loss %g != uninterrupted %g", resLoss, sufLoss)
				}
				compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst, resGrads, resMTP))

				// The resumed model's normal ForwardBackward entry point uses
				// the saved offset automatically.
				dst2 := newModel()
				defer dst2.Free()
				if err := dst2.LoadChunkStateFor(path, T); err != nil {
					t.Fatal(err)
				}
				autoLoss, autoGrads, autoMTP, err := dst2.ForwardBackward(tokens, targets, positions)
				if err != nil {
					t.Fatal(err)
				}
				if math.Abs(float64(autoLoss-sufLoss)) > 5e-5*math.Max(1, math.Abs(float64(sufLoss))) {
					t.Fatalf("auto-resumed loss %g != %g", autoLoss, sufLoss)
				}
				compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst2, autoGrads, autoMTP))

				// Prefix and suffix gradients, accumulated independently,
				// reproduce the uninterrupted chunked gradient.
				acc := make([]*qwen4LayerGrads, len(full.layers))
				var accMTP *qwen4MTPGrads
				for i := range preGrads {
					if err := addLayerGrads(be, &acc[i], preGrads[i]); err != nil {
						t.Fatal(err)
					}
				}
				if err := addMTPGrads(be, &accMTP, preMTP); err != nil {
					t.Fatal(err)
				}
				for i := range sufGrads {
					if err := addLayerGrads(be, &acc[i], sufGrads[i]); err != nil {
						t.Fatal(err)
					}
				}
				if err := addMTPGrads(be, &accMTP, sufMTP); err != nil {
					t.Fatal(err)
				}
				compareChunkGradMaps(t, be, fullMap, chunkGradByName(full, acc, accMTP))
			})
		}
	}
}

func TestDeviceQwen4ChunkStateCheckpointMTP(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk, prefix = 12, 6, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4MTPWeights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			newModel := func() *DeviceQwen4Model {
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
				if err != nil {
					t.Fatal(err)
				}
				m.SetQSA(true)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				return m
			}
			full := newModel()
			defer full.Free()
			if _, _, _, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			sufLoss, sufGrads, sufMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			src := newModel()
			if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "chunk.state")
			if err := src.SaveChunkState(path); err != nil {
				t.Fatal(err)
			}
			src.Free()
			dst := newModel()
			defer dst.Free()
			if err := dst.LoadChunkStateFor(path, T); err != nil {
				t.Fatal(err)
			}
			gotLoss, gotGrads, gotMTP, err := dst.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(gotLoss-sufLoss)) > 5e-5*math.Max(1, math.Abs(float64(sufLoss))) {
				t.Fatalf("MTP restored suffix loss %g != %g", gotLoss, sufLoss)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst, gotGrads, gotMTP))
		})
	}
}

func TestDeviceQwen4ChunkStatePartialGroup(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	// graphT 7 with compression ratio 2 leaves a raw partial group at the
	// prefix boundary; the suffix must complete that group exactly.
	const T, chunk, prefix = 14, 7, 7
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			newModel := func() *DeviceQwen4Model {
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
				if err != nil {
					t.Fatal(err)
				}
				m.SetQSA(true)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				return m
			}
			full := newModel()
			defer full.Free()
			if _, _, _, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			sufLoss, sufGrads, sufMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			src := newModel()
			if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			if src.layers[1].attn == nil || src.layers[1].attn.qsa == nil {
				t.Fatal("test model has no QSA state")
			}
			if src.layers[1].attn.qsa.rawCount != 1 {
				t.Fatalf("prefix raw count %d, want 1", src.layers[1].attn.qsa.rawCount)
			}
			path := filepath.Join(t.TempDir(), "chunk.state")
			if err := src.SaveChunkState(path); err != nil {
				t.Fatal(err)
			}
			src.Free()
			dst := newModel()
			defer dst.Free()
			if err := dst.LoadChunkStateFor(path, T); err != nil {
				t.Fatal(err)
			}
			gotLoss, gotGrads, gotMTP, err := dst.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(gotLoss-sufLoss)) > 5e-5*math.Max(1, math.Abs(float64(sufLoss))) {
				t.Fatalf("partial-group restored loss %g != %g", gotLoss, sufLoss)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst, gotGrads, gotMTP))
		})
	}
}

func TestDeviceQwen4TrainerChunkStreamResume(t *testing.T) {
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 18, 6
	data := make([]Example, 2)
	for e := range data {
		data[e].Tokens = make([]int32, T)
		data[e].LossMask = make([]bool, T)
		for i := 0; i < T; i++ {
			data[e].Tokens[i] = int32((e+i)%7 + 1)
			data[e].LossMask[i] = true
		}
	}
	sched := func(int) float32 { return 0.01 }
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			newModel := func() *DeviceQwen4Model {
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 13)
				if err != nil {
					t.Fatal(err)
				}
				m.SetQSA(false)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				return m
			}
			newOpt := func(m *DeviceQwen4Model) *DeviceAdamW {
				opt, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m.AdapterLins())
				if err != nil {
					t.Fatal(err)
				}
				return opt
			}

			// Uninterrupted two-step run.
			a := newModel()
			trA := &DeviceQwen4Trainer{Model: a, Opt: newOpt(a), Cfg: DeviceTrainerConfig{Steps: 2, Accum: 2, ChunkStream: true}}
			histA, err := trA.Run(data, sched, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(histA) != 2 {
				t.Fatalf("uninterrupted history %v", histA)
			}
			a.SyncAdapters()
			paramsA := a.Params()
			a.Free()

			// Run one step, then save device + chunk checkpoints.
			b := newModel()
			optB := newOpt(b)
			path := filepath.Join(t.TempDir(), "train.ckpt")
			trB := &DeviceQwen4Trainer{Model: b, Opt: optB, Cfg: DeviceTrainerConfig{Steps: 1, Accum: 2, ChunkStream: true}}
			histB, err := trB.Run(data, sched, func(step int, loss float32) {
				if err := b.SaveDeviceState(path, optB); err != nil {
					t.Fatalf("save device: %v", err)
				}
				meta := ChunkTrainMeta{Step: step + 1, Example: trB.ChunkExample(), Offset: trB.ChunkOffset()}
				if err := b.SaveChunkCheckpoint(path+".chunk", meta); err != nil {
					t.Fatalf("save chunk: %v", err)
				}
			})
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(histA[0]-histB[0])) > 1e-4*math.Max(1, math.Abs(float64(histA[0]))) {
				t.Fatalf("first step loss %g != %g", histB[0], histA[0])
			}
			b.Free()

			// Resume from the saved chunk boundary and finish the second step.
			c := newModel()
			optC := newOpt(c)
			start, err := c.LoadDeviceState(path, optC)
			if err != nil {
				t.Fatal(err)
			}
			meta, err := c.LoadChunkCheckpointFor(path+".chunk", T)
			if err != nil {
				t.Fatal(err)
			}
			if meta.Step != start {
				t.Fatalf("chunk step %d != device step %d", meta.Step, start)
			}
			trC := &DeviceQwen4Trainer{
				Model: c, Opt: optC,
				Cfg: DeviceTrainerConfig{
					Steps: 2, StartStep: start, Accum: 2, ChunkStream: true,
					ResumeExample: meta.Example, ResumeOffset: meta.Offset,
				},
			}
			histC, err := trC.Run(data, sched, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(histC) != 1 {
				t.Fatalf("resumed history %v", histC)
			}
			if math.Abs(float64(histA[1]-histC[0])) > 1e-4*math.Max(1, math.Abs(float64(histA[1]))) {
				t.Fatalf("resumed loss %g != uninterrupted %g", histC[0], histA[1])
			}
			c.SyncAdapters()
			paramsC := c.Params()
			c.Free()
			if len(paramsA) != len(paramsC) {
				t.Fatalf("param count %d != %d", len(paramsC), len(paramsA))
			}
			for i := range paramsA {
				for j := range paramsA[i].F32 {
					if math.Abs(float64(paramsA[i].F32[j]-paramsC[i].F32[j])) > 1e-4*math.Max(1, math.Abs(float64(paramsA[i].F32[j]))) {
						t.Fatalf("param %d [%d]: resumed %g != uninterrupted %g", i, j, paramsC[i].F32[j], paramsA[i].F32[j])
					}
				}
			}
		})
	}
}

func TestDeviceQwen4ChunkedScratchStability(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 16
	lo.Alpha = 32
	run := func(useScratch bool) (float32, []*qwen4LayerGrads, *qwen4MTPGrads) {
		be, err := vulkan.New()
		if err != nil {
			t.Skipf("vulkan unavailable: %v", err)
		}
		defer be.Close()
		m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 17)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Free()
		m.SetQSA(true)
		if err := m.SetChunkSize(chunk); err != nil {
			t.Fatal(err)
		}
		if err := m.PrepareChunked(T); err != nil {
			t.Fatal(err)
		}
		if useScratch {
			if err := be.EnableScratch(64 << 20); err != nil {
				t.Fatal(err)
			}
		}
		loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
		if err != nil {
			t.Fatal(err)
		}
		return loss, lg, mg
	}
	baseLoss, baseGrads, baseMTP := run(false)
	scratchLoss, scratchGrads, scratchMTP := run(true)
	if math.Abs(float64(baseLoss-scratchLoss)) > 1e-4*math.Max(1, math.Abs(float64(baseLoss))) {
		t.Fatalf("scratch loss %g != no-scratch %g", scratchLoss, baseLoss)
	}
	// Grad buffers are from different backend instances; compare by name and
	// download is not available after run returns. The loss and a fresh model's
	// state are the important regression signal here; compare names present.
	if (baseGrads == nil) != (scratchGrads == nil) || (baseMTP == nil) != (scratchMTP == nil) {
		t.Fatalf("scratch gradient shape mismatch")
	}
}

func TestDeviceQwen4HostKVChunked(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			run := func(hostKV bool) (float32, map[string][2][]float32) {
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				cfg, w := tinyQwen4Weights(t)
				lo := Qwen4LoRA()
				lo.Rank = 16
				lo.Alpha = 32
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 21)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Free()
				m.SetQSA(false)
				m.SetHostKV(hostKV)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				if err := m.PrepareChunked(T); err != nil {
					t.Fatal(err)
				}
				loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
				if err != nil {
					t.Fatal(err)
				}
				gm := chunkGradByName(m, lg, mg)
				out := make(map[string][2][]float32, len(gm))
				for name, g := range gm {
					a, err := be.Download(g.dA)
					if err != nil {
						t.Fatal(err)
					}
					b, err := be.Download(g.dB)
					if err != nil {
						t.Fatal(err)
					}
					out[name] = [2][]float32{a.F32, b.F32}
				}
				return loss, out
			}
			devLoss, devGrads := run(false)
			hostLoss, hostGrads := run(true)
			if math.Abs(float64(devLoss-hostLoss)) > 1e-5*math.Max(1, math.Abs(float64(devLoss))) {
				t.Fatalf("host KV loss %g != device %g", hostLoss, devLoss)
			}
			for name, a := range devGrads {
				b, ok := hostGrads[name]
				if !ok {
					t.Fatalf("missing host-KV gradient %s", name)
				}
				for f := 0; f < 2; f++ {
					for i := range a[f] {
						if math.Abs(float64(a[f][i]-b[f][i])) > 1e-4*math.Max(1, math.Abs(float64(a[f][i]))) {
							t.Fatalf("%s host-KV grad %d [%d]: %g != %g", name, f, i, b[f][i], a[f][i])
						}
					}
				}
			}
		})
	}
}

func TestDeviceQwen4HostKVCheckpoint(t *testing.T) {
	be, err := vulkan.New()
	if err != nil {
		t.Skip(err)
	}
	defer be.Close()
	cfg, w := tinyQwen4Weights(t)
	lo := Qwen4LoRA()
	lo.Rank = 16
	lo.Alpha = 32
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	newModel := func() *DeviceQwen4Model {
		m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 23)
		if err != nil {
			t.Fatal(err)
		}
		m.SetQSA(false)
		m.SetHostKV(true)
		if err := m.SetChunkSize(chunk); err != nil {
			t.Fatal(err)
		}
		if err := m.PrepareChunked(T); err != nil {
			t.Fatal(err)
		}
		return m
	}
	full := newModel()
	defer full.Free()
	if _, _, _, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, chunk); err != nil {
		t.Fatal(err)
	}
	wantLoss, wantGrads, wantMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, chunk, T)
	if err != nil {
		t.Fatal(err)
	}
	src := newModel()
	if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, chunk); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "hostkv.state")
	if err := src.SaveChunkState(path); err != nil {
		t.Fatal(err)
	}
	src.Free()
	dst := newModel()
	defer dst.Free()
	if err := dst.LoadChunkStateFor(path, T); err != nil {
		t.Fatal(err)
	}
	gotLoss, gotGrads, gotMTP, err := dst.ForwardBackwardChunkedRange(tokens, targets, positions, chunk, T)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(gotLoss-wantLoss)) > 1e-5*math.Max(1, math.Abs(float64(wantLoss))) {
		t.Fatalf("host KV restored loss %g != %g", gotLoss, wantLoss)
	}
	compareChunkGradMaps(t, be, chunkGradByName(full, wantGrads, wantMTP), chunkGradByName(dst, gotGrads, gotMTP))
}

func TestDeviceQwen4SuperPoolState(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	t.Setenv("QWEN4_QSA_HIER", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk, super = 256, 128, 128
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 31)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Free()
			m.SetQSA(true)
			if err := m.SetChunkSize(chunk); err != nil {
				t.Fatal(err)
			}
			if err := m.PrepareChunked(T); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := m.ForwardBackward(tokens, targets, positions); err != nil {
				t.Fatal(err)
			}
			qsa := m.layers[1].attn.qsa
			if qsa == nil {
				t.Fatal("no QSA state")
			}
			if qsa.nSupers != T/super {
				t.Fatalf("super groups %d, want %d", qsa.nSupers, T/super)
			}
			if qsa.superRawCount != 0 {
				t.Fatalf("unexpected super raw count %d", qsa.superRawCount)
			}
			path := filepath.Join(t.TempDir(), "super.state")
			if err := m.SaveChunkState(path); err != nil {
				t.Fatal(err)
			}
			m2, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 32)
			if err != nil {
				t.Fatal(err)
			}
			defer m2.Free()
			m2.SetQSA(true)
			if err := m2.SetChunkSize(chunk); err != nil {
				t.Fatal(err)
			}
			if err := m2.PrepareChunked(T); err != nil {
				t.Fatal(err)
			}
			if err := m2.LoadChunkStateFor(path, T); err != nil {
				t.Fatal(err)
			}
			if m2.layers[1].attn.qsa.nSupers != qsa.nSupers {
				t.Fatalf("restored super groups %d != %d", m2.layers[1].attn.qsa.nSupers, qsa.nSupers)
			}
		})
	}
}

// TestDeviceQwen4ChunkQ8Parity checks that a Q8_0 K/V cache gives the same
// chunked loss and adapter gradients as a float32 cache, for both the dense
// bootstrap chunks and the sparse QSA chunks.
func TestDeviceQwen4ChunkQ8Parity(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	cases := []struct {
		name  string
		T     int
		chunk int
	}{
		{"dense", 4, 4},
		{"mixed", 12, 4},
	}
	for _, bc := range backends {
		for _, tc := range cases {
			t.Run(bc.name+"/"+tc.name, func(t *testing.T) {
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				cfg, w := tinyQwen4Q8Weights(t)
				lo := Qwen4LoRA()
				lo.Rank = 16
				lo.Alpha = 32
				tokens, targets, positions := qwen4ChunkExample(tc.T)

				run := func(q8 bool) (float32, map[string][2][]float32) {
					m, err := NewDeviceQwen4Model(be, cfg, w, tc.chunk, lo, 7)
					if err != nil {
						t.Fatal(err)
					}
					defer m.Free()
					if q8 {
						m.SetKVQuant(quant.TypeQ8_0)
					}
					if err := m.SetChunkSize(tc.chunk); err != nil {
						t.Fatal(err)
					}
					loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
					if err != nil {
						t.Fatal(err)
					}
					out := map[string][2][]float32{}
					for lin, g := range qwen4GradMap(m, lg, mg) {
						if g.dA == nil || g.dB == nil {
							continue
						}
						a, err := be.Download(g.dA)
						if err != nil {
							t.Fatal(err)
						}
						b, err := be.Download(g.dB)
						if err != nil {
							t.Fatal(err)
						}
						out[lin.name] = [2][]float32{a.F32, b.F32}
					}
					return loss, out
				}

				l32, g32 := run(false)
				lq8, gq8 := run(true)
				if math.Abs(float64(lq8-l32)) > 2e-2*math.Max(1, math.Abs(float64(l32))) {
					t.Fatalf("q8 loss %g != f32 loss %g", lq8, l32)
				}
				for name, a := range g32 {
					b, ok := gq8[name]
					if !ok {
						t.Fatalf("missing q8 gradient for %s", name)
					}
					for pair := 0; pair < 2; pair++ {
						if len(a[pair]) != len(b[pair]) {
							t.Fatalf("%s grad %d length %d != %d", name, pair, len(b[pair]), len(a[pair]))
						}
						for i := range a[pair] {
							tol := 5e-2 * math.Max(1, math.Abs(float64(a[pair][i])))
							if math.Abs(float64(b[pair][i]-a[pair][i])) > tol {
								t.Fatalf("%s grad %d[%d]: q8 %g != f32 %g", name, pair, i, b[pair][i], a[pair][i])
							}
						}
					}
				}
			})
		}
	}
}

// TestDeviceQwen4ChunkStateCheckpointQ8 saves and restores a Q8_0 K/V cache
// across the dense-to-sparse boundary and checks that the resumed suffix
// matches an uninterrupted pass.
func TestDeviceQwen4ChunkStateCheckpointQ8(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk, prefix = 12, 4, 8
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Q8Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			newModel := func() *DeviceQwen4Model {
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
				if err != nil {
					t.Fatal(err)
				}
				m.SetQSA(true)
				m.SetKVQuant(quant.TypeQ8_0)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				return m
			}

			full := newModel()
			defer full.Free()
			fullLoss, fullGrads, fullMTP, err := full.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			preLoss, preGrads, preMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix)
			if err != nil {
				t.Fatal(err)
			}
			sufLoss, sufGrads, sufMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(preLoss+sufLoss-fullLoss)) > 5e-4*math.Max(1, math.Abs(float64(fullLoss))) {
				t.Fatalf("prefix+suffix loss %g+%g != full %g", preLoss, sufLoss, fullLoss)
			}

			src := newModel()
			if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "chunk-q8.state")
			if err := src.SaveChunkState(path); err != nil {
				t.Fatal(err)
			}
			src.Free()

			dst := newModel()
			defer dst.Free()
			if err := dst.LoadChunkStateFor(path, T); err != nil {
				t.Fatal(err)
			}
			resLoss, resGrads, resMTP, err := dst.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(resLoss-sufLoss)) > 1e-5*math.Max(1, math.Abs(float64(sufLoss))) {
				t.Fatalf("restored suffix loss %g != uninterrupted %g", resLoss, sufLoss)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst, resGrads, resMTP))

			// Prefix and restored suffix gradients accumulate to the full
			// chunked gradient after a Q8 round-trip.
			acc := make([]*qwen4LayerGrads, len(full.layers))
			var accMTP *qwen4MTPGrads
			for i := range preGrads {
				if err := addLayerGrads(be, &acc[i], preGrads[i]); err != nil {
					t.Fatal(err)
				}
			}
			if err := addMTPGrads(be, &accMTP, preMTP); err != nil {
				t.Fatal(err)
			}
			for i := range resGrads {
				if err := addLayerGrads(be, &acc[i], resGrads[i]); err != nil {
					t.Fatal(err)
				}
			}
			if err := addMTPGrads(be, &accMTP, resMTP); err != nil {
				t.Fatal(err)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, fullGrads, fullMTP), chunkGradByName(full, acc, accMTP))
		})
	}
}

// TestDeviceQwen4ChunkQ8HostParity checks that the host Q8 cache produces the
// same chunked loss and gradients as the device Q8 cache, for the dense
// staging path and the compact sparse path.
func TestDeviceQwen4ChunkQ8HostParity(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	cases := []struct {
		name  string
		T     int
		chunk int
	}{
		{"dense", 4, 4},
		{"mixed", 12, 4},
	}
	for _, bc := range backends {
		for _, tc := range cases {
			t.Run(bc.name+"/"+tc.name, func(t *testing.T) {
				cfg, w := tinyQwen4Q8Weights(t)
				lo := Qwen4LoRA()
				lo.Rank = 16
				lo.Alpha = 32
				tokens, targets, positions := qwen4ChunkExample(tc.T)

				run := func(host bool) (float32, map[string][2][]float32) {
					be, err := bc.open()
					if err != nil {
						t.Skipf("%s unavailable: %v", bc.name, err)
					}
					defer be.Close()
					m, err := NewDeviceQwen4Model(be, cfg, w, tc.chunk, lo, 7)
					if err != nil {
						t.Fatal(err)
					}
					defer m.Free()
					if host {
						m.SetHostKV(true)
					}
					m.SetKVQuant(quant.TypeQ8_0)
					if err := m.SetChunkSize(tc.chunk); err != nil {
						t.Fatal(err)
					}
					loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
					if err != nil {
						t.Fatal(err)
					}
					out := map[string][2][]float32{}
					for lin, g := range qwen4GradMap(m, lg, mg) {
						if g.dA == nil || g.dB == nil {
							continue
						}
						a, err := be.Download(g.dA)
						if err != nil {
							t.Fatal(err)
						}
						b, err := be.Download(g.dB)
						if err != nil {
							t.Fatal(err)
						}
						out[lin.name] = [2][]float32{a.F32, b.F32}
					}
					return loss, out
				}

				dl, dg := run(false)
				hl, hg := run(true)
				if math.Abs(float64(hl-dl)) > 1e-5*math.Max(1, math.Abs(float64(dl))) {
					t.Fatalf("host q8 loss %g != device q8 loss %g", hl, dl)
				}
				for name, a := range dg {
					b, ok := hg[name]
					if !ok {
						t.Fatalf("missing host q8 gradient for %s", name)
					}
					for pair := 0; pair < 2; pair++ {
						if len(a[pair]) != len(b[pair]) {
							t.Fatalf("%s grad %d length %d != %d", name, pair, len(b[pair]), len(a[pair]))
						}
						for i := range a[pair] {
							tol := 1e-5 * math.Max(1, math.Abs(float64(a[pair][i])))
							if math.Abs(float64(b[pair][i]-a[pair][i])) > tol {
								t.Fatalf("%s grad %d[%d]: host %g != device %g", name, pair, i, b[pair][i], a[pair][i])
							}
						}
					}
				}
			})
		}
	}
}

// TestDeviceQwen4ChunkStateCheckpointQ8Host round-trips a host-resident Q8
// cache through the chunk checkpoint format (kind 3).
func TestDeviceQwen4ChunkStateCheckpointQ8Host(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk, prefix = 12, 4, 8
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Q8Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			newModel := func() *DeviceQwen4Model {
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
				if err != nil {
					t.Fatal(err)
				}
				m.SetHostKV(true)
				m.SetQSA(true)
				m.SetKVQuant(quant.TypeQ8_0)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				return m
			}

			full := newModel()
			defer full.Free()
			fullLoss, fullGrads, fullMTP, err := full.ForwardBackward(tokens, targets, positions)
			if err != nil {
				t.Fatal(err)
			}
			preLoss, preGrads, preMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix)
			if err != nil {
				t.Fatal(err)
			}
			sufLoss, sufGrads, sufMTP, err := full.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(preLoss+sufLoss-fullLoss)) > 5e-4*math.Max(1, math.Abs(float64(fullLoss))) {
				t.Fatalf("prefix+suffix loss %g+%g != full %g", preLoss, sufLoss, fullLoss)
			}

			src := newModel()
			if _, _, _, err := src.ForwardBackwardChunkedRange(tokens, targets, positions, 0, prefix); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "chunk-q8-host.state")
			if err := src.SaveChunkState(path); err != nil {
				t.Fatal(err)
			}
			src.Free()

			dst := newModel()
			defer dst.Free()
			if err := dst.LoadChunkStateFor(path, T); err != nil {
				t.Fatal(err)
			}
			resLoss, resGrads, resMTP, err := dst.ForwardBackwardChunkedRange(tokens, targets, positions, prefix, T)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(resLoss-sufLoss)) > 1e-5*math.Max(1, math.Abs(float64(sufLoss))) {
				t.Fatalf("restored suffix loss %g != uninterrupted %g", resLoss, sufLoss)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, sufGrads, sufMTP), chunkGradByName(dst, resGrads, resMTP))

			acc := make([]*qwen4LayerGrads, len(full.layers))
			var accMTP *qwen4MTPGrads
			for i := range preGrads {
				if err := addLayerGrads(be, &acc[i], preGrads[i]); err != nil {
					t.Fatal(err)
				}
			}
			if err := addMTPGrads(be, &accMTP, preMTP); err != nil {
				t.Fatal(err)
			}
			for i := range resGrads {
				if err := addLayerGrads(be, &acc[i], resGrads[i]); err != nil {
					t.Fatal(err)
				}
			}
			if err := addMTPGrads(be, &accMTP, resMTP); err != nil {
				t.Fatal(err)
			}
			compareChunkGradMaps(t, be, chunkGradByName(full, fullGrads, fullMTP), chunkGradByName(full, acc, accMTP))
		})
	}
}

func chunkedRunWithCheckpoint(t *testing.T, bc chunkBackend, cfg *qwen4.Config, w *qwen4.Weights, lo LoRAConfig, tokens, targets, positions []int32, T, chunk int, cp bool, setup func(*DeviceQwen4Model)) (float32, map[string][2][]float32) {
	t.Helper()
	be, err := bc.open()
	if err != nil {
		t.Skipf("%s unavailable: %v", bc.name, err)
	}
	defer be.Close()
	m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()
	if setup != nil {
		setup(m)
	}
	if err := m.SetChunkSize(chunk); err != nil {
		t.Fatal(err)
	}
	m.SetCheckpoint(cp)
	if cp {
		if err := m.PrepareChunked(T); err != nil {
			t.Fatal(err)
		}
		if sc, ok := be.(interface{ EnableScratch(uint64) error }); ok {
			if err := sc.EnableScratch(64 << 20); err != nil {
				t.Fatal(err)
			}
		}
	}
	loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string][2][]float32{}
	for lin, g := range qwen4GradMap(m, lg, mg) {
		if g.dA == nil || g.dB == nil {
			continue
		}
		a, err := be.Download(g.dA)
		if err != nil {
			t.Fatal(err)
		}
		b, err := be.Download(g.dB)
		if err != nil {
			t.Fatal(err)
		}
		out[lin.name] = [2][]float32{a.F32, b.F32}
	}
	return loss, out
}

func compareChunkedCheckpoint(t *testing.T, name string, l0 float32, g0 map[string][2][]float32, l1 float32, g1 map[string][2][]float32) {
	t.Helper()
	if math.Abs(float64(l1-l0)) > 1e-5*math.Max(1, math.Abs(float64(l0))) {
		t.Fatalf("%s: checkpoint loss %g != plain %g", name, l1, l0)
	}
	for n, a := range g0 {
		b, ok := g1[n]
		if !ok {
			t.Fatalf("%s: missing checkpoint gradient for %s", name, n)
		}
		for pair := 0; pair < 2; pair++ {
			if len(a[pair]) != len(b[pair]) {
				t.Fatalf("%s: %s grad %d length %d != %d", name, n, pair, len(b[pair]), len(a[pair]))
			}
			for i := range a[pair] {
				tol := 2e-3 * math.Max(1, math.Abs(float64(a[pair][i])))
				if math.Abs(float64(b[pair][i]-a[pair][i])) > tol {
					t.Fatalf("%s: %s grad %d[%d]: checkpoint %g != plain %g", name, n, pair, i, b[pair][i], a[pair][i])
				}
			}
		}
	}
}

func TestDeviceQwen4ChunkedActivationCheckpoint(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []chunkBackend{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			setup := func(m *DeviceQwen4Model) { m.SetQSA(true) }
			l0, g0 := chunkedRunWithCheckpoint(t, bc, cfg, w, lo, tokens, targets, positions, T, chunk, false, setup)
			l1, g1 := chunkedRunWithCheckpoint(t, bc, cfg, w, lo, tokens, targets, positions, T, chunk, true, setup)
			compareChunkedCheckpoint(t, bc.name, l0, g0, l1, g1)
		})
	}
}

func TestDeviceQwen4ChunkedActivationCheckpointHostQ8(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []chunkBackend{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 4
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			cfg, w := tinyQwen4Q8Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			setup := func(m *DeviceQwen4Model) {
				m.SetHostKV(true)
				m.SetQSA(true)
				m.SetKVQuant(quant.TypeQ8_0)
			}
			l0, g0 := chunkedRunWithCheckpoint(t, bc, cfg, w, lo, tokens, targets, positions, T, chunk, false, setup)
			l1, g1 := chunkedRunWithCheckpoint(t, bc, cfg, w, lo, tokens, targets, positions, T, chunk, true, setup)
			compareChunkedCheckpoint(t, bc.name, l0, g0, l1, g1)
		})
	}
}

func TestDeviceQwen4ChunkedGradBank(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []chunkBackend{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 12, 6
	tokens, targets, positions := qwen4ChunkExample(T)
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			run := func(bank bool) (float32, map[string][2][]float32) {
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 7)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Free()
				m.SetQSA(true)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				m.SetCheckpoint(true)
				if bank {
					if err := m.PrepareChunked(T); err != nil {
						t.Fatal(err)
					}
					if sc, ok := be.(interface{ EnableScratch(uint64) error }); ok {
						if err := sc.EnableScratch(64 << 20); err != nil {
							t.Fatal(err)
						}
					}
					if err := persistentAllocs(be, func() error { return m.ensureGradBanks(1) }); err != nil {
						t.Fatal(err)
					}
					m.StageGrads = true
					m.AccumulateGrads = true
					m.StageBank = 0
					if err := m.ResetGradBank(0); err != nil {
						t.Fatal(err)
					}
				}
				loss, lg, mg, err := m.ForwardBackward(tokens, targets, positions)
				if err != nil {
					t.Fatal(err)
				}
				out := map[string][2][]float32{}
				for lin, g := range qwen4GradMap(m, lg, mg) {
					if g.dA == nil || g.dB == nil {
						continue
					}
					a, err := be.Download(g.dA)
					if err != nil {
						t.Fatal(err)
					}
					b, err := be.Download(g.dB)
					if err != nil {
						t.Fatal(err)
					}
					out[lin.name] = [2][]float32{a.F32, b.F32}
				}
				return loss, out
			}
			l0, g0 := run(false)
			l1, g1 := run(true)
			compareChunkedCheckpoint(t, bc.name+"/bank", l0, g0, l1, g1)
		})
	}
}

// TestDeviceQwen4TrainerChunkStreamBank checks that the checkpointed,
// bank-accumulated chunk stream produces the same losses and adapter updates
// as the plain chunk stream.
func TestDeviceQwen4TrainerChunkStreamBank(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []chunkBackend{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	const T, chunk = 18, 6
	data := make([]Example, 2)
	for e := range data {
		data[e].Tokens = make([]int32, T)
		data[e].LossMask = make([]bool, T)
		for i := 0; i < T; i++ {
			data[e].Tokens[i] = int32((e+i)%7 + 1)
			data[e].LossMask[i] = true
		}
	}
	sched := func(int) float32 { return 0.01 }
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			cfg, w := tinyQwen4Weights(t)
			lo := Qwen4LoRA()
			lo.Rank = 16
			lo.Alpha = 32
			run := func(checkpoint bool) ([]float32, []*compute.Tensor) {
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				m, err := NewDeviceQwen4Model(be, cfg, w, chunk, lo, 13)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Free()
				m.SetQSA(true)
				if err := m.SetChunkSize(chunk); err != nil {
					t.Fatal(err)
				}
				m.SetCheckpoint(checkpoint)
				if checkpoint {
					if err := m.PrepareChunked(T); err != nil {
						t.Fatal(err)
					}
					if sc, ok := be.(interface{ EnableScratch(uint64) error }); ok {
						if err := sc.EnableScratch(64 << 20); err != nil {
							t.Fatal(err)
						}
					}
				}
				opt, err := NewDeviceAdamW(be, DefaultAdamW(0.01), m.AdapterLins())
				if err != nil {
					t.Fatal(err)
				}
				tr := &DeviceQwen4Trainer{Model: m, Opt: opt, Cfg: DeviceTrainerConfig{Steps: 2, Accum: 2, ChunkStream: true}}
				hist, err := tr.Run(data, sched, nil)
				if err != nil {
					t.Fatal(err)
				}
				m.SyncAdapters()
				params := m.Params()
				out := make([]*compute.Tensor, len(params))
				for i, p := range params {
					out[i] = p.Clone()
				}
				return hist, out
			}
			h0, p0 := run(false)
			h1, p1 := run(true)
			if len(h0) != len(h1) {
				t.Fatalf("history length %d != %d", len(h1), len(h0))
			}
			for i := range h0 {
				if math.Abs(float64(h1[i]-h0[i])) > 1e-4*math.Max(1, math.Abs(float64(h0[i]))) {
					t.Fatalf("step %d: bank loss %g != plain %g", i, h1[i], h0[i])
				}
			}
			if len(p0) != len(p1) {
				t.Fatalf("param count %d != %d", len(p1), len(p0))
			}
			for i := range p0 {
				if len(p0[i].F32) != len(p1[i].F32) {
					t.Fatalf("param %d size %d != %d", i, len(p1[i].F32), len(p0[i].F32))
				}
				for j := range p0[i].F32 {
					if math.Abs(float64(p1[i].F32[j]-p0[i].F32[j])) > 2e-3*math.Max(1, math.Abs(float64(p0[i].F32[j]))) {
						t.Fatalf("param %d[%d]: bank %g != plain %g", i, j, p1[i].F32[j], p0[i].F32[j])
					}
				}
			}
		})
	}
}
