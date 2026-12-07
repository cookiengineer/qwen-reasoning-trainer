package train

import (
	"bytes"
	"math"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/cpu"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

func tinyQwen4Weights(t *testing.T) (*qwen4.Config, *qwen4.Weights) {
	t.Helper()
	return tinyQwen4WeightsFrom(t, tinyQwen4GGUF(t))
}

func tinyQwen4MTPWeights(t *testing.T) (*qwen4.Config, *qwen4.Weights) {
	t.Helper()
	return tinyQwen4WeightsFrom(t, tinyQwen4MTPGGUF(t))
}

// tinyQwen4Q8Weights uses a 64-wide attention head so the Q8 K/V kernels can
// run end-to-end.
func tinyQwen4Q8Weights(t *testing.T) (*qwen4.Config, *qwen4.Weights) {
	t.Helper()
	return tinyQwen4WeightsFrom(t, tinyQwen4Q8GGUF(t))
}

func tinyQwen4WeightsFrom(t *testing.T, buf []byte) (*qwen4.Config, *qwen4.Weights) {
	t.Helper()
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		t.Fatal(err)
	}
	w, err := qwen4.LoadFromGGUF(g, mc)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := qwen4.FromModelcfg(mc)
	if err != nil {
		t.Fatal(err)
	}
	return cfg, w
}

func gradCheckInput(t *testing.T, x *compute.Tensor, dx *compute.Tensor, forward func(*compute.Tensor) (*compute.Tensor, error), tol float64) {
	t.Helper()
	eps := float32(1e-3)
	obj := func(v []float32) float64 {
		xx := &compute.Tensor{Dims: x.Dims, Type: 0, F32: v}
		m, err := forward(xx)
		if err != nil {
			t.Fatal(err)
		}
		var s float64
		for _, y := range m.F32 {
			s += float64(y)
		}
		return s
	}
	base := append([]float32(nil), x.F32...)
	for i := range base {
		v := append([]float32(nil), base...)
		v[i] += eps
		fp := obj(v)
		v[i] = base[i] - eps
		fm := obj(v)
		num := (fp - fm) / (2 * float64(eps))
		if math.Abs(num-float64(dx.F32[i])) > tol*math.Max(1, math.Abs(num)) {
			t.Fatalf("elem %d: analytic %g numeric %g", i, dx.F32[i], num)
		}
	}
}

func TestDeviceQwen4AttentionGrad(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	const T = 2
	x := compute.NewF32(cfg.NEmbd, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	be := cpu.New()
	attn, err := NewDeviceQwen4Attention(be, cfg, &w.Layers[1], 1, lo, 3)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := attn.Forward(upTensor(t, be, x), []int32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	dY := compute.NewF32(cfg.NEmbd, T)
	for i := range dY.F32 {
		dY.F32[i] = 1
	}
	dYb, _ := be.Upload(dY)
	g, err := attn.Backward(ctx, dYb, []int32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	dx, err := be.Download(g.DX)
	if err != nil {
		t.Fatal(err)
	}
	gradCheckInput(t, x, dx, func(xx *compute.Tensor) (*compute.Tensor, error) {
		c, err := attn.Forward(upTensor(t, be, xx), []int32{0, 1})
		if err != nil {
			return nil, err
		}
		return be.Download(c.o)
	}, 5e-2)
}

func TestDeviceQwen4GDNGrad(t *testing.T) {
	cfg, w := tinyQwen4Weights(t)
	const T = 2
	x := compute.NewF32(cfg.NEmbd, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	be := cpu.New()
	gdn, err := NewDeviceQwen4GDN(be, cfg, &w.Layers[0], lo, 3)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := gdn.Forward(upTensor(t, be, x), []int32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	dY := compute.NewF32(cfg.NEmbd, T)
	for i := range dY.F32 {
		dY.F32[i] = 1
	}
	dYb, _ := be.Upload(dY)
	g, err := gdn.Backward(ctx, dYb)
	if err != nil {
		t.Fatal(err)
	}
	dx, err := be.Download(g.DX)
	if err != nil {
		t.Fatal(err)
	}
	gradCheckInput(t, x, dx, func(xx *compute.Tensor) (*compute.Tensor, error) {
		c, err := gdn.Forward(upTensor(t, be, xx), []int32{0, 1})
		if err != nil {
			return nil, err
		}
		return be.Download(c.y)
	}, 5e-2)
}

func upTensor(t *testing.T, be compute.Backend, x *compute.Tensor) compute.Buffer {
	t.Helper()
	b, err := be.Upload(x)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestDeviceQwen4QSAttentionGrad(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  string
	}{
		{name: "host-selector"},
		{name: "device-selector", env: "1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.env != "" {
				t.Setenv("QWEN4_QSA_DEVICE", tc.env)
			}
			t.Run("cpu", func(t *testing.T) {
				testDeviceQwen4QSAttentionGradBackend(t, cpu.New())
			})
			v, err := vulkan.New()
			if err != nil {
				t.Skipf("vulkan unavailable: %v", err)
			}
			defer v.Close()
			t.Run("vulkan", func(t *testing.T) {
				testDeviceQwen4QSAttentionGradBackend(t, v)
			})
		})
	}
}

func testDeviceQwen4QSAttentionGradBackend(t *testing.T, be compute.Backend) {
	cfg, w := tinyQwen4Weights(t)
	const T = 6
	x := compute.NewF32(cfg.NEmbd, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	attn, err := NewDeviceQwen4Attention(be, cfg, &w.Layers[1], 1, lo, 3)
	if err != nil {
		t.Fatal(err)
	}
	positions := []int32{0, 1, 2, 3, 4, 5}
	ctx, err := attn.Forward(upTensor(t, be, x), positions)
	if err != nil {
		t.Fatal(err)
	}
	dY := compute.NewF32(cfg.NEmbd, T)
	for i := range dY.F32 {
		dY.F32[i] = 1
	}
	dYb, _ := be.Upload(dY)
	g, err := attn.Backward(ctx, dYb, positions)
	if err != nil {
		t.Fatal(err)
	}
	dx, err := be.Download(g.DX)
	if err != nil {
		t.Fatal(err)
	}
	gradCheckInput(t, x, dx, func(xx *compute.Tensor) (*compute.Tensor, error) {
		c, err := attn.Forward(upTensor(t, be, xx), positions)
		if err != nil {
			return nil, err
		}
		defer attn.releaseCtx(c)
		return be.Download(c.o)
	}, 3e-1)
}

// TestDeviceQwen4AttentionChunkedMatchesFull checks the persistent KV cache and
// raw-prefix QSA pool state against a single full-sequence attention pass.
func TestDeviceQwen4AttentionChunkedMatchesFull(t *testing.T) {
	t.Setenv("QWEN4_QSA_DEVICE", "1")
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			lw := &w.Layers[1]
			const T, split = 12, 7
			if T <= cfg.IndexerTopK+cfg.CompressRatio(1)-1 || split <= cfg.IndexerTopK+cfg.CompressRatio(1)-1 {
				t.Fatalf("test split %d is below the QSA threshold", split)
			}
			x := compute.NewF32(cfg.NEmbd, T)
			for i := range x.F32 {
				x.F32[i] = float32(i%7)*0.1 - 0.3
			}
			positions := make([]int32, T)
			for i := range positions {
				positions[i] = int32(i)
			}
			lo := Qwen4LoRA()
			lo.Rank = 2
			lo.Alpha = 4
			full, err := NewDeviceQwen4Attention(be, cfg, lw, 1, lo, 9)
			if err != nil {
				t.Fatal(err)
			}
			defer full.Free()
			chunk, err := NewDeviceQwen4Attention(be, cfg, lw, 1, lo, 9)
			if err != nil {
				t.Fatal(err)
			}
			defer chunk.Free()
			chunk.SetChunked(true)
			if err := chunk.SetChunkCapacity(T); err != nil {
				t.Fatal(err)
			}

			fctx, err := full.Forward(upTensor(t, be, x), positions)
			if err != nil {
				t.Fatal(err)
			}
			defer full.releaseCtx(fctx)
			fullOut, err := be.Download(fctx.o)
			if err != nil {
				t.Fatal(err)
			}
			pre := &compute.Tensor{Dims: []int{cfg.NEmbd, split}, F32: x.F32[:split*cfg.NEmbd]}
			suf := &compute.Tensor{Dims: []int{cfg.NEmbd, T - split}, F32: x.F32[split*cfg.NEmbd:]}
			pctx, err := chunk.Forward(upTensor(t, be, pre), positions[:split])
			if err != nil {
				t.Fatal(err)
			}
			preOut, err := be.Download(pctx.o)
			chunk.releaseCtx(pctx)
			if err != nil {
				t.Fatal(err)
			}
			sctx, err := chunk.Forward(upTensor(t, be, suf), positions[split:])
			if err != nil {
				t.Fatal(err)
			}
			sufOut, err := be.Download(sctx.o)
			chunk.releaseCtx(sctx)
			if err != nil {
				t.Fatal(err)
			}
			n := cfg.NEmbd
			for d := 0; d < n; d++ {
				for tok := 0; tok < split; tok++ {
					got := preOut.F32[d+tok*n]
					want := fullOut.F32[d+tok*n]
					if math.Abs(float64(got-want)) > 2e-2 {
						t.Fatalf("prefix [%d,%d]: chunked %g full %g", d, tok, got, want)
					}
				}
				for tok := 0; tok < T-split; tok++ {
					got := sufOut.F32[d+tok*n]
					want := fullOut.F32[d+(split+tok)*n]
					if math.Abs(float64(got-want)) > 2e-2 {
						t.Fatalf("suffix [%d,%d]: chunked %g full %g", d, tok, got, want)
					}
				}
			}
		})
	}
}

// TestDeviceQwen4AttentionChunkedDense checks the F32 KV cache with the dense
// attention path (below the QSA threshold).
func TestDeviceQwen4AttentionChunkedDense(t *testing.T) {
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	for _, bc := range backends {
		t.Run(bc.name, func(t *testing.T) {
			be, err := bc.open()
			if err != nil {
				t.Skipf("%s unavailable: %v", bc.name, err)
			}
			defer be.Close()
			cfg, w := tinyQwen4Weights(t)
			const T, split = 5, 2
			x := compute.NewF32(cfg.NEmbd, T)
			for i := range x.F32 {
				x.F32[i] = float32(i%7)*0.1 - 0.3
			}
			positions := make([]int32, T)
			for i := range positions {
				positions[i] = int32(i)
			}
			lo := Qwen4LoRA()
			lo.Rank = 2
			lo.Alpha = 4
			full, err := NewDeviceQwen4Attention(be, cfg, &w.Layers[1], 1, lo, 9)
			if err != nil {
				t.Fatal(err)
			}
			defer full.Free()
			chunk, err := NewDeviceQwen4Attention(be, cfg, &w.Layers[1], 1, lo, 9)
			if err != nil {
				t.Fatal(err)
			}
			defer chunk.Free()
			chunk.SetChunked(true)
			if err := chunk.SetChunkCapacity(T); err != nil {
				t.Fatal(err)
			}
			fctx, err := full.Forward(upTensor(t, be, x), positions)
			if err != nil {
				t.Fatal(err)
			}
			defer full.releaseCtx(fctx)
			fullOut, err := be.Download(fctx.o)
			if err != nil {
				t.Fatal(err)
			}
			pre := &compute.Tensor{Dims: []int{cfg.NEmbd, split}, F32: x.F32[:split*cfg.NEmbd]}
			suf := &compute.Tensor{Dims: []int{cfg.NEmbd, T - split}, F32: x.F32[split*cfg.NEmbd:]}
			pctx, err := chunk.Forward(upTensor(t, be, pre), positions[:split])
			if err != nil {
				t.Fatal(err)
			}
			preOut, err := be.Download(pctx.o)
			chunk.releaseCtx(pctx)
			if err != nil {
				t.Fatal(err)
			}
			sctx, err := chunk.Forward(upTensor(t, be, suf), positions[split:])
			if err != nil {
				t.Fatal(err)
			}
			sufOut, err := be.Download(sctx.o)
			chunk.releaseCtx(sctx)
			if err != nil {
				t.Fatal(err)
			}
			n := cfg.NEmbd
			for d := 0; d < n; d++ {
				for tok := 0; tok < split; tok++ {
					if math.Abs(float64(preOut.F32[d+tok*n]-fullOut.F32[d+tok*n])) > 2e-2 {
						t.Fatalf("dense prefix [%d,%d]", d, tok)
					}
				}
				for tok := 0; tok < T-split; tok++ {
					if math.Abs(float64(sufOut.F32[d+tok*n]-fullOut.F32[d+(split+tok)*n])) > 2e-2 {
						t.Fatalf("dense suffix [%d,%d]", d, tok)
					}
				}
			}
		})
	}
}

func TestDeviceQwen4AttentionChunkedBackward(t *testing.T) {
	cases := []struct {
		name  string
		T     int
		split int
		qsa   bool
	}{
		{name: "dense", T: 5, split: 2},
		{name: "qsa", T: 12, split: 7, qsa: true},
	}
	backends := []struct {
		name string
		open func() (compute.Backend, error)
	}{
		{"cpu", func() (compute.Backend, error) { return cpu.New(), nil }},
		{"vulkan", func() (compute.Backend, error) { return vulkan.New() }},
	}
	for _, tc := range cases {
		for _, bc := range backends {
			t.Run(tc.name+"/"+bc.name, func(t *testing.T) {
				if tc.qsa {
					t.Setenv("QWEN4_QSA_DEVICE", "1")
				}
				be, err := bc.open()
				if err != nil {
					t.Skipf("%s unavailable: %v", bc.name, err)
				}
				defer be.Close()
				testDeviceQwen4ChunkedBackward(t, be, tc.T, tc.split)
			})
		}
	}
}

func testDeviceQwen4ChunkedBackward(t *testing.T, be compute.Backend, T, split int) {
	cfg, w := tinyQwen4Weights(t)
	lw := &w.Layers[1]
	n := cfg.NEmbd
	x := compute.NewF32(n, T)
	for i := range x.F32 {
		x.F32[i] = float32(i%7)*0.1 - 0.3
	}
	positions := make([]int32, T)
	for i := range positions {
		positions[i] = int32(i)
	}
	lo := Qwen4LoRA()
	lo.Rank = 2
	lo.Alpha = 4
	full, err := NewDeviceQwen4Attention(be, cfg, lw, 1, lo, 9)
	if err != nil {
		t.Fatal(err)
	}
	defer full.Free()
	chunk, err := NewDeviceQwen4Attention(be, cfg, lw, 1, lo, 9)
	if err != nil {
		t.Fatal(err)
	}
	defer chunk.Free()
	chunk.SetChunked(true)
	if err := chunk.SetChunkCapacity(T); err != nil {
		t.Fatal(err)
	}

	dYFull := compute.NewF32(n, T)
	for tok := split; tok < T; tok++ {
		for d := 0; d < n; d++ {
			dYFull.F32[d+tok*n] = float32((d+tok)%5)*0.2 - 0.3
		}
	}
	fctx, err := full.Forward(upTensor(t, be, x), positions)
	if err != nil {
		t.Fatal(err)
	}
	gFull, err := full.Backward(fctx, upTensor(t, be, dYFull), positions)
	if err != nil {
		t.Fatal(err)
	}
	dxFull, err := be.Download(gFull.DX)
	full.releaseCtx(fctx)
	if err != nil {
		t.Fatal(err)
	}

	pre := &compute.Tensor{Dims: []int{n, split}, F32: x.F32[:split*n]}
	suf := &compute.Tensor{Dims: []int{n, T - split}, F32: x.F32[split*n:]}
	pctx, err := chunk.Forward(upTensor(t, be, pre), positions[:split])
	if err != nil {
		t.Fatal(err)
	}
	chunk.releaseCtx(pctx)
	sctx, err := chunk.Forward(upTensor(t, be, suf), positions[split:])
	if err != nil {
		t.Fatal(err)
	}
	dYChunk := &compute.Tensor{Dims: []int{n, T - split}, F32: append([]float32(nil), dYFull.F32[split*n:]...)}
	gChunk, err := chunk.Backward(sctx, upTensor(t, be, dYChunk), positions[split:])
	if err != nil {
		t.Fatal(err)
	}
	dxChunk, err := be.Download(gChunk.DX)
	chunk.releaseCtx(sctx)
	if err != nil {
		t.Fatal(err)
	}
	for d := 0; d < n; d++ {
		for tok := 0; tok < T-split; tok++ {
			want := dxFull.F32[d+(split+tok)*n]
			got := dxChunk.F32[d+tok*n]
			if math.Abs(float64(got-want)) > 3e-2*math.Max(1, math.Abs(float64(want))) {
				t.Fatalf("dX suffix [%d,%d]: chunked %g full %g", d, tok, got, want)
			}
		}
	}

	// Finite difference of the selected output against the chunked dX.
	obj := func(v []float32) float64 {
		xx := &compute.Tensor{Dims: []int{n, T}, F32: v}
		c, err := full.Forward(upTensor(t, be, xx), positions)
		if err != nil {
			t.Fatal(err)
		}
		defer full.releaseCtx(c)
		o, err := be.Download(c.o)
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i := range o.F32 {
			sum += float64(o.F32[i]) * float64(dYFull.F32[i])
		}
		return sum
	}
	base := append([]float32(nil), x.F32...)
	eps := float32(1e-3)
	for d := 0; d < n; d++ {
		for tok := 0; tok < T-split; tok++ {
			idx := d + (split+tok)*n
			v := append([]float32(nil), base...)
			v[idx] += eps
			fp := obj(v)
			v[idx] = base[idx] - eps
			fm := obj(v)
			num := (fp - fm) / (2 * float64(eps))
			got := float64(dxChunk.F32[d+tok*n])
			if math.Abs(num-got) > 5e-2*math.Max(1, math.Abs(num)) {
				t.Fatalf("finite diff [%d,%d]: analytic %g numeric %g", d, tok, got, num)
			}
		}
	}
}
