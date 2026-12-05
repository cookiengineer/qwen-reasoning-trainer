package vulkan_test

import (
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
)

func TestQwen4HCParity(t *testing.T) {
	c, v := newBackends(t)
	ch, ok := c.(compute.Qwen4HCBackend)
	if !ok {
		t.Fatal("cpu backend lacks Qwen4HCBackend")
	}
	vh, ok := v.(compute.Qwen4HCBackend)
	if !ok {
		t.Fatal("vulkan backend lacks Qwen4HCBackend")
	}
	const n, hc, T = 4, 3, 2
	x := up(t, v, []int{n, hc, T}, []float32{
		0.1, -0.2, 0.3, -0.4,
		0.5, -0.6, 0.7, -0.8,
		0.9, -1.0, 1.1, -1.2,
		1.3, -1.4, 1.5, -1.6,
		1.7, -1.8, 1.9, -2.0,
		2.1, -2.2, 2.3, -2.4,
	})
	gamma := up(t, v, []int{hc * n}, []float32{0.5, 1.1, 0.9, 1.3, 0.7, 1.2, 1.4, 0.6, 1.0, 0.8, 1.5, 0.4})
	co, err := ch.StreamGamma(up(t, c, []int{n, hc, T}, xvals(x)), up(t, c, []int{hc * n}, gammaVals()), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err := vh.StreamGamma(x, gamma, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "stream_gamma", down(t, v, vo), down(t, c, co))

	xs := up(t, v, []int{n, hc, T}, xvals(x))
	co, err = ch.MeanStreams(up(t, c, []int{n, hc, T}, xvals(x)), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err = vh.MeanStreams(xs, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "mean_streams", down(t, v, vo), down(t, c, co))

	g := up(t, v, []int{n, T}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	co, err = ch.MeanStreamsBack(up(t, c, []int{n, T}, []float32{1, 2, 3, 4, 5, 6, 7, 8}), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err = vh.MeanStreamsBack(g, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "mean_streams_back", down(t, v, vo), down(t, c, co))

	res := up(t, v, []int{n, hc, T}, xvals(x))
	block := up(t, v, []int{n, T}, []float32{0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9})
	inject := up(t, v, []int{hc, T}, []float32{1.1, 0.9, 1.3, 0.7, 1.2, 0.8})
	co, err = ch.HCCombine(up(t, c, []int{n, hc, T}, xvals(x)), up(t, c, []int{n, T}, blockVals()), up(t, c, []int{hc, T}, injectVals()), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err = vh.HCCombine(res, block, inject, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "hc_combine", down(t, v, vo), down(t, c, co))

	co, err = ch.HCCombineBackBlock(up(t, c, []int{n, hc, T}, xvals(x)), up(t, c, []int{hc, T}, injectVals()), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err = vh.HCCombineBackBlock(res, inject, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "hc_combine_back_block", down(t, v, vo), down(t, c, co))

	co, err = ch.HCCombineBackInject(up(t, c, []int{n, hc, T}, xvals(x)), up(t, c, []int{n, T}, blockVals()), n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	vo, err = vh.HCCombineBackInject(res, block, n, hc, T)
	if err != nil {
		t.Fatal(err)
	}
	compare(t, "hc_combine_back_inject", down(t, v, vo), down(t, c, co))
}

func xvals(x compute.Buffer) []float32 {
	return []float32{
		0.1, -0.2, 0.3, -0.4,
		0.5, -0.6, 0.7, -0.8,
		0.9, -1.0, 1.1, -1.2,
		1.3, -1.4, 1.5, -1.6,
		1.7, -1.8, 1.9, -2.0,
		2.1, -2.2, 2.3, -2.4,
	}
}

func gammaVals() []float32 {
	return []float32{0.5, 1.1, 0.9, 1.3, 0.7, 1.2, 1.4, 0.6, 1.0, 0.8, 1.5, 0.4}
}
func blockVals() []float32 {
	return []float32{0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9}
}
func injectVals() []float32 { return []float32{1.1, 0.9, 1.3, 0.7, 1.2, 0.8} }
