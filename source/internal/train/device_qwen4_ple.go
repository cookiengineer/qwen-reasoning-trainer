package train

import (
	"fmt"
	"math"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

type deviceGroupNorm struct {
	be          compute.Backend
	hcbe        compute.Qwen4HCBackend
	n, hc, T    int
	ones, gamma compute.Buffer
}

func newDeviceGroupNorm(be compute.Backend, n, hc, T int, gamma []float32) (*deviceGroupNorm, error) {
	hb, ok := be.(compute.Qwen4HCBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4HCBackend")
	}
	d := &deviceGroupNorm{be: be, hcbe: hb, n: n, hc: hc, T: T}
	ones := compute.NewF32(n)
	for i := range ones.F32 {
		ones.F32[i] = 1
	}
	var err error
	if d.ones, err = be.Upload(ones); err != nil {
		return nil, err
	}
	if d.gamma, err = be.Upload(&compute.Tensor{Dims: []int{hc * n}, F32: append([]float32(nil), gamma...)}); err != nil {
		be.Free(d.ones)
		return nil, err
	}
	return d, nil
}

func (d *deviceGroupNorm) Free() {
	if d == nil || d.be == nil {
		return
	}
	d.be.Free(d.ones)
	d.be.Free(d.gamma)
	d.be = nil
}

func (d *deviceGroupNorm) forward(x compute.Buffer) (compute.Buffer, error) {
	norm, err := d.be.RMSNorm(x, d.ones, 1e-6)
	if err != nil {
		return nil, err
	}
	out, err := d.hcbe.StreamGamma(norm, d.gamma, d.n, d.hc, d.T)
	d.be.Free(norm)
	return out, err
}

func (d *deviceGroupNorm) backward(x, dOut compute.Buffer) (compute.Buffer, error) {
	scaled, err := d.hcbe.StreamGamma(dOut, d.gamma, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	out, err := d.be.RMSNormBack(x, d.ones, scaled, 1e-6)
	d.be.Free(scaled)
	return out, err
}

// DevicePLE is the device-resident Qwen4 PLE layer. The n-gram table gather is
// performed on the host (only 16 rows per token); all projections, norms,
// gate, broadcast and dilated convolution stay on the backend.
type DevicePLE struct {
	be               compute.Backend
	hcbe             compute.Qwen4HCBackend
	cfg              *qwen4.Config
	n, hc, T         int
	kernel, dilation int

	// Chunked prefill state.
	chunked  bool
	prev     [2]int32
	convHist []float32
	prePrev  [2]int32
	preConv  []float32
	hist     int
	channels int

	key, value, convW      compute.Buffer
	keyGN, queryGN, convGN *deviceGroupNorm

	// forward activations
	x, keyFlat, keyNorm, q, s, gate, valueExp, gateExp, gated, convPre, convSilu compute.Buffer
}

func NewDevicePLE(be compute.Backend, cfg *qwen4.Config, lw *qwen4.LayerWeights, T int) (*DevicePLE, error) {
	hb, ok := be.(compute.Qwen4HCBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4HCBackend")
	}
	if lw.PLEKey == nil || lw.PLEValue == nil || lw.PLEConv1d == nil {
		return nil, fmt.Errorf("train: missing PLE weights")
	}
	n, hc := cfg.NEmbd, cfg.HC
	d := &DevicePLE{
		be: be, hcbe: hb, cfg: cfg, n: n, hc: hc, T: T,
		kernel: cfg.PLEConvKernel, dilation: cfg.PLENgram,
		hist: (cfg.PLEConvKernel - 1) * cfg.PLENgram, channels: n * hc,
	}
	d.prev[0], d.prev[1] = cfg.PLEEOS, cfg.PLEEOS
	d.convHist = make([]float32, d.hist*d.channels)
	var err error
	keyT, err := lw.PLEKey.Dequant()
	if err != nil {
		return nil, err
	}
	if d.key, err = be.Upload(keyT); err != nil {
		return nil, err
	}
	valT, err := lw.PLEValue.Dequant()
	if err != nil {
		d.Free()
		return nil, err
	}
	if d.value, err = be.Upload(valT); err != nil {
		d.Free()
		return nil, err
	}
	if d.convW, err = be.Upload(lw.PLEConv1d); err != nil {
		d.Free()
		return nil, err
	}
	if d.keyGN, err = newDeviceGroupNorm(be, n, hc, T, lw.PLENormKey); err != nil {
		d.Free()
		return nil, err
	}
	if d.queryGN, err = newDeviceGroupNorm(be, n, hc, T, lw.PLENormQry); err != nil {
		d.Free()
		return nil, err
	}
	if d.convGN, err = newDeviceGroupNorm(be, n, hc, T, lw.PLENormConv); err != nil {
		d.Free()
		return nil, err
	}
	return d, nil
}

func (d *DevicePLE) Free() {
	if d == nil || d.be == nil {
		return
	}
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.key)
	free(d.value)
	free(d.convW)
	if d.keyGN != nil {
		d.keyGN.Free()
	}
	if d.queryGN != nil {
		d.queryGN.Free()
	}
	if d.convGN != nil {
		d.convGN.Free()
	}
	d.release()
	d.be = nil
}

func (d *DevicePLE) release() {
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.x)
	free(d.keyFlat)
	free(d.keyNorm)
	free(d.q)
	free(d.s)
	free(d.gate)
	free(d.valueExp)
	free(d.gateExp)
	free(d.gated)
	free(d.convPre)
	free(d.convSilu)
	d.x, d.keyFlat, d.keyNorm, d.q, d.s, d.gate = nil, nil, nil, nil, nil, nil
	d.valueExp, d.gateExp, d.gated, d.convPre, d.convSilu = nil, nil, nil, nil, nil
}

func (d *DevicePLE) reshape(b compute.Buffer, dims ...int) (compute.Buffer, error) {
	return d.be.Reshape(b, dims)
}

// SetChunked enables PLE n-gram/conv history for chunked prefill.
func (d *DevicePLE) SetChunked(on bool) { d.chunked = on }

// ResetChunk clears the n-gram history and the dilated-conv history.
func (d *DevicePLE) ResetChunk() {
	for i := range d.convHist {
		d.convHist[i] = 0
	}
	d.prev[0], d.prev[1] = d.cfg.PLEEOS, d.cfg.PLEEOS
}

// SnapshotState saves the host-side n-gram/conv history for a chunk replay.
func (d *DevicePLE) SnapshotState() {
	d.prePrev = d.prev
	if len(d.preConv) != len(d.convHist) {
		d.preConv = make([]float32, len(d.convHist))
	}
	copy(d.preConv, d.convHist)
}

// RestoreState puts the chunk-start history back before a replay forward.
func (d *DevicePLE) RestoreState() {
	d.prev = d.prePrev
	copy(d.convHist, d.preConv)
}

func (d *DevicePLE) indices(tokens []int32) ([]int32, error) {
	if !d.chunked {
		return qwen4.PLEIndices(d.cfg, tokens)
	}
	ids, prev, err := qwen4.PLEIndicesFrom(d.cfg, tokens, d.prev[:])
	if err != nil {
		return nil, err
	}
	copy(d.prev[:], prev)
	return ids, nil
}

// dilatedConvChunked prepends the saved history, runs the dilated conv, keeps
// only the current chunk's columns, and advances the history.
func (d *DevicePLE) dilatedConvChunked(flat compute.Buffer) (compute.Buffer, error) {
	t, err := d.be.Download(flat)
	if err != nil {
		return nil, err
	}
	total := d.hist + d.T
	full := make([]float32, total*d.channels)
	copy(full[:d.hist*d.channels], d.convHist)
	copy(full[d.hist*d.channels:], t.F32)
	fb, err := d.be.Upload(&compute.Tensor{Dims: []int{d.channels, total}, F32: full})
	if err != nil {
		return nil, err
	}
	conv, err := d.hcbe.DilatedConv(fb, d.convW, d.kernel, d.dilation, d.channels, total)
	d.be.Free(fb)
	if err != nil {
		return nil, err
	}
	out, err := d.be.Download(conv)
	d.be.Free(conv)
	if err != nil {
		return nil, err
	}
	tail := append([]float32(nil), out.F32[d.hist*d.channels:]...)
	pre, err := d.be.Upload(&compute.Tensor{Dims: []int{d.channels, d.T}, F32: tail})
	if err != nil {
		return nil, err
	}
	copy(d.convHist, full[len(full)-d.hist*d.channels:])
	return pre, nil
}

func (d *DevicePLE) dilatedConvBackChunked(dOut compute.Buffer) (compute.Buffer, error) {
	g, err := d.be.Download(dOut)
	if err != nil {
		return nil, err
	}
	total := d.hist + d.T
	full := make([]float32, total*d.channels)
	copy(full[d.hist*d.channels:], g.F32)
	fb, err := d.be.Upload(&compute.Tensor{Dims: []int{d.channels, total}, F32: full})
	if err != nil {
		return nil, err
	}
	gin, err := d.hcbe.DilatedConvBack(fb, d.convW, d.kernel, d.dilation, d.channels, total)
	d.be.Free(fb)
	if err != nil {
		return nil, err
	}
	out, err := d.be.Download(gin)
	d.be.Free(gin)
	if err != nil {
		return nil, err
	}
	tail := append([]float32(nil), out.F32[d.hist*d.channels:]...)
	return d.be.Upload(&compute.Tensor{Dims: []int{d.channels, d.T}, F32: tail})
}

// Forward runs the PLE for x [n,hc,T] and the host-gathered table rows
// emb [n,T]. It returns the updated streams and keeps the context for Backward.
func (d *DevicePLE) Forward(x, emb *compute.Tensor) (*compute.Tensor, error) {
	d.release()
	if len(x.F32) != d.n*d.hc*d.T || len(emb.F32) != d.n*d.T {
		return nil, compute.ErrShape
	}
	var err error
	if d.x, err = d.be.Upload(x); err != nil {
		return nil, err
	}
	eb, err := d.be.Upload(emb)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(eb)
	if d.keyFlat, err = d.be.MatMul(d.key, eb); err != nil {
		return nil, err
	}
	key3, err := d.reshape(d.keyFlat, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	if d.keyNorm, err = d.keyGN.forward(key3); err != nil {
		return nil, err
	}
	value, err := d.be.MatMul(d.value, eb)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(value)
	if d.q, err = d.queryGN.forward(d.x); err != nil {
		return nil, err
	}
	dot, err := d.hcbe.DotStreams(d.keyNorm, d.q, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dot)
	if d.s, err = d.be.Scale(dot, 1/float32(math.Sqrt(float64(d.n)))); err != nil {
		return nil, err
	}
	ss, err := d.hcbe.SignedSqrt(d.s)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(ss)
	if d.gate, err = d.be.Unary(compute.UnarySigmoid, ss); err != nil {
		return nil, err
	}
	if d.valueExp, err = d.hcbe.ExpandStreams(value, d.n, d.hc, d.T); err != nil {
		return nil, err
	}
	if d.gateExp, err = d.hcbe.ReplicateFeatures(d.gate, d.n, d.hc, d.T); err != nil {
		return nil, err
	}
	if d.gated, err = d.be.Binary(compute.BinaryMul, d.valueExp, d.gateExp); err != nil {
		return nil, err
	}
	normed, err := d.convGN.forward(d.gated)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(normed)
	flat, err := d.reshape(normed, d.n*d.hc, d.T)
	if err != nil {
		return nil, err
	}
	if d.chunked {
		d.convPre, err = d.dilatedConvChunked(flat)
	} else {
		d.convPre, err = d.hcbe.DilatedConv(flat, d.convW, d.kernel, d.dilation, d.n*d.hc, d.T)
	}
	if err != nil {
		return nil, err
	}
	if d.convSilu, err = d.be.Unary(compute.UnarySilu, d.convPre); err != nil {
		return nil, err
	}
	conv3, err := d.reshape(d.convSilu, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	sum, err := d.be.Binary(compute.BinaryAdd, d.gated, conv3)
	if err != nil {
		return nil, err
	}
	out, err := d.be.Binary(compute.BinaryAdd, d.x, sum)
	d.be.Free(sum)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(out)
	return d.be.Download(out)
}

// Backward returns dX for the PLE layer.
func (d *DevicePLE) Backward(dOut *compute.Tensor) (*compute.Tensor, error) {
	if d.x == nil {
		return nil, fmt.Errorf("train: PLE backward without forward")
	}
	db, err := d.be.Upload(dOut)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(db)
	dConvSilu, err := d.reshape(db, d.n*d.hc, d.T)
	if err != nil {
		return nil, err
	}
	dConvPre, err := d.be.SiluBack(d.convPre, dConvSilu)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dConvPre)
	var dFlat compute.Buffer
	if d.chunked {
		dFlat, err = d.dilatedConvBackChunked(dConvPre)
	} else {
		dFlat, err = d.hcbe.DilatedConvBack(dConvPre, d.convW, d.kernel, d.dilation, d.n*d.hc, d.T)
	}
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dFlat)
	dNormed, err := d.reshape(dFlat, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	dGatedNorm, err := d.convGN.backward(d.gated, dNormed)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGatedNorm)
	dGated, err := d.be.Binary(compute.BinaryAdd, db, dGatedNorm)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGated)
	dValueExp, err := d.be.Binary(compute.BinaryMul, dGated, d.gateExp)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dValueExp)
	dGateExp, err := d.be.Binary(compute.BinaryMul, dGated, d.valueExp)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGateExp)
	dGate, err := d.hcbe.ReplicateFeaturesBack(dGateExp, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGate)
	dGatePre, err := d.be.Binary(compute.BinarySigmoidBack, d.gate, dGate)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGatePre)
	dS, err := d.hcbe.SignedSqrtBack(d.s, dGatePre)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dS)
	dDot, err := d.be.Scale(dS, 1/float32(math.Sqrt(float64(d.n))))
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dDot)
	dQ, err := d.hcbe.DotStreamsBackB(dDot, d.keyNorm, d.n, d.hc, d.T)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dQ)
	dXq, err := d.queryGN.backward(d.x, dQ)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXq)
	dX, err := d.be.Binary(compute.BinaryAdd, db, dXq)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dX)
	return d.be.Download(dX)
}
