package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
)

// DeviceHCMix is the device-resident Qwen4 hyper-connection mixer for a fixed
// [n,hc,T] shape. It is the first block of the device trainer graph: the group
// norm, low-rank mixer, sigmoid gate, stream mean, injection weights and their
// backward pass all stay on the backend.
type DeviceHCMix struct {
	be   compute.Backend
	hcbe compute.Qwen4HCBackend
	n    int
	hc   int
	t    int

	ones, gamma, down, up, inject compute.Buffer

	// Forward activations needed by Backward.
	x, xn, gateRaw, gateSig, gate3, loPre, mixed compute.Buffer
	injectOut, injSig                            compute.Buffer
}

// NewDeviceHCMix uploads the frozen HC weights and norm constants.
func NewDeviceHCMix(be compute.Backend, n, hc, T int, normW []float32, down, up, inject *qwen4.Weight) (*DeviceHCMix, error) {
	b, ok := be.(compute.Qwen4HCBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks Qwen4HCBackend")
	}
	d := &DeviceHCMix{be: be, hcbe: b, n: n, hc: hc, t: T}
	var err error
	ones := compute.NewF32(n)
	for i := range ones.F32 {
		ones.F32[i] = 1
	}
	if d.ones, err = be.Upload(ones); err != nil {
		return nil, err
	}
	if d.gamma, err = be.Upload(&compute.Tensor{Dims: []int{hc * n}, F32: append([]float32(nil), normW...)}); err != nil {
		d.Free()
		return nil, err
	}
	if d.down, err = be.UploadWeight(down.Typ, down.Raw, down.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if d.up, err = be.UploadWeight(up.Typ, up.Raw, up.Dims); err != nil {
		d.Free()
		return nil, err
	}
	if inject != nil {
		if d.inject, err = be.UploadWeight(inject.Typ, inject.Raw, inject.Dims); err != nil {
			d.Free()
			return nil, err
		}
	}
	return d, nil
}

// Free releases the persistent weight and norm buffers.
func (d *DeviceHCMix) Free() {
	if d == nil || d.be == nil {
		return
	}
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.ones)
	free(d.gamma)
	free(d.down)
	free(d.up)
	free(d.inject)
	d.release()
	d.be = nil
}

func (d *DeviceHCMix) release() {
	free := func(b compute.Buffer) {
		if b != nil {
			d.be.Free(b)
		}
	}
	free(d.x)
	free(d.xn)
	free(d.gateRaw)
	free(d.gateSig)
	free(d.loPre)
	free(d.mixed)
	free(d.injectOut)
	free(d.injSig)
	d.x, d.xn, d.gateRaw, d.gateSig, d.gate3, d.loPre = nil, nil, nil, nil, nil, nil
	d.mixed, d.injectOut, d.injSig = nil, nil, nil
}

func (d *DeviceHCMix) slice(buf compute.Buffer, dims ...int) (compute.Buffer, error) {
	return d.be.Reshape(buf, dims)
}

// Forward runs the HC mix for x [n,hc,T]. It returns mixed [n,T] and inject
// [hc,T] (nil when the mixer has no injection branch).
func (d *DeviceHCMix) Forward(x *compute.Tensor) (*compute.Tensor, *compute.Tensor, error) {
	d.release()
	if len(x.F32) != d.n*d.hc*d.t {
		return nil, nil, fmt.Errorf("train: HC input %v has %d elems, want n*hc*T=%d", x.Dims, len(x.F32), d.n*d.hc*d.t)
	}
	var err error
	if d.x, err = d.be.Upload(x); err != nil {
		return nil, nil, err
	}
	norm, err := d.be.RMSNorm(d.x, d.ones, 1e-6)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(norm)
	if d.xn, err = d.hcbe.StreamGamma(norm, d.gamma, d.n, d.hc, d.t); err != nil {
		return nil, nil, err
	}
	xf, err := d.slice(d.xn, d.n*d.hc, d.t)
	if err != nil {
		return nil, nil, err
	}
	lo, err := d.be.MatMulWeight(d.down, xf)
	if err != nil {
		return nil, nil, err
	}
	loScaled, err := d.be.Scale(lo, 1/float32(d.hc))
	d.be.Free(lo)
	if err != nil {
		return nil, nil, err
	}
	silu, err := d.be.Unary(compute.UnarySilu, loScaled)
	if err != nil {
		return nil, nil, err
	}
	d.loPre = loScaled
	gate, err := d.be.MatMulWeight(d.up, silu)
	d.be.Free(silu)
	if err != nil {
		return nil, nil, err
	}
	d.gateRaw = gate
	if d.gate3, err = d.slice(gate, d.n, d.hc, d.t); err != nil {
		return nil, nil, err
	}
	if d.gateSig, err = d.be.Unary(compute.UnarySigmoid, d.gate3); err != nil {
		return nil, nil, err
	}
	gated, err := d.be.Binary(compute.BinaryMul, d.gateSig, d.xn)
	if err != nil {
		return nil, nil, err
	}
	defer d.be.Free(gated)
	d.mixed, err = d.hcbe.MeanStreams(gated, d.n, d.hc, d.t)
	if err != nil {
		return nil, nil, err
	}
	mixed, err := d.be.Download(d.mixed)
	if err != nil {
		return nil, nil, err
	}
	if d.inject == nil {
		return mixed, nil, nil
	}
	injRaw, err := d.be.MatMulWeight(d.inject, xf)
	if err != nil {
		return nil, nil, err
	}
	injScaled, err := d.be.Scale(injRaw, 1/float32(d.hc))
	d.be.Free(injRaw)
	if err != nil {
		return nil, nil, err
	}
	if d.injSig, err = d.be.Unary(compute.UnarySigmoid, injScaled); err != nil {
		d.be.Free(injScaled)
		return nil, nil, err
	}
	d.be.Free(injScaled)
	d.injectOut, err = d.be.Scale(d.injSig, 2)
	if err != nil {
		return nil, nil, err
	}
	inj, err := d.be.Download(d.injectOut)
	if err != nil {
		return nil, nil, err
	}
	return mixed, inj, nil
}

// Backward returns the gradient for x given the mixed and injection gradients.
func (d *DeviceHCMix) Backward(dMixed, dInject *compute.Tensor) (*compute.Tensor, error) {
	if d.xn == nil {
		return nil, fmt.Errorf("train: HC backward without forward")
	}
	dmb, err := d.be.Upload(dMixed)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dmb)
	dGated, err := d.hcbe.MeanStreamsBack(dmb, d.n, d.hc, d.t)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGated)
	dGate3, err := d.be.Binary(compute.BinaryMul, dGated, d.xn)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGate3)
	dXnGate, err := d.be.Binary(compute.BinaryMul, dGated, d.gateSig)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXnGate)
	dGate, err := d.slice(dGate3, d.n*d.hc, d.t)
	if err != nil {
		return nil, err
	}
	dGatePre, err := d.be.Binary(compute.BinarySigmoidBack, d.gateSig, dGate)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dGatePre)
	dGatePreFlat, err := d.slice(dGatePre, d.n*d.hc, d.t)
	if err != nil {
		return nil, err
	}
	dLo, err := d.be.MatMulWeightTranspose(d.up, dGatePreFlat)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dLo)
	dLoPre, err := d.be.SiluBack(d.loPre, dLo)
	if err != nil {
		return nil, err
	}
	dLoScaled, err := d.be.Scale(dLoPre, 1/float32(d.hc))
	d.be.Free(dLoPre)
	if err != nil {
		return nil, err
	}
	dXfDown, err := d.be.MatMulWeightTranspose(d.down, dLoScaled)
	d.be.Free(dLoScaled)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dXfDown)
	dXnDown, err := d.slice(dXfDown, d.n, d.hc, d.t)
	if err != nil {
		return nil, err
	}
	dXn, err := d.be.Binary(compute.BinaryAdd, dXnGate, dXnDown)
	if err != nil {
		return nil, err
	}
	if dInject != nil && d.inject != nil {
		dib, err := d.be.Upload(dInject)
		if err != nil {
			return nil, err
		}
		defer d.be.Free(dib)
		// injectOut = 2*sigmoid(raw/hc); d raw = dOut * 2*s*(1-s).
		one := compute.NewF32(d.hc, d.t)
		for i := range one.F32 {
			one.F32[i] = 1
		}
		oneB, err := d.be.Upload(one)
		if err != nil {
			return nil, err
		}
		defer d.be.Free(oneB)
		oneMinus, err := d.be.Binary(compute.BinarySub, oneB, d.injSig)
		if err != nil {
			return nil, err
		}
		defer d.be.Free(oneMinus)
		deriv, err := d.be.Binary(compute.BinaryMul, d.injSig, oneMinus)
		if err != nil {
			return nil, err
		}
		dRaw, err := d.be.Binary(compute.BinaryMul, dib, deriv)
		d.be.Free(deriv)
		if err != nil {
			return nil, err
		}
		scaleRaw, err := d.be.Scale(dRaw, 2/float32(d.hc))
		d.be.Free(dRaw)
		if err != nil {
			return nil, err
		}
		dXfInj, err := d.be.MatMulWeightTranspose(d.inject, scaleRaw)
		d.be.Free(scaleRaw)
		if err != nil {
			return nil, err
		}
		dXnInj, err := d.slice(dXfInj, d.n, d.hc, d.t)
		if err != nil {
			d.be.Free(dXfInj)
			return nil, err
		}
		sum, err := d.be.Binary(compute.BinaryAdd, dXn, dXnInj)
		d.be.Free(dXfInj)
		if err != nil {
			return nil, err
		}
		d.be.Free(dXn)
		dXn = sum
	}
	defer d.be.Free(dXn)
	dNorm, err := d.hcbe.StreamGamma(dXn, d.gamma, d.n, d.hc, d.t)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dNorm)
	dX, err := d.be.RMSNormBack(d.x, d.ones, dNorm, 1e-6)
	if err != nil {
		return nil, err
	}
	defer d.be.Free(dX)
	return d.be.Download(dX)
}
