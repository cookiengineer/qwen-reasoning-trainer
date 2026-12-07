package train

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// hostKV is a host-resident K/V prefix cache. It stores either float32 values
// or encoded Q8_0 bytes in token-major [token][nHeadKV][headDim] order, so the
// device staging buffers can be filled with a contiguous prefix or a union of
// rows without a per-token conversion.
type hostKV struct {
	typ quant.Type
	f32 []float32
	raw []byte
	cap int
}

func (h *hostKV) clear() {
	h.typ = quant.TypeF32
	h.f32 = nil
	h.raw = nil
	h.cap = 0
}

func hostKVRowBytes(hd, nKV int) int {
	return (hd * nKV / 32) * 34
}

func (h *hostKV) init(hd, nKV, capacity int, typ quant.Type) error {
	if hd <= 0 || nKV <= 0 || capacity <= 0 {
		return fmt.Errorf("train: invalid host KV shape %dx%d x %d", hd, nKV, capacity)
	}
	switch typ {
	case quant.TypeF32:
		h.typ = typ
		h.f32 = make([]float32, capacity*hd*nKV)
		h.raw = nil
	case quant.TypeQ8_0:
		if (hd*nKV)%32 != 0 {
			return fmt.Errorf("train: q8_0 host KV needs headDim*nHeadKV %% 32")
		}
		h.typ = typ
		h.f32 = nil
		h.raw = make([]byte, capacity*hostKVRowBytes(hd, nKV))
	default:
		return fmt.Errorf("train: unsupported host KV type %s", typ)
	}
	h.cap = capacity
	return nil
}

// appendFrom downloads a F32 chunk [hd,nKV,chunk] from the device and appends
// it at token prefix. Q8_0 caches encode on the host, matching the encoder used
// by the CPU backend and the checkpoint path.
func (h *hostKV) appendFrom(be compute.Backend, src compute.Buffer, hd, nKV, prefix, chunk int) error {
	row := hd * nKV
	if prefix < 0 || chunk < 0 || prefix+chunk > h.cap || len(src.Dims()) < 3 {
		return compute.ErrShape
	}
	t, err := be.Download(src)
	if err != nil {
		return err
	}
	if len(t.F32) < row*chunk {
		return compute.ErrShape
	}
	switch h.typ {
	case quant.TypeF32:
		if len(h.f32) < row*(prefix+chunk) {
			return compute.ErrShape
		}
		copy(h.f32[prefix*row:(prefix+chunk)*row], t.F32[:row*chunk])
	case quant.TypeQ8_0:
		per := hostKVRowBytes(hd, nKV)
		off := prefix * per
		enc := make([]byte, chunk*per)
		if err := quant.EncodeQ8_0KV(t.F32[:row*chunk], enc); err != nil {
			return err
		}
		if off+len(enc) > len(h.raw) {
			return compute.ErrShape
		}
		copy(h.raw[off:], enc)
	default:
		return fmt.Errorf("train: unsupported host KV type %s", h.typ)
	}
	return nil
}

// uploadPrefix uploads an F32 prefix as a temporary device buffer.
func (h *hostKV) uploadPrefix(be compute.Backend, hd, nKV, tokens int) (compute.Buffer, error) {
	row := hd * nKV
	if h.typ != quant.TypeF32 || tokens < 0 || len(h.f32) < row*tokens {
		return nil, compute.ErrShape
	}
	return be.Upload(&compute.Tensor{Dims: []int{hd, nKV, tokens}, F32: h.f32[:row*tokens]})
}

// stage uploads an F32 prefix or a set of rows into a Q8 device staging buffer.
// When abs is nil the first tokens rows are copied in order; otherwise abs
// selects the absolute token rows to gather.
func (h *hostKV) stage(kv compute.Qwen4KVBackend, dst compute.Buffer, hd, nKV, tokens int, abs []int32, scratch []byte) error {
	if h.typ != quant.TypeQ8_0 {
		return fmt.Errorf("train: host stage needs a Q8_0 cache")
	}
	per := hostKVRowBytes(hd, nKV)
	n := tokens
	if abs != nil {
		n = len(abs)
	}
	if n < 0 || len(scratch) < n*per {
		return compute.ErrShape
	}
	for s := 0; s < n; s++ {
		tok := s
		if abs != nil {
			tok = int(abs[s])
		}
		if tok < 0 || (tok+1)*per > len(h.raw) {
			return compute.ErrShape
		}
		copy(scratch[s*per:(s+1)*per], h.raw[tok*per:(tok+1)*per])
	}
	return kv.WriteKV(dst, 0, scratch[:n*per])
}

// rawPrefix returns the encoded prefix bytes for checkpointing.
func (h *hostKV) rawPrefix(hd, nKV, tokens int) []byte {
	if h.typ != quant.TypeQ8_0 || tokens < 0 {
		return nil
	}
	per := hostKVRowBytes(hd, nKV)
	if tokens*per > len(h.raw) {
		return nil
	}
	return h.raw[:tokens*per]
}
