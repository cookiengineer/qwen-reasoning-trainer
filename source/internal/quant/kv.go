package quant

import (
	"fmt"
	"math"
)

// Q8_0 KV cache encoding.
//
// The persistent K/V caches are encoded by the Vulkan append shaders, not by
// Quantize: the shaders round with floor(x+0.5) and derive the int8 values from
// the unrounded float32 scale while storing the scale as fp16. Host and CPU
// writers must reproduce those exact bytes, so this encoder mirrors the shader
// arithmetic instead of reusing the ggml-faithful weight encoder.

// EncodeQ8_0KV encodes src into Q8_0 blocks. len(src) must be a multiple of 32
// and len(dst) must be at least len(src)/32*34.
func EncodeQ8_0KV(src []float32, dst []byte) error {
	const qk = 32
	if len(src)%qk != 0 {
		return fmt.Errorf("quant: q8_0 KV source %d is not a multiple of %d", len(src), qk)
	}
	if need := len(src) / qk * 34; len(dst) < need {
		return fmt.Errorf("quant: q8_0 KV destination %d < %d", len(dst), need)
	}
	for i := 0; i+qk <= len(src); i += qk {
		block := src[i : i+qk]
		var amax float32
		for _, v := range block {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		d := amax / 127
		var id float32
		if d != 0 {
			id = 1 / d
		}
		out := dst[i/qk*34:]
		putHalf(out[0:2], d)
		for j := 0; j < qk; j++ {
			q := int(math.Floor(float64(block[j]*id) + 0.5))
			if q < -128 {
				q = -128
			} else if q > 127 {
				q = 127
			}
			out[2+j] = byte(int8(q))
		}
	}
	return nil
}

// DecodeQ8_0KV decodes a Q8_0 KV cache into float32. len(src) must be a
// multiple of 34 and len(dst) must be at least len(src)/34*32.
func DecodeQ8_0KV(src []byte, dst []float32) error {
	const qk = 32
	if len(src)%34 != 0 {
		return fmt.Errorf("quant: q8_0 KV source %d is not a multiple of 34", len(src))
	}
	if need := len(src) / 34 * qk; len(dst) < need {
		return fmt.Errorf("quant: q8_0 KV destination %d < %d", len(dst), need)
	}
	for i := 0; i+34 <= len(src); i += 34 {
		b := src[i : i+34]
		d := F16ToF32(uint16(b[0]) | uint16(b[1])<<8)
		out := dst[i/34*qk:]
		for j := 0; j < qk; j++ {
			out[j] = float32(int8(b[2+j])) * d
		}
	}
	return nil
}
