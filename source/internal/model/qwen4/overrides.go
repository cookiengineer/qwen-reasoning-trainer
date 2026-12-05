package qwen4

import (
	"fmt"
	"io"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
)

// RewriteGGUFSet streams a merged copy of a shard set, replacing the tensors in
// overrides. Split metadata is removed because the output is one file.
func RewriteGGUFSet(base *gguf.Set, overrides map[string]qwen38.Override, outPath string) error {
	kvs := make([]gguf.KV, 0, len(base.KVs))
	for _, kv := range base.KVs {
		switch kv.Key {
		case "split.no", "split.count", "split.tensors.count":
			continue
		}
		kvs = append(kvs, kv)
	}
	tensors := make([]gguf.StreamTensor, 0, len(base.Tensors))
	for _, ti := range base.Tensors {
		ti := ti
		if ov, ok := overrides[ti.Name]; ok {
			raw := ov.Raw
			tensors = append(tensors, gguf.StreamTensor{
				Name: ti.Name, Dims: append([]uint64(nil), ti.Dims...), Type: ov.Type, Size: int64(len(raw)),
				Write: func(w io.Writer) error { _, err := w.Write(raw); return err },
			})
			continue
		}
		size, err := ti.ByteSize()
		if err != nil {
			return err
		}
		tensors = append(tensors, gguf.StreamTensor{
			Name: ti.Name, Dims: append([]uint64(nil), ti.Dims...), Type: ti.Type, Size: size,
			Write: func(w io.Writer) error { return base.CopyTensor(ti, w) },
		})
	}
	return gguf.WriteStreamToFile(outPath, kvs, tensors)
}

// LoRA merging. Routed expert tensors are included once per layer, not once per
// expert: ablation modifies the expert views in place, so the parent 3D tensor
// is the replacement unit.
func (w *Weights) Overrides() map[string]qwen38.Override {
	out := map[string]qwen38.Override{}
	for il := range w.Layers {
		lw := &w.Layers[il]
		prefix := fmt.Sprintf("blk.%d.", il)
		if w.Cfg.IsRecurrent(il) {
			if lw.SSMOut != nil {
				out[prefix+"ssm_out.weight"] = qwen38.Override{Type: lw.SSMOut.Typ, Raw: lw.SSMOut.Raw}
			}
		} else if lw.AttnOutput != nil {
			out[prefix+"attn_output.weight"] = qwen38.Override{Type: lw.AttnOutput.Typ, Raw: lw.AttnOutput.Raw}
		}
		if lw.FfnDownShexp != nil {
			out[prefix+"ffn_down_shexp.weight"] = qwen38.Override{Type: lw.FfnDownShexp.Typ, Raw: lw.FfnDownShexp.Raw}
		}
		if lw.FfnDownExps != nil {
			out[prefix+"ffn_down_exps.weight"] = qwen38.Override{Type: lw.FfnDownExps.Typ, Raw: lw.FfnDownExps.Raw}
		}
	}
	return out
}

// OverridesWithoutExperts is Overrides for runs that leave the routed expert
// tensors untouched, so the rewrite does not need to stream 21 GB of experts.
func (w *Weights) OverridesWithoutExperts() map[string]qwen38.Override {
	out := map[string]qwen38.Override{}
	for il := range w.Layers {
		lw := &w.Layers[il]
		prefix := fmt.Sprintf("blk.%d.", il)
		if w.Cfg.IsRecurrent(il) {
			if lw.SSMOut != nil {
				out[prefix+"ssm_out.weight"] = qwen38.Override{Type: lw.SSMOut.Typ, Raw: lw.SSMOut.Raw}
			}
		} else if lw.AttnOutput != nil {
			out[prefix+"attn_output.weight"] = qwen38.Override{Type: lw.AttnOutput.Typ, Raw: lw.AttnOutput.Raw}
		}
		if lw.FfnDownShexp != nil {
			out[prefix+"ffn_down_shexp.weight"] = qwen38.Override{Type: lw.FfnDownShexp.Typ, Raw: lw.FfnDownShexp.Raw}
		}
	}
	return out
}
