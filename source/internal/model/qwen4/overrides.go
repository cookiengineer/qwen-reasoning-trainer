package qwen4

import (
	"fmt"
	"io"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
)

// OverrideFunc returns a replacement for one tensor. It is called from the
// writer's data loop, so the returned raw bytes only need to stay live until
// the writer has consumed them. This is what lets the 35B merge materialize
// one expert parent at a time instead of all of them at once.
type OverrideFunc func(name string) (qwen38.Override, bool, error)

// RewriteGGUFSet streams a merged copy of a shard set, replacing the tensors in
// overrides. Split metadata is removed because the output is one file.
func RewriteGGUFSet(base *gguf.Set, overrides map[string]qwen38.Override, outPath string) error {
	return RewriteGGUFSetFunc(base, func(name string) (qwen38.Override, bool, error) {
		ov, ok := overrides[name]
		return ov, ok, nil
	}, outPath)
}

// RewriteGGUFSetFunc is the streaming form of RewriteGGUFSet. The override
// provider is called while the tensor data is being written; merged tensors are
// never all retained at once. LoRA merges and in-place ablations preserve the
// tensor type and byte size, so the header is built from the source tensor.
func RewriteGGUFSetFunc(base *gguf.Set, override OverrideFunc, outPath string) error {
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
		size, err := ti.ByteSize()
		if err != nil {
			return err
		}
		tensors = append(tensors, gguf.StreamTensor{
			Name: ti.Name, Dims: append([]uint64(nil), ti.Dims...), Type: ti.Type, Size: size,
			Write: func(w io.Writer) error {
				ov, ok, err := override(ti.Name)
				if err != nil {
					return err
				}
				if !ok {
					return base.CopyTensor(ti, w)
				}
				if ov.Type != ti.Type {
					return fmt.Errorf("qwen4: override type for %s is %s, want %s", ti.Name, ov.Type, ti.Type)
				}
				if int64(len(ov.Raw)) != size {
					return fmt.Errorf("qwen4: override size for %s is %d, want %d", ti.Name, len(ov.Raw), size)
				}
				_, err = w.Write(ov.Raw)
				return err
			},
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
