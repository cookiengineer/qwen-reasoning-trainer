package qwen4

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

// Weight is the shared quantized tensor type.
type Weight = qwen38.Weight

// LayerWeights holds one Qwen4 decoder block. Large matrices stay quantized;
// norms and biases are float32.
type LayerWeights struct {
	// Hyper-connection mixer before the token mixer and before the MoE.
	HCAttnNorm   []float32
	HCAttnDown   *Weight
	HCAttnUp     *Weight
	HCAttnInject *Weight
	HCFfnNorm    []float32
	HCFfnDown    *Weight
	HCFfnUp      *Weight
	HCFfnInject  *Weight

	// Full attention (QSA) layers.
	AttnQ      *Weight
	AttnK      *Weight
	AttnV      *Weight
	AttnOutput *Weight
	AttnQNorm  []float32
	AttnKNorm  []float32

	// QSA indexer.
	IndexerQProj *Weight
	IndexerKProj *Weight
	IndexerQNorm []float32
	IndexerKNorm []float32

	// GatedDeltaNet layers.
	AttnQKVGate  *Weight // [n_embd, qkv | z]
	SSMOut       *Weight
	SSMBetaAlpha *Weight // [n_embd, beta | alpha]
	SSMConv1d    *compute.Tensor
	SSMNorm      []float32
	SSMA         []float32
	SSMDt        []float32

	// Sparse MoE.
	FfnGateInp      *Weight // [n_embd, n_expert]
	FfnGateInpShexp *Weight // [n_embd]
	FfnGateShexp    *Weight
	FfnUpShexp      *Weight
	FfnDownShexp    *Weight
	FfnGateExps     *Weight // [n_embd, n_ff_exp, n_expert]
	FfnUpExps       *Weight
	FfnDownExps     *Weight // [n_ff_exp, n_embd, n_expert]
	// Stable per-expert views used by the forward pass. The pointers are the
	// device weight-cache keys, so they must not be recreated per token.
	FfnGateExpsV []*Weight
	FfnUpExpsV   []*Weight
	FfnDownExpsV []*Weight

	// PLE layer.
	PLEKey      *Weight
	PLEValue    *Weight
	PLENormKey  []float32
	PLENormQry  []float32
	PLENormConv []float32
	PLEConv1d   *compute.Tensor
}

// Weights holds all Qwen4 trunk parameters.
type Weights struct {
	Cfg       *Config
	TokenEmbd *Weight

	// Final hyper-connection mixer (there is no output_norm).
	OutputHCNorm []float32
	OutputHCDown *Weight
	OutputHCUp   *Weight
	Output       *Weight

	// PLETable is the huge per-layer n-gram embedding table. It is loaded as a
	// quantized Weight and gathered row-wise; it is never dequantized whole.
	PLETable *Weight

	Layers []LayerWeights

	// MTP (next-token prediction) block. The block itself reuses the decoder
	// layout; the nextn tensors fuse the token embedding and trunk hidden state
	// before it and run the final hyper-connection mixer after it.
	MTP           *LayerWeights
	MTPEnorm      []float32
	MTPHnorm      []float32
	MTPEhProj     *Weight
	MTPHCHeadNorm []float32
	MTPHCHeadDown *Weight
	MTPHCHeadUp   *Weight
}

func loadVector(g gguf.TensorSource, name string) ([]float32, error) {
	w, err := qwen38.LoadWeight(g, name)
	if err != nil {
		return nil, err
	}
	return w.Vector()
}

func loadConv(g gguf.TensorSource, name string, dims []int) (*compute.Tensor, error) {
	w, err := qwen38.LoadWeight(g, name)
	if err != nil {
		return nil, err
	}
	f32, err := w.Vector()
	if err != nil {
		return nil, err
	}
	return &compute.Tensor{Dims: dims, Type: 0, F32: f32}, nil
}

func loadWeight(g gguf.TensorSource, name string) (*Weight, error) {
	return qwen38.LoadWeight(g, name)
}

// LoadFromGGUF loads the Qwen4 trunk. The PLE table must be present in g
// (normally by opening the model as a shard Set).
func LoadFromGGUF(g gguf.TensorSource, mc *modelcfg.Config) (*Weights, error) {
	if mc.Arch != "qwen4exp" {
		return nil, fmt.Errorf("qwen4: architecture %q is not qwen4exp", mc.Arch)
	}
	cfg, err := FromModelcfg(mc)
	if err != nil {
		return nil, err
	}
	w := &Weights{Cfg: cfg}

	if w.TokenEmbd, err = loadWeight(g, "token_embd.weight"); err != nil {
		return nil, err
	}
	if w.OutputHCNorm, err = loadVector(g, "output_hc_norm.weight"); err != nil {
		return nil, err
	}
	if w.OutputHCDown, err = loadWeight(g, "output_hc_down.weight"); err != nil {
		return nil, err
	}
	if w.OutputHCUp, err = loadWeight(g, "output_hc_up.weight"); err != nil {
		return nil, err
	}
	if w.Output, err = loadWeight(g, "output.weight"); err != nil {
		return nil, err
	}

	if cfg.HasPLE() {
		if w.PLETable, err = loadWeight(g, "per_layer_token_embd.weight"); err != nil {
			return nil, fmt.Errorf("qwen4: PLE table: %w (download shard 2 or pass --ple)", err)
		}
	}

	w.Layers = make([]LayerWeights, cfg.NLayer)
	for il := 0; il < cfg.NLayer; il++ {
		lw := &w.Layers[il]
		prefix := fmt.Sprintf("blk.%d.", il)
		vec := func(dst *[]float32, suffix string) error {
			v, err := loadVector(g, prefix+suffix)
			if err != nil {
				return err
			}
			*dst = v
			return nil
		}
		wgt := func(dst **Weight, suffix string) error {
			v, err := loadWeight(g, prefix+suffix)
			if err != nil {
				return err
			}
			*dst = v
			return nil
		}
		if err := vec(&lw.HCAttnNorm, "hc_attn_norm.weight"); err != nil {
			return nil, err
		}
		if err := vec(&lw.HCFfnNorm, "hc_ffn_norm.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.HCAttnUp, "hc_attn_up.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.HCFfnUp, "hc_ffn_up.weight"); err != nil {
			return nil, err
		}
		di, err := loadWeight(g, prefix+"hc_attn_down_inject.weight")
		if err != nil {
			return nil, err
		}
		if lw.HCAttnDown, err = di.RowRange(0, cfg.HCLowRank); err != nil {
			return nil, err
		}
		if lw.HCAttnInject, err = di.RowRange(cfg.HCLowRank, cfg.HC); err != nil {
			return nil, err
		}
		fi, err := loadWeight(g, prefix+"hc_ffn_down_inject.weight")
		if err != nil {
			return nil, err
		}
		if lw.HCFfnDown, err = fi.RowRange(0, cfg.HCLowRank); err != nil {
			return nil, err
		}
		if lw.HCFfnInject, err = fi.RowRange(cfg.HCLowRank, cfg.HC); err != nil {
			return nil, err
		}

		if cfg.IsRecurrent(il) {
			if err := wgt(&lw.AttnQKVGate, "attn_qkv_gate.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.SSMOut, "ssm_out.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.SSMBetaAlpha, "ssm_beta_alpha.weight"); err != nil {
				return nil, err
			}
			if lw.SSMConv1d, err = loadConv(g, prefix+"ssm_conv1d.weight", []int{cfg.DConv, cfg.ConvDim()}); err != nil {
				return nil, err
			}
			if err := vec(&lw.SSMNorm, "ssm_norm.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.SSMA, "ssm_a"); err != nil {
				return nil, err
			}
			if err := vec(&lw.SSMDt, "ssm_dt.bias"); err != nil {
				return nil, err
			}
		} else {
			if err := wgt(&lw.AttnQ, "attn_q.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.AttnK, "attn_k.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.AttnV, "attn_v.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.AttnOutput, "attn_output.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.AttnQNorm, "attn_q_norm.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.AttnKNorm, "attn_k_norm.weight"); err != nil {
				return nil, err
			}
			if cfg.Indexed(il) {
				if err := wgt(&lw.IndexerQProj, "indexer.q_proj.weight"); err != nil {
					return nil, err
				}
				if err := wgt(&lw.IndexerKProj, "indexer.k_proj.weight"); err != nil {
					return nil, err
				}
				if err := vec(&lw.IndexerQNorm, "indexer.q_norm.weight"); err != nil {
					return nil, err
				}
				if err := vec(&lw.IndexerKNorm, "indexer.k_norm.weight"); err != nil {
					return nil, err
				}
			}
		}

		if err := wgt(&lw.FfnGateInp, "ffn_gate_inp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateInpShexp, "ffn_gate_inp_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateShexp, "ffn_gate_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnUpShexp, "ffn_up_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnDownShexp, "ffn_down_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateExps, "ffn_gate_exps.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnUpExps, "ffn_up_exps.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnDownExps, "ffn_down_exps.weight"); err != nil {
			return nil, err
		}
		if lw.FfnGateExps != nil {
			n := lw.FfnGateExps.ExpertCount()
			lw.FfnGateExpsV = make([]*Weight, n)
			lw.FfnUpExpsV = make([]*Weight, n)
			lw.FfnDownExpsV = make([]*Weight, n)
			for e := 0; e < n; e++ {
				if lw.FfnGateExpsV[e], err = lw.FfnGateExps.Expert(e); err != nil {
					return nil, err
				}
				if lw.FfnUpExpsV[e], err = lw.FfnUpExps.Expert(e); err != nil {
					return nil, err
				}
				if lw.FfnDownExpsV[e], err = lw.FfnDownExps.Expert(e); err != nil {
					return nil, err
				}
			}
		}

		if cfg.HasPLE() && il == cfg.PLELayer {
			if err := wgt(&lw.PLEKey, "ple_key.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.PLEValue, "ple_value.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.PLENormKey, "ple_norm_key.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.PLENormQry, "ple_norm_query.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.PLENormConv, "ple_norm_conv.weight"); err != nil {
				return nil, err
			}
			if lw.PLEConv1d, err = loadConv(g, prefix+"ple_conv1d.weight", []int{cfg.PLEConvKernel, cfg.HCWidth()}); err != nil {
				return nil, err
			}
		}
	}
	if cfg.MTPCount > 0 {
		il := cfg.MTPLayer
		lw := &LayerWeights{}
		prefix := fmt.Sprintf("blk.%d.", il)
		vec := func(dst *[]float32, suffix string) error {
			v, err := loadVector(g, prefix+suffix)
			if err != nil {
				return err
			}
			*dst = v
			return nil
		}
		wgt := func(dst **Weight, suffix string) error {
			v, err := loadWeight(g, prefix+suffix)
			if err != nil {
				return err
			}
			*dst = v
			return nil
		}
		if err := vec(&lw.HCAttnNorm, "hc_attn_norm.weight"); err != nil {
			return nil, err
		}
		if err := vec(&lw.HCFfnNorm, "hc_ffn_norm.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.HCAttnUp, "hc_attn_up.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.HCFfnUp, "hc_ffn_up.weight"); err != nil {
			return nil, err
		}
		di, err := loadWeight(g, prefix+"hc_attn_down_inject.weight")
		if err != nil {
			return nil, err
		}
		if lw.HCAttnDown, err = di.RowRange(0, cfg.HCLowRank); err != nil {
			return nil, err
		}
		if lw.HCAttnInject, err = di.RowRange(cfg.HCLowRank, cfg.HC); err != nil {
			return nil, err
		}
		fi, err := loadWeight(g, prefix+"hc_ffn_down_inject.weight")
		if err != nil {
			return nil, err
		}
		if lw.HCFfnDown, err = fi.RowRange(0, cfg.HCLowRank); err != nil {
			return nil, err
		}
		if lw.HCFfnInject, err = fi.RowRange(cfg.HCLowRank, cfg.HC); err != nil {
			return nil, err
		}
		if err := wgt(&lw.AttnQ, "attn_q.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.AttnK, "attn_k.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.AttnV, "attn_v.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.AttnOutput, "attn_output.weight"); err != nil {
			return nil, err
		}
		if err := vec(&lw.AttnQNorm, "attn_q_norm.weight"); err != nil {
			return nil, err
		}
		if err := vec(&lw.AttnKNorm, "attn_k_norm.weight"); err != nil {
			return nil, err
		}
		if cfg.Indexed(il) {
			if err := wgt(&lw.IndexerQProj, "indexer.q_proj.weight"); err != nil {
				return nil, err
			}
			if err := wgt(&lw.IndexerKProj, "indexer.k_proj.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.IndexerQNorm, "indexer.q_norm.weight"); err != nil {
				return nil, err
			}
			if err := vec(&lw.IndexerKNorm, "indexer.k_norm.weight"); err != nil {
				return nil, err
			}
		}
		if err := wgt(&lw.FfnGateInp, "ffn_gate_inp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateInpShexp, "ffn_gate_inp_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateShexp, "ffn_gate_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnUpShexp, "ffn_up_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnDownShexp, "ffn_down_shexp.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnGateExps, "ffn_gate_exps.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnUpExps, "ffn_up_exps.weight"); err != nil {
			return nil, err
		}
		if err := wgt(&lw.FfnDownExps, "ffn_down_exps.weight"); err != nil {
			return nil, err
		}
		nExp := lw.FfnGateExps.ExpertCount()
		lw.FfnGateExpsV = make([]*Weight, nExp)
		lw.FfnUpExpsV = make([]*Weight, nExp)
		lw.FfnDownExpsV = make([]*Weight, nExp)
		for e := 0; e < nExp; e++ {
			if lw.FfnGateExpsV[e], err = lw.FfnGateExps.Expert(e); err != nil {
				return nil, err
			}
			if lw.FfnUpExpsV[e], err = lw.FfnUpExps.Expert(e); err != nil {
				return nil, err
			}
			if lw.FfnDownExpsV[e], err = lw.FfnDownExps.Expert(e); err != nil {
				return nil, err
			}
		}
		if w.MTPEnorm, err = loadVector(g, prefix+"nextn.enorm.weight"); err != nil {
			return nil, err
		}
		if w.MTPHnorm, err = loadVector(g, prefix+"nextn.hnorm.weight"); err != nil {
			return nil, err
		}
		if w.MTPEhProj, err = loadWeight(g, prefix+"nextn.eh_proj.weight"); err != nil {
			return nil, err
		}
		if w.MTPHCHeadNorm, err = loadVector(g, prefix+"nextn.hc_head_norm.weight"); err != nil {
			return nil, err
		}
		if w.MTPHCHeadDown, err = loadWeight(g, prefix+"nextn.hc_head_down.weight"); err != nil {
			return nil, err
		}
		if w.MTPHCHeadUp, err = loadWeight(g, prefix+"nextn.hc_head_up.weight"); err != nil {
			return nil, err
		}
		w.MTP = lw
	}

	return w, nil
}

// PLETableGather gathers the PLE rows for ids and returns a [ple_head_dim,
// len(ids)] float32 tensor. ids are token-major (token, head) indices.
func (w *Weights) PLETableGather(ids []int32) (*compute.Tensor, error) {
	if w.PLETable == nil {
		return nil, fmt.Errorf("qwen4: PLE table is not loaded")
	}
	return w.PLETable.GetRows(ids)
}

// FreeRawExceptEmbeddings releases the host byte slices of every decoder block
// but keeps the token embedding and PLE table, which the device trainer still
// gathers on the host.
func (w *Weights) FreeRawExceptEmbeddings() {
	if w == nil {
		return
	}
	nilW := func(x **Weight) {
		if *x != nil {
			(*x).Raw = nil
		}
	}
	for i := range w.Layers {
		lw := &w.Layers[i]
		for _, x := range []**Weight{
			&lw.HCAttnDown, &lw.HCAttnUp, &lw.HCAttnInject,
			&lw.HCFfnDown, &lw.HCFfnUp, &lw.HCFfnInject,
			&lw.AttnQ, &lw.AttnK, &lw.AttnV, &lw.AttnOutput,
			&lw.IndexerQProj, &lw.IndexerKProj,
			&lw.AttnQKVGate, &lw.SSMOut, &lw.SSMBetaAlpha,
			&lw.FfnGateInp, &lw.FfnGateInpShexp,
			&lw.FfnGateShexp, &lw.FfnUpShexp, &lw.FfnDownShexp,
			&lw.FfnGateExps, &lw.FfnUpExps, &lw.FfnDownExps,
			&lw.PLEKey, &lw.PLEValue,
		} {
			nilW(x)
		}
		for _, x := range lw.FfnGateExpsV {
			nilW(&x)
		}
		for _, x := range lw.FfnUpExpsV {
			nilW(&x)
		}
		for _, x := range lw.FfnDownExpsV {
			nilW(&x)
		}
	}
	nilW(&w.Output)
	nilW(&w.OutputHCDown)
	nilW(&w.OutputHCUp)
	nilW(&w.MTPEhProj)
	nilW(&w.MTPHCHeadDown)
	nilW(&w.MTPHCHeadUp)
	if w.MTP != nil {
		lw := w.MTP
		for _, x := range []**Weight{
			&lw.HCAttnDown, &lw.HCAttnUp, &lw.HCAttnInject,
			&lw.HCFfnDown, &lw.HCFfnUp, &lw.HCFfnInject,
			&lw.AttnQ, &lw.AttnK, &lw.AttnV, &lw.AttnOutput,
			&lw.IndexerQProj, &lw.IndexerKProj,
			&lw.FfnGateInp, &lw.FfnGateInpShexp,
			&lw.FfnGateShexp, &lw.FfnUpShexp, &lw.FfnDownShexp,
			&lw.FfnGateExps, &lw.FfnUpExps, &lw.FfnDownExps,
		} {
			nilW(x)
		}
		for _, x := range lw.FfnGateExpsV {
			nilW(&x)
		}
		for _, x := range lw.FfnUpExpsV {
			nilW(&x)
		}
		for _, x := range lw.FfnDownExpsV {
			nilW(&x)
		}
	}
}

// FreeRaw releases the host byte slices held by all weights. The device model
// must already own its copies; callers that still need to merge must reload or
// keep the source GGUF.
func (w *Weights) FreeRaw() {
	if w == nil {
		return
	}
	w.TokenEmbd = nil
	w.Output = nil
	w.PLETable = nil
	w.OutputHCDown = nil
	w.OutputHCUp = nil
	w.MTPEhProj = nil
	w.MTPHCHeadDown = nil
	w.MTPHCHeadUp = nil
	w.MTP = nil
	w.Layers = nil
}
