// Package modelcfg parses Qwen3.5 GGUF hyperparameters and produces an inspect
// report. Key names follow references/llama_cpp/src/llama-arch.cpp.
package modelcfg

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// LayerType classifies a transformer block.
type LayerType string

const (
	// LayerFullAttention is a standard causal self-attention block.
	LayerFullAttention LayerType = "full_attention"
	// LayerLinearAttention is a GatedDeltaNet (gated delta rule) block.
	LayerLinearAttention LayerType = "linear_attention"
)

// Config holds the subset of hyperparameters relevant to this project.
type Config struct {
	Arch        string
	Name        string
	TensorCount int

	BlockCount        int
	EmbeddingLength   int
	FeedForwardLength int
	HeadCount         int
	HeadCountKV       int
	KeyLength         int
	ValueLength       int
	ContextLength     int
	VocabSize         int

	RopeTheta             float64
	RopeSections          []int
	RopeDimCount          int
	RMSNormEps            float64
	FullAttentionInterval int
	NextNPredictLayers    int

	SSMConvKernel   int
	SSMInnerSize    int
	SSMStateSize    int
	SSMTimeStepRank int
	SSMGroupCount   int

	// Mixture-of-experts (qwen4exp).
	ExpertCount             int
	ExpertUsedCount         int
	ExpertFeedForwardLength int
	ExpertSharedFFLength    int
	ExpertSharedUsed        bool
	// Hyper-connections (qwen4exp): parallel residual streams.
	HyperConnectionCount   int
	HyperConnectionLowRank int
	// Qwen Sparse Attention (qwen4exp).
	IndexerHeadCount int
	IndexerKeyLength int
	IndexerTopK      int
	CompressRatios   []int
	// Per-layer n-gram embeddings (qwen4exp).
	PLELayers           []int
	PLENgramSize        int
	PLEHeadsPerNgram    int
	PLEConvKernel       int
	PLEEmbeddingLength  int
	PLEEOSTokenID       int
	PLEImageTokenID     int
	PLEHeadOffsets      []uint64
	PLEHeadVocabSizes   []uint64
	PLELayerMultipliers []uint64

	LayerTypes []LayerType
	MTPCount   int
}

// Source is the metadata/tensor view shared by a single GGUF file and a
// multi-shard Set.
type Source interface {
	Get(key string) (gguf.Value, bool)
	Uint(key string) (uint64, bool)
	Int(key string) (int64, bool)
	Float(key string) (float64, bool)
	Str(key string) (string, bool)
	Strings(key string) ([]string, bool)
	Tensor(name string) (*gguf.TensorInfo, bool)
	TensorList() []*gguf.TensorInfo
}

// FromGGUF builds a Config from an open GGUF file or shard set.
func FromGGUF(g Source) (*Config, error) {
	arch, _ := g.Str("general.architecture")
	if arch == "" {
		return nil, fmt.Errorf("modelcfg: missing general.architecture")
	}
	c := &Config{Arch: arch}
	c.Name, _ = g.Str("general.name")

	key := func(suffix string) string { return arch + "." + suffix }

	c.BlockCount = int(intMeta(g, key("block_count")))
	c.EmbeddingLength = int(intMeta(g, key("embedding_length")))
	c.FeedForwardLength = int(intMeta(g, key("feed_forward_length")))
	c.HeadCount = int(intMeta(g, key("attention.head_count")))
	c.HeadCountKV = int(intMeta(g, key("attention.head_count_kv")))
	c.KeyLength = int(intMeta(g, key("attention.key_length")))
	c.ValueLength = int(intMeta(g, key("attention.value_length")))
	c.ContextLength = int(intMeta(g, key("context_length")))
	if c.KeyLength == 0 && c.HeadCount > 0 && c.EmbeddingLength > 0 {
		c.KeyLength = c.EmbeddingLength / c.HeadCount
	}
	c.RopeTheta = floatMeta(g, key("rope.freq_base"))
	c.RopeDimCount = int(intMeta(g, key("rope.dimension_count")))
	c.RMSNormEps = floatMeta(g, key("attention.layer_norm_rms_epsilon"))
	c.FullAttentionInterval = int(intMeta(g, key("full_attention_interval")))
	if c.FullAttentionInterval == 0 {
		c.FullAttentionInterval = 4
	}
	c.NextNPredictLayers = int(intMeta(g, key("nextn_predict_layers")))
	c.SSMConvKernel = int(intMeta(g, key("ssm.conv_kernel")))
	c.SSMInnerSize = int(intMeta(g, key("ssm.inner_size")))
	c.SSMStateSize = int(intMeta(g, key("ssm.state_size")))
	c.SSMTimeStepRank = int(intMeta(g, key("ssm.time_step_rank")))
	c.SSMGroupCount = int(intMeta(g, key("ssm.group_count")))

	if arch == "qwen4exp" {
		c.ExpertCount = int(intMeta(g, key("expert_count")))
		c.ExpertUsedCount = int(intMeta(g, key("expert_used_count")))
		c.ExpertFeedForwardLength = int(intMeta(g, key("expert_feed_forward_length")))
		c.ExpertSharedFFLength = int(intMeta(g, key("expert_shared_feed_forward_length")))
		c.HyperConnectionCount = int(intMeta(g, key("hyper_connection.count")))
		c.HyperConnectionLowRank = int(intMeta(g, key("hyper_connection.low_rank")))
		c.IndexerHeadCount = int(intMeta(g, key("attention.indexer.head_count")))
		c.IndexerKeyLength = int(intMeta(g, key("attention.indexer.key_length")))
		c.IndexerTopK = int(intMeta(g, key("attention.indexer.top_k")))
		c.CompressRatios = intArray(g, key("attention.compress_ratios"))
		c.PLELayers = intArray(g, key("ple.layers"))
		c.PLENgramSize = int(intMeta(g, key("ple.ngram_size")))
		c.PLEHeadsPerNgram = int(intMeta(g, key("ple.heads_per_ngram")))
		c.PLEConvKernel = int(intMeta(g, key("ple.conv_kernel")))
		c.PLEEmbeddingLength = int(intMeta(g, key("embedding_length_per_layer_input")))
		c.PLEEOSTokenID = int(intMeta(g, key("ple.eos_token_id")))
		c.PLEImageTokenID = int(intMeta(g, key("ple.image_token_id")))
		c.PLEHeadOffsets = uint64Array(g, key("ple.head_offsets"))
		c.PLEHeadVocabSizes = uint64Array(g, key("ple.head_vocab_sizes"))
		c.PLELayerMultipliers = uint64Array(g, key("ple.layer_multipliers"))
		c.ExpertSharedUsed = c.ExpertSharedFFLength > 0
		if c.HyperConnectionCount == 0 {
			c.HyperConnectionCount = 1
		}
	}

	if secs, ok := g.Get(key("rope.dimension_sections")); ok && secs.Type == gguf.ValueTypeArray {
		for _, v := range secs.Array {
			if n, ok := v.AsInt(); ok {
				c.RopeSections = append(c.RopeSections, int(n))
			}
		}
	}

	if toks, ok := g.Strings("tokenizer.ggml.tokens"); ok {
		c.VocabSize = len(toks)
	}

	c.LayerTypes = classifyLayers(g, c)
	c.MTPCount = c.NextNPredictLayers
	return c, nil
}

// TrunkLayers returns the number of trunk (non-MTP) transformer layers. The
// GGUF block_count includes the MTP layers declared by nextn_predict_layers.
func (c *Config) TrunkLayers() int {
	if c.NextNPredictLayers > 0 && c.NextNPredictLayers < c.BlockCount {
		return c.BlockCount - c.NextNPredictLayers
	}
	return c.BlockCount
}

// IsRecurrent reports whether layer il is a linear-attention block. MTP layers
// are full-attention decoder blocks and are never recurrent.
func (c *Config) IsRecurrent(il int) bool {
	if il < 0 || il >= c.TrunkLayers() {
		return false
	}
	if il < len(c.LayerTypes) {
		return c.LayerTypes[il] == LayerLinearAttention
	}
	return (il+1)%c.FullAttentionInterval != 0
}

func classifyLayers(g Source, c *Config) []LayerType {
	types := make([]LayerType, c.BlockCount)
	// Prefer an explicit recurrent-layer array when present.
	if v, ok := g.Get(c.Arch + ".attention.recurrent_layers"); ok && v.Type == gguf.ValueTypeArray {
		for i := 0; i < c.BlockCount && i < len(v.Array); i++ {
			if v.Array[i].Bool {
				types[i] = LayerLinearAttention
			} else {
				types[i] = LayerFullAttention
			}
		}
	} else {
		for i := 0; i < c.BlockCount; i++ {
			if (i+1)%c.FullAttentionInterval == 0 {
				types[i] = LayerFullAttention
			} else {
				types[i] = LayerLinearAttention
			}
		}
	}
	// The trailing MTP layers are full-attention decoder blocks.
	for i := c.TrunkLayers(); i < c.BlockCount; i++ {
		types[i] = LayerFullAttention
	}
	return types
}

func intMeta(g Source, key string) int64 {
	if v, ok := g.Int(key); ok {
		return v
	}
	return 0
}

func intArray(g Source, key string) []int {
	v, ok := g.Get(key)
	if !ok || v.Type != gguf.ValueTypeArray {
		return nil
	}
	out := make([]int, 0, len(v.Array))
	for _, e := range v.Array {
		n, ok := e.AsInt()
		if !ok {
			continue
		}
		out = append(out, int(n))
	}
	return out
}

func uint64Array(g Source, key string) []uint64 {
	v, ok := g.Get(key)
	if !ok || v.Type != gguf.ValueTypeArray {
		return nil
	}
	out := make([]uint64, 0, len(v.Array))
	for _, e := range v.Array {
		n, ok := e.AsUint()
		if !ok {
			continue
		}
		out = append(out, n)
	}
	return out
}

// IsMoE reports whether the trunk uses a sparse mixture-of-experts FFN.
func (c *Config) IsMoE() bool { return c.ExpertCount > 0 }

// HasHyperConnections reports whether the model uses parallel hyper-connection
// residual streams.
func (c *Config) HasHyperConnections() bool { return c.HyperConnectionCount > 1 }

// HasPLE reports whether the model has per-layer n-gram embeddings.
func (c *Config) HasPLE() bool { return len(c.PLELayers) > 0 }

// CompressRatio returns the QSA compression ratio for layer il (0 = dense
// attention / no indexer).
func (c *Config) CompressRatio(il int) int {
	if il < 0 || il >= len(c.CompressRatios) {
		return 0
	}
	return c.CompressRatios[il]
}

func floatMeta(g Source, key string) float64 {
	if v, ok := g.Float(key); ok {
		return v
	}
	return 0
}

// TensorStat aggregates tensor bytes by quant type.
type TensorStat struct {
	Type  quant.Type
	Count int
	Bytes int64
}

// Report summarizes a model file.
type Report struct {
	Config      *Config
	TensorCount int
	TotalBytes  int64
	Types       []TensorStat
	Unsupported []string
	Shards      int
	Missing     []string
}

// NewReport builds an inspect report for an open GGUF file.
func NewReport(g Source) (*Report, error) {
	return newReport(g, 1)
}

// NewReportSet builds an inspect report for a multi-shard set.
func NewReportSet(s *gguf.Set) (*Report, error) {
	return newReport(s, len(s.Files))
}

func newReport(g Source, shards int) (*Report, error) {
	c, err := FromGGUF(g)
	if err != nil {
		return nil, err
	}
	r := &Report{Config: c, TensorCount: len(g.TensorList()), Shards: shards}
	if c.HasPLE() {
		if _, ok := g.Tensor("per_layer_token_embd.weight"); !ok {
			r.Missing = append(r.Missing, "per_layer_token_embd.weight (PLE n-gram table; download shard 2 or pass --ple)")
		}
	}
	byType := map[quant.Type]*TensorStat{}
	for _, t := range g.TensorList() {
		sz, err := t.ByteSize()
		if err != nil {
			return nil, fmt.Errorf("modelcfg: tensor %s: %w", t.Name, err)
		}
		r.TotalBytes += sz
		st, ok := byType[t.Type]
		if !ok {
			st = &TensorStat{Type: t.Type}
			byType[t.Type] = st
		}
		st.Count++
		st.Bytes += sz
		if !t.Type.DequantSupported() {
			r.Unsupported = append(r.Unsupported, fmt.Sprintf("%s (%s)", t.Name, t.Type))
		}
	}
	for _, st := range byType {
		r.Types = append(r.Types, *st)
	}
	sort.Slice(r.Types, func(i, j int) bool { return r.Types[i].Bytes > r.Types[j].Bytes })
	sort.Strings(r.Unsupported)
	return r, nil
}

func humanBytes(b int64) string {
	const unit = 1024.0
	f := float64(b)
	switch {
	case f >= unit*unit*unit:
		return fmt.Sprintf("%.2f GiB", f/(unit*unit*unit))
	case f >= unit*unit:
		return fmt.Sprintf("%.2f MiB", f/(unit*unit))
	case f >= unit:
		return fmt.Sprintf("%.2f KiB", f/unit)
	default:
		return fmt.Sprintf("%d B", b)
	}
}

// Format writes a human-readable report.
func (r *Report) Format(w *strings.Builder) {
	c := r.Config
	bp := func(k, v string) { fmt.Fprintf(w, "  %-26s %s\n", k+":", v) }

	fmt.Fprintf(w, "Model\n")
	bp("architecture", c.Arch)
	if c.Name != "" {
		bp("name", c.Name)
	}
	bp("block_count", fmt.Sprintf("%d", c.BlockCount))
	bp("embedding_length", fmt.Sprintf("%d", c.EmbeddingLength))
	bp("feed_forward_length", fmt.Sprintf("%d", c.FeedForwardLength))
	bp("head_count", fmt.Sprintf("%d", c.HeadCount))
	bp("head_count_kv", fmt.Sprintf("%d", c.HeadCountKV))
	bp("key_length", fmt.Sprintf("%d", c.KeyLength))
	bp("value_length", fmt.Sprintf("%d", c.ValueLength))
	bp("context_length", fmt.Sprintf("%d", c.ContextLength))
	bp("vocab_size", fmt.Sprintf("%d", c.VocabSize))
	bp("rope_theta", fmt.Sprintf("%g", c.RopeTheta))
	bp("rms_norm_eps", fmt.Sprintf("%g", c.RMSNormEps))
	bp("full_attention_interval", fmt.Sprintf("%d", c.FullAttentionInterval))
	if r.Shards > 1 {
		bp("shards", fmt.Sprintf("%d", r.Shards))
	}
	if c.IsMoE() {
		bp("expert_count", fmt.Sprintf("%d", c.ExpertCount))
		bp("expert_used_count", fmt.Sprintf("%d", c.ExpertUsedCount))
		bp("expert_feed_forward_length", fmt.Sprintf("%d", c.ExpertFeedForwardLength))
		bp("expert_shared_feed_forward_length", fmt.Sprintf("%d", c.ExpertSharedFFLength))
	}
	if c.HasHyperConnections() {
		bp("hyper_connection_count", fmt.Sprintf("%d", c.HyperConnectionCount))
		bp("hyper_connection_low_rank", fmt.Sprintf("%d", c.HyperConnectionLowRank))
	}
	if c.IndexerHeadCount > 0 {
		bp("indexer", fmt.Sprintf("%d heads x %d, top_k %d", c.IndexerHeadCount, c.IndexerKeyLength, c.IndexerTopK))
	}
	if c.HasPLE() {
		bp("ple_layers", fmt.Sprintf("%v", c.PLELayers))
		bp("ple_ngram_size", fmt.Sprintf("%d", c.PLENgramSize))
		bp("ple_heads_per_ngram", fmt.Sprintf("%d", c.PLEHeadsPerNgram))
		bp("ple_embedding_length", fmt.Sprintf("%d", c.PLEEmbeddingLength))
	}
	bp("ssm_conv_kernel", fmt.Sprintf("%d", c.SSMConvKernel))
	bp("ssm_inner_size", fmt.Sprintf("%d", c.SSMInnerSize))
	bp("ssm_state_size", fmt.Sprintf("%d", c.SSMStateSize))
	bp("ssm_time_step_rank", fmt.Sprintf("%d", c.SSMTimeStepRank))
	bp("ssm_group_count", fmt.Sprintf("%d", c.SSMGroupCount))
	if c.MTPCount > 0 {
		bp("mtp_layers", fmt.Sprintf("%d", c.MTPCount))
	}

	full, linear := 0, 0
	for i := 0; i < c.TrunkLayers(); i++ {
		switch c.LayerTypes[i] {
		case LayerFullAttention:
			full++
		case LayerLinearAttention:
			linear++
		}
	}
	bp("layer_types", fmt.Sprintf("%d full_attention, %d linear_attention (trunk)", full, linear))

	fmt.Fprintf(w, "\nTensors\n")
	bp("count", fmt.Sprintf("%d", r.TensorCount))
	bp("total_bytes", fmt.Sprintf("%s (%d)", humanBytes(r.TotalBytes), r.TotalBytes))
	for _, st := range r.Types {
		fmt.Fprintf(w, "    %-10s %5d tensors  %s\n", st.Type, st.Count, humanBytes(st.Bytes))
	}
	if len(r.Unsupported) > 0 {
		fmt.Fprintf(w, "\nUnsupported tensor types (dequant not implemented):\n")
		for _, u := range r.Unsupported {
			fmt.Fprintf(w, "    %s\n", u)
		}
	}
	if len(r.Missing) > 0 {
		fmt.Fprintf(w, "\nMissing required tensors:\n")
		for _, u := range r.Missing {
			fmt.Fprintf(w, "    %s\n", u)
		}
	}
}

// String returns the formatted report.
func (r *Report) String() string {
	var b strings.Builder
	r.Format(&b)
	return b.String()
}
