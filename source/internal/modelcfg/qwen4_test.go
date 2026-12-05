package modelcfg

import (
	"bytes"
	"testing"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

func qwen4GGUF(t *testing.T) []byte {
	t.Helper()
	boolArr := func(vals ...bool) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Value{Type: gguf.ValueTypeBool, Bool: v}
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	u64Arr := func(vals ...uint64) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Uint64Value(v)
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	u32Arr := func(vals ...uint32) gguf.Value {
		arr := make([]gguf.Value, len(vals))
		for i, v := range vals {
			arr[i] = gguf.Uint32Value(v)
		}
		return gguf.Value{Type: gguf.ValueTypeArray, Array: arr}
	}
	kvs := []gguf.KV{
		{Key: "general.architecture", Value: gguf.StringValue("qwen4exp")},
		{Key: "general.name", Value: gguf.StringValue("Qwen4-Test")},
		{Key: "qwen4exp.block_count", Value: gguf.Uint32Value(3)},
		{Key: "qwen4exp.embedding_length", Value: gguf.Uint32Value(2048)},
		{Key: "qwen4exp.feed_forward_length", Value: gguf.Uint32Value(0)},
		{Key: "qwen4exp.attention.head_count", Value: gguf.Uint32Value(16)},
		{Key: "qwen4exp.attention.head_count_kv", Value: gguf.Uint32Value(2)},
		{Key: "qwen4exp.attention.key_length", Value: gguf.Uint32Value(256)},
		{Key: "qwen4exp.attention.value_length", Value: gguf.Uint32Value(256)},
		{Key: "qwen4exp.context_length", Value: gguf.Uint32Value(1048576)},
		{Key: "qwen4exp.rope.freq_base", Value: gguf.Float32Value(10000000)},
		{Key: "qwen4exp.rope.dimension_count", Value: gguf.Uint32Value(64)},
		{Key: "qwen4exp.attention.layer_norm_rms_epsilon", Value: gguf.Float32Value(1e-6)},
		{Key: "qwen4exp.full_attention_interval", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.nextn_predict_layers", Value: gguf.Uint32Value(1)},
		{Key: "qwen4exp.ssm.conv_kernel", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.ssm.inner_size", Value: gguf.Uint32Value(4096)},
		{Key: "qwen4exp.ssm.state_size", Value: gguf.Uint32Value(128)},
		{Key: "qwen4exp.ssm.time_step_rank", Value: gguf.Uint32Value(32)},
		{Key: "qwen4exp.ssm.group_count", Value: gguf.Uint32Value(16)},
		{Key: "qwen4exp.expert_count", Value: gguf.Uint32Value(256)},
		{Key: "qwen4exp.expert_used_count", Value: gguf.Uint32Value(8)},
		{Key: "qwen4exp.expert_feed_forward_length", Value: gguf.Uint32Value(512)},
		{Key: "qwen4exp.expert_shared_feed_forward_length", Value: gguf.Uint32Value(512)},
		{Key: "qwen4exp.hyper_connection.count", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.hyper_connection.low_rank", Value: gguf.Uint32Value(256)},
		{Key: "qwen4exp.attention.indexer.head_count", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.attention.indexer.key_length", Value: gguf.Uint32Value(128)},
		{Key: "qwen4exp.attention.indexer.top_k", Value: gguf.Uint32Value(2048)},
		{Key: "qwen4exp.attention.compress_ratios", Value: u32Arr(0, 0, 4)},
		{Key: "qwen4exp.attention.recurrent_layers", Value: boolArr(true, true, false)},
		{Key: "qwen4exp.ple.layers", Value: u32Arr(1)},
		{Key: "qwen4exp.ple.ngram_size", Value: gguf.Uint32Value(3)},
		{Key: "qwen4exp.ple.heads_per_ngram", Value: gguf.Uint32Value(8)},
		{Key: "qwen4exp.ple.conv_kernel", Value: gguf.Uint32Value(4)},
		{Key: "qwen4exp.embedding_length_per_layer_input", Value: gguf.Uint32Value(128)},
		{Key: "qwen4exp.ple.eos_token_id", Value: gguf.Uint32Value(248044)},
		{Key: "qwen4exp.ple.image_token_id", Value: gguf.Uint32Value(248056)},
		{Key: "qwen4exp.ple.head_offsets", Value: u64Arr(0, 10000019)},
		{Key: "qwen4exp.ple.head_vocab_sizes", Value: u64Arr(10000019, 10000079)},
		{Key: "qwen4exp.ple.layer_multipliers", Value: u64Arr(23703573157769, 20109073645365, 8052911324071)},
		{Key: "tokenizer.ggml.tokens", Value: gguf.StringArray([]string{"a", "b"})},
	}
	tensors := []gguf.WriteTensor{
		{Name: "token_embd.weight", Dims: []uint64{256}, Type: quant.TypeF32, Data: make([]byte, 1024)},
		{Name: "per_layer_token_embd.weight", Dims: []uint64{128, 1024}, Type: quant.TypeF32, Data: make([]byte, 128*1024*4)},
	}
	buf, err := gguf.Encode(kvs, tensors)
	if err != nil {
		t.Fatal(err)
	}
	return buf
}

func TestFromGGUFQwen4(t *testing.T) {
	buf := qwen4GGUF(t)
	g, err := gguf.ReadFrom(bytes.NewReader(buf), int64(len(buf)))
	if err != nil {
		t.Fatal(err)
	}
	c, err := FromGGUF(g)
	if err != nil {
		t.Fatal(err)
	}
	if c.Arch != "qwen4exp" || c.BlockCount != 3 || c.TrunkLayers() != 2 {
		t.Fatalf("config = %+v", c)
	}
	if !c.IsMoE() || c.ExpertCount != 256 || c.ExpertUsedCount != 8 {
		t.Fatalf("moe = %+v", c)
	}
	if !c.HasHyperConnections() || c.HyperConnectionCount != 4 || c.HyperConnectionLowRank != 256 {
		t.Fatalf("hc = %+v", c)
	}
	if c.IndexerHeadCount != 4 || c.IndexerTopK != 2048 || c.IndexerKeyLength != 128 {
		t.Fatalf("indexer = %+v", c)
	}
	if !c.HasPLE() || len(c.PLELayers) != 1 || c.PLELayers[0] != 1 {
		t.Fatalf("ple layers = %v", c.PLELayers)
	}
	if len(c.PLEHeadOffsets) != 2 || len(c.PLEHeadVocabSizes) != 2 || len(c.PLELayerMultipliers) != 3 {
		t.Fatalf("ple arrays = %v %v %v", c.PLEHeadOffsets, c.PLEHeadVocabSizes, c.PLELayerMultipliers)
	}
	if c.CompressRatio(2) != 4 || c.CompressRatio(0) != 0 {
		t.Fatalf("compress ratios = %v", c.CompressRatios)
	}
	if c.IsRecurrent(2) || !c.IsRecurrent(0) {
		t.Fatalf("layer types = %v", c.LayerTypes)
	}
	rep, err := NewReport(g)
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Missing) != 0 {
		t.Fatalf("unexpected missing tensors: %v", rep.Missing)
	}
}
