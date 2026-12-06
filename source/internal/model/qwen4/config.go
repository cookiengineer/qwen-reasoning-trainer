// Package qwen4 implements the Qwen4-35B-A3B (qwen4exp) hybrid MoE
// transformer forward pass.
//
// Qwen4 differs substantially from Qwen3.8: the residual stream has four
// hyper-connection streams, the FFN is a 256-expert sparse MoE with one shared
// expert, block 1 carries a 20.5B-value n-gram embedding table (PLE), and the
// full-attention layers use Qwen Sparse Attention (QSA) with a compressed-key
// indexer.
package qwen4

import (
	"fmt"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
)

// Config holds the derived dimensions used by the forward pass.
type Config struct {
	NEmbd    int
	NHead    int
	NHeadKV  int
	HeadDim  int
	NRot     int
	NLayer   int
	MTPCount int
	MTPLayer int
	NVocab   int

	RopeTheta float64
	RmsEps    float32

	// GatedDeltaNet.
	DConv      int
	DState     int
	DInner     int
	DtRank     int
	GroupCount int

	// Sparse MoE.
	NExperts     int
	NExpertsUsed int
	NFfExp       int
	NFfShexp     int
	NormTopKProb bool

	// Hyper-connections.
	HC        int
	HCLowRank int

	// Qwen Sparse Attention.
	IndexerNHead int
	IndexerDim   int
	IndexerTopK  int
	Compress     []int

	// Per-layer n-gram embeddings.
	PLELayer          int
	PLENgram          int
	PLEHeadsPerNgram  int
	PLEHeadDim        int
	PLEConvKernel     int
	PLEEOS            int32
	PLEImage          int32
	PLEHeadOffsets    []uint64
	PLEHeadVocabSizes []uint64
	PLEMultipliers    []uint64

	LayerTypes []modelcfg.LayerType
}

// TotalLayers returns the trunk plus trailing MTP blocks.
func (c *Config) TotalLayers() int { return c.NLayer + c.MTPCount }

// FromModelcfg derives the Qwen4 forward configuration.
func FromModelcfg(mc *modelcfg.Config) (*Config, error) {
	c := &Config{
		NEmbd:             mc.EmbeddingLength,
		NHead:             mc.HeadCount,
		NHeadKV:           mc.HeadCountKV,
		HeadDim:           mc.KeyLength,
		NRot:              mc.RopeDimCount,
		NLayer:            mc.TrunkLayers(),
		MTPCount:          mc.MTPCount,
		MTPLayer:          mc.TrunkLayers(),
		NVocab:            mc.VocabSize,
		RopeTheta:         mc.RopeTheta,
		RmsEps:            float32(mc.RMSNormEps),
		DConv:             mc.SSMConvKernel,
		DState:            mc.SSMStateSize,
		DInner:            mc.SSMInnerSize,
		DtRank:            mc.SSMTimeStepRank,
		GroupCount:        mc.SSMGroupCount,
		NExperts:          mc.ExpertCount,
		NExpertsUsed:      mc.ExpertUsedCount,
		NFfExp:            mc.ExpertFeedForwardLength,
		NFfShexp:          mc.ExpertSharedFFLength,
		NormTopKProb:      true,
		HC:                mc.HyperConnectionCount,
		HCLowRank:         mc.HyperConnectionLowRank,
		IndexerNHead:      mc.IndexerHeadCount,
		IndexerDim:        mc.IndexerKeyLength,
		IndexerTopK:       mc.IndexerTopK,
		Compress:          append([]int(nil), mc.CompressRatios...),
		PLELayer:          -1,
		PLENgram:          mc.PLENgramSize,
		PLEHeadsPerNgram:  mc.PLEHeadsPerNgram,
		PLEHeadDim:        mc.PLEEmbeddingLength,
		PLEConvKernel:     mc.PLEConvKernel,
		PLEEOS:            int32(mc.PLEEOSTokenID),
		PLEImage:          int32(mc.PLEImageTokenID),
		PLEHeadOffsets:    append([]uint64(nil), mc.PLEHeadOffsets...),
		PLEHeadVocabSizes: append([]uint64(nil), mc.PLEHeadVocabSizes...),
		PLEMultipliers:    append([]uint64(nil), mc.PLELayerMultipliers...),
		LayerTypes:        append([]modelcfg.LayerType(nil), mc.LayerTypes...),
	}
	if len(mc.PLELayers) > 0 {
		c.PLELayer = mc.PLELayers[0]
	}
	if c.HeadDim == 0 && c.NHead > 0 {
		c.HeadDim = c.NEmbd / c.NHead
	}
	if c.NRot == 0 {
		c.NRot = c.HeadDim
	}
	if c.HC <= 1 {
		return nil, fmt.Errorf("qwen4: hyper_connection.count must be > 1, got %d", c.HC)
	}
	if c.NEmbd == 0 || c.NLayer == 0 {
		return nil, fmt.Errorf("qwen4: incomplete config (n_embd=%d n_layer=%d)", c.NEmbd, c.NLayer)
	}
	if c.NExperts <= 0 || c.NExpertsUsed <= 0 || c.NExpertsUsed > c.NExperts {
		return nil, fmt.Errorf("qwen4: invalid expert config (%d experts, top %d)", c.NExperts, c.NExpertsUsed)
	}
	if c.HCLowRank <= 0 {
		return nil, fmt.Errorf("qwen4: hyper_connection.low_rank must be > 0")
	}
	return c, nil
}

// HCWidth is the width of the hyper-connection residual stream.
func (c *Config) HCWidth() int { return c.NEmbd * c.HC }

// KeyDim is the combined per-token q/k width of a GDN layer.
func (c *Config) KeyDim() int { return c.DState * c.GroupCount }

// ValueDim is the per-token value width of a GDN layer.
func (c *Config) ValueDim() int { return c.DInner }

// ConvDim is the conv channel count of a GDN layer.
func (c *Config) ConvDim() int { return 2*c.KeyDim() + c.ValueDim() }

// HeadVDim is the value head dimension of a GDN layer.
func (c *Config) HeadVDim() int { return c.DInner / c.DtRank }

// NgramHeads is the number of hashed PLE heads.
func (c *Config) NgramHeads() int { return (c.PLENgram - 1) * c.PLEHeadsPerNgram }

// IsRecurrent reports whether layer il is a GatedDeltaNet block.
func (c *Config) IsRecurrent(il int) bool {
	if il < 0 || il >= c.NLayer {
		return false
	}
	if il < len(c.LayerTypes) {
		return c.LayerTypes[il] == modelcfg.LayerLinearAttention
	}
	return (il+1)%4 != 0
}

// CompressRatio returns the QSA compression ratio for layer il (0 = dense).
func (c *Config) CompressRatio(il int) int {
	if il < 0 || il >= len(c.Compress) {
		return 0
	}
	return c.Compress[il]
}

// Indexed reports whether layer il uses QSA.
func (c *Config) Indexed(il int) bool { return c.CompressRatio(il) > 0 }

// HasPLE reports whether this config has a PLE layer.
func (c *Config) HasPLE() bool { return c.PLELayer >= 0 && c.NgramHeads() > 0 }

// PLEHeadRange returns the table offsets and vocabulary sizes for the PLE heads.
func (c *Config) PLEHeadRange() ([]uint64, []uint64, error) {
	n := c.NgramHeads()
	if n <= 0 {
		return nil, nil, nil
	}
	if len(c.PLEHeadOffsets) < n || len(c.PLEHeadVocabSizes) < n {
		return nil, nil, fmt.Errorf("qwen4: PLE metadata has %d offsets and %d vocab sizes, want %d",
			len(c.PLEHeadOffsets), len(c.PLEHeadVocabSizes), n)
	}
	return c.PLEHeadOffsets[:n], c.PLEHeadVocabSizes[:n], nil
}
