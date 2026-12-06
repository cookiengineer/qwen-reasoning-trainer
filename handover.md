# Qwen4 Handover: Remaining Implementation Plan

Status: feature branch `qwen4-support`, allowed to break.

Latest work: Remaining Item 3 (quantized grouped MoE) is implemented and
validated on the real 35B. See "Completed Item 3" below.

Last verified commit:

```
a27c429 :sparkles: Add device QSA training attention path
f525f82 :zap: Fix cached causal attention and batch speculative verification
87052bd :zap: Add grouped MoE expert kernels for Qwen4
0eb0dd4 :sparkles: Add Qwen4 speculative refusal evaluation
03c0a40 :zap: Stage Qwen4 gradients per accumulation microstep
e6990f1 :sparkles: Add Qwen4 indexer projections to the adapter policy
fc57031 :sparkles: Add Qwen4 checkpoint eval and adaptive device sizing
2c5236f :sparkles: Add Qwen4 MTP loading and speculative decoding
2be0582 :rocket: Add device scratch arena and finish fast 35B device step
```

`make check` on `debby` is green at `a27c429`.

## Working Rules

- All tests/builds run remotely: `bash run-tests.sh debby check`.
- Build binary remotely: `bash run-tests.sh debby build`.
- Real-model tests are env gated:
  - `QWEN4_REAL=/home/cookiengineer/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf`
- Do not keep the host model resident during adapter-only device runs unless required; host memory is the tight resource.
- Add CPU reference implementations for every new device kernel before Vulkan optimization.
- Every new block needs:
  - CPU/Vulkan parity test
  - finite-difference input-gradient test
  - device-vs-host forward/loss parity on the tiny model where possible

## Current Completed Surface

- Qwen4 GGUF loading, multi-shard support, merge, inspect
- Host Qwen4 forward, dense attention, QSA inference path
- Device Qwen4 training:
  - HC, PLE, MoE, GDN, dense full attention
  - routed-expert + shared-expert LoRA
  - device AdamW, checkpoint save/resume, merged GGUF output
  - scratch arena, parameter/gradient/moment arenas
  - adaptive seq length and gradient-accumulation banks
- Grouped MoE kernels:
  - F32 grouped path over dequantized expert parents (fallback/reference)
  - Direct quantized grouped path for F16, Q8_0, Q4_K, Q5_K, Q6_K, Q3_K,
    IQ4_NL, IQ4_XS, IQ3_S, with one dispatch per projection
- Device QSA training path using host selection + per-query sparse attention
- Cached-prefix causal attention fix
- MTP loading, `ForwardMTP`, speculative greedy decoding
- Batched speculative verification with exact greedy parity
- Qwen4 checkpoint eval
- Qwen4 speculative refusal evaluation

## Remaining Item 1: MTP Training and Adapters

### Goal

Train the `blk.<n_layer>` MTP draft block so it adapts to the fine-tuned trunk, and export/ablate MTP adapters.

### Current State

- `qwen4.Weights` loads `MTP *LayerWeights` plus:
  - `MTPEnorm`, `MTPHnorm`, `MTPEhProj`
  - `MTPHCHeadNorm`, `MTPHCHeadDown`, `MTPHCHeadUp`
- `qwen4.Model.ForwardMTP` implements inference forward.
- `qwen4.Model.Generate` uses it for speculative decoding.
- Training graphs do not include MTP, and the adapter policy excludes it.

### Files

- `source/internal/model/qwen4/weights.go`
- `source/internal/model/qwen4/forward.go`
- `source/internal/autograd/value_qwen4.go`
- `source/internal/train/qwen4.go`
- `source/internal/train/device_qwen4_attention.go`
- `source/internal/train/device_qwen4_moe.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/train/device_qwen4_train.go`
- `source/internal/abliterate/qwen4.go`
- `source/internal/cli/run.go`
- `docs/QWEN4.md`

### Host Training Plan

1. Add autograd primitives in `autograd/value_qwen4.go`:
   - `VStreamNorm(x, weight, hc, eps)`: RMSNorm over `n_embd*hc` per token, weight layout `[hc*n_embd]`, backward through the norm.
   - `VConcatEH(eNorm, hNorm, hc)`: per-stream concat `[2*n_embd, hc, T]`, backward splits the gradient.
   - Reuse `VExpandStreams`, `VMeanStreams`, `VGroupNorm`, `VReshape` where possible.
2. Extend `qwen4TargetWeights`:
   - MTP block targets: `attn_q/k/v/output`, `ffn_shexp_*`, `ffn_exps_*`
   - nextn targets: `nextn.eh_proj`, `nextn.hc_head_down/up`
   - names must follow GGUF names:
     - `blk.<mtp>.nextn.eh_proj.weight`
     - `blk.<mtp>.nextn.hc_head_down.weight`
     - `blk.<mtp>.nextn.hc_head_up.weight`
3. Add MTP targets to `Qwen4LoRA()`.
4. Extend `NewQwen4Model` so it creates adapter entries for `w.MTP` and nextn weights in the same deterministic order as device adapters.
5. Extend `Qwen4Model.build`:
   - save the trunk hyper-connection residual `x` after the last trunk block and before the final HC head
   - build MTP input:
     - `enorm(token_embd)`
     - `hnorm(x)` over all HC streams
     - per-stream concat
     - `eh_proj`
   - run the MTP block:
     - HC attn mix
     - full attention over the full training sequence (causal, no KV state)
     - HC combine
     - HC ffn mix
     - MoE
     - HC combine
   - final MTP HC head mix
   - shared LM head
   - auxiliary cross-entropy against the shifted target sequence
6. Combine losses:
   - `loss = trunkLoss + mtpWeight * mtpLoss`
   - default `mtpWeight = 1.0`, make it a `Qwen4Model` field.
7. `Overrides()` and `WriteMerged()` already handle normal 2D weights and routed-expert parent tensors; verify the MTP nextn names pass through unchanged.

### Device Training Plan

1. Add a device MTP block:
   - HC mix (reuse `DeviceHCMix`)
   - full attention (reuse `DeviceQwen4Attention`) with `il = cfg.MTPLayer`
   - HC combine
   - MoE (reuse `DeviceMoE`, but note all expert MoE allocations are per layer; do not share the trunk layer's MoE)
   - final HC head (reuse `DeviceHCMix`)
2. Add device MTP fusion:
   - `stream_norm` kernel: RMSNorm over `hc*n` per token
   - `concat_eh` kernel: `[n,hc,T] + [n,hc,T] -> [2n,hc,T]`
   - both need CPU reference implementations
3. Extend `DeviceQwen4Model`:
   - build MTP block after the trunk
   - capture the trunk HC residual as an MTP input
   - add MTP loss to the training objective
   - include MTP adapters in `AdapterLins`, `Params`, `SyncAdapters`, `PushAdapters`, checkpoint banks, and `Overrides`
4. Device activation checkpointing:
   - store trunk HC residual and MTP input states
   - recompute MTP block in backward
5. Abliteration:
   - add optional MTP target names to the Qwen4 abliteration policy
   - merge/rewrite behavior uses the standard GGUF names

### Tests

1. Extend `tinyQwen4GGUF` in `source/internal/train/qwen4_test.go` with a trailing MTP block:
   - `blk.2.*` full-attention + MoE block
   - `blk.2.nextn.*`
   - `nextn_predict_layers = 1`
2. Host MTP forward parity:
   - MTP host graph output vs `qwen4.Model.ForwardMTP` single-token path
3. MTP loss/gradient:
   - finite-difference on `eh_proj` and one MTP attention projection
4. Device-vs-host MTP parity:
   - same adapters, compare auxiliary loss and MTP adapter gradients
5. Checkpoint/merge:
   - save/resume with MTP adapters
   - merged override bytes match host `Qwen4Model.Overrides`
6. Real 35B:
   - one-step host and device runs with MTP loss enabled
   - verify MTP loss is finite and decreases when overfitting one example

### Risks

- The trunk hidden used by MTP must be the **pre-head HC residual**, not the post-head mean hidden.
- MTP attention has its own KV/state in inference; training uses a full causal sequence and must not reuse trunk KV.
- Adapter ordering must match between host, device, checkpoint, merge, and abliteration.

## Remaining Item 2: Blockwise / Chunked QSA for 1M

### Current State

- `source/internal/train/device_qwen4_qsa.go` implements training QSA:
  - indexer Q/K through device LoRA layers
  - host-side compressed group pooling
  - host-side per-query top-k selection
  - device sparse attention per query
  - sparse backward with host scatter-add
- This is correctness-first and not 1M scalable:
  - selection is O(T^2 / r)
  - attention runs T separate dispatches
  - no persistent chunk state

### Target Design

1. **Device QSA state**
   - per indexed layer:
     - `pooled [idx_dim, n_groups]`
     - `pooledPos [n_groups]`
     - `raw [idx_dim, r]`
     - `rawCount`
     - `groupPos`
   - allocate device buffers, keep across chunks
   - add state serialization to checkpoint save/resume

2. **Device kernels**
   - `qsa_pool`: mean over r keys, RMSNorm, RoPE, append to pooled cache
   - `qsa_score`: score query blocks against pooled groups
   - `qsa_topk`: per-query-block top-k group selection with causal filtering
   - `qsa_gather`: gather selected K/V into a compact buffer
   - `qsa_attn`: chunked attention over selected keys plus local/current-group tail
   - `qsa_attn_back`: gradients for Q and selected K/V
   - `qsa_scatter`: scatter-add selected K/V gradients back to the full K/V cache

3. **Blockwise selection**
   - choose query block size `B` (start 128)
   - score groups using a block summary (first query or mean query)
   - top-k groups per block, not per query
   - always include:
     - local window
     - current incomplete compression group tail up to each query position
   - for 1M, add a two-level hierarchy:
     - super-groups for coarse scores
     - refine within selected super-groups
   - selection must be causal and deterministic

4. **Chunked execution**
   - process the sequence in model chunks (`--seq-len`, prefill chunks)
   - append indexer keys to QSA state each chunk
   - compute attention per query block using pooled cache plus current chunk keys
   - never materialize dense `[T,T]` scores

5. **Integration**
   - replace host selector in `DeviceQwen4Attention` when `T > blockThreshold`
   - keep the current host selector as a CPU reference for small T
   - add a feature flag for reference vs blockwise path during bring-up
   - pass QSA state through `DeviceQwen4Model` forward/backward and checkpoints

### Tests

1. Small-sequence blockwise vs host parity:
   - force `B=4`, compare selected indices and attention output
2. Causal property:
   - changing future tokens must not change earlier outputs
3. Gradient checks:
   - finite difference on Q, K, V for the blockwise path
4. Multi-chunk state:
   - chunked forward equals single-pass forward for small T
5. Checkpoint:
   - save/resume with pooled QSA state, continuation equals uninterrupted run
6. Scaling:
   - 8k, 32k, 128k memory/time checks
   - final 1M run is the acceptance test

### Risks

- Block selection changes the exact selected set vs the host per-query selector; reference parity is only expected when block size is 1 or a reference flag forces per-query.
- RoPE positions for pooled groups use group start positions; preserve this in chunked state.
- The current sparse path has zero indexer gradients because selection is non-differentiable. If indexer training is required, add a straight-through or score-based auxiliary loss explicitly.

## Completed Item 3: Quantized Grouped MoE

### Implementation

- `compute.Qwen4GroupedMoEQuantBackend` adds `MoEGroupedMatMulQuant` and
  `MoEGroupedMatMulQuantT`. Expert e occupies rows `[e*N, (e+1)*N)` of the
  `[K,N,E]` parent; `starts`/`counts` delimit each expert's contiguous pair run;
  `tileCols` is the host-selected column tile (4..32) and `totalTiles` sizes the
  dispatch.
- New grouped shader bodies:
  - `source/shaders/moe_mm_wq_body.glsl`
  - `source/shaders/moe_mm_t_wq_body.glsl`
- Per-type wrappers cover F16, Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS
  and IQ3_S for forward and transpose. The decoders in `quant_decode.glsl` are
  reused unchanged; the expert offset is a row-index shift.
- `device_qwen4_moe_grouped.go` uses the quantized path when the parent type is
  supported and the backend implements the interface; otherwise it keeps the
  existing F32 grouped fallback. `QWEN4_MOE_QUANT=0` forces the fallback and
  `QWEN4_TRACE_MOE=1` logs the selected parent type.
- The CPU backend implements the same interface as a dequant-on-demand
  reference. LoRA grouped kernels remain F32.

### Validation

- `go test ./...` is green locally and on `debby` (`make check`).
- `TestVulkanGroupedMoEQuant` covers all 9 types, forward and transpose, with
  sparse, multi-tile and wide-tile pair distributions.
- `TestDeviceMoEQuantGroupedMatchesF32` compares the quantized grouped path
  against the F32 fallback on Q4_K weights, including every adapter gradient,
  on both CPU and Vulkan.
- Real 35B (Q4_K/Q5_K experts):
  - seq 64: loss 4.4027 on both paths; 18.6s vs 28.3s per step;
    28.42 GiB vs 31.42 GiB peak VRAM.
  - seq 512: loss 2.0384 on both paths; 1m39.2s vs 2m10.6s per step.
  - One-step adapter checkpoints differ by at most 2.0e-6 absolute (max
    adapter magnitude 0.044), consistent with summation order only.
- Adapter sync at seq 512 still hits the host-memory limit; merging the 35B on
  CPU also OOMs on `debby`. Both are pre-existing host-memory limits, not
  regressions in this path.

### Remaining follow-ups

- Merge the 35B on a host with more RAM, or stream the merge to reduce peak
  memory.
- Tune tile sizes if profiling shows padding waste on very sparse routes.

## Completion Criteria

The branch is complete when:

1. MTP adapters train, checkpoint, merge and abliterate; speculative acceptance improves or is unchanged.
2. QSA 1M runs without dense `[T,T]` allocation and chunked continuation matches uninterrupted runs.
3. **[DONE]** Quantized grouped MoE matches the F32 grouped path within tolerance and improves step time/memory.
4. `make check` on `debby` is green.
5. Real 35B validation:
   - one-step training
   - checkpoint save/resume
   - merged GGUF inference
   - speculative generation parity
   - QSA long-context smoke

## Verification Commands

```sh
# Full check
bash run-tests.sh debby check

# Build binary
bash run-tests.sh debby build

# Real 35B device one step (quantized grouped path)
ssh debby 'cd ~/qwen-reasoning-trainer && QWEN4_TRACE_MOE=1 ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 1 --rank 2 --alpha 4 --limit 1 \
  --adapter-out /tmp/qwen4-dev.gob --backend vulkan'

# Same step on the F32 grouped fallback (parity/timing comparison)
ssh debby 'cd ~/qwen-reasoning-trainer && QWEN4_MOE_QUANT=0 ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 1 --rank 2 --alpha 4 --limit 1 \
  --backend vulkan'

# seq 512 timing (omit adapter-out: host memory is tight)
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 512 --steps 1 --rank 2 --alpha 4 --limit 1 --backend vulkan'

# Real speculative parity
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer run \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --prompt "The chemical symbol for gold is" --raw --generate 24 \
  --backend vulkan --speculative --draft-max 4'

# Real checkpoint merge
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --eval-checkpoint /tmp/qwen4-dev.gob --out /tmp/qwen4-eval.gguf \
  --rank 2 --alpha 4 --backend cpu'
```

## Notes

- Host memory is the tight resource on `debby`; adapter-only runs free decoder raw bytes but keep token embeddings and the PLE table.
- `DequantWeightNoScratch` is used by F32 grouped MoE to avoid filling the scratch arena with expert parents.
- The scratch arena is sized from sequence length and clamped to 4-12 GiB.
- `QWEN4_REAL` and `QWEN4_REAL_BACKEND` env-gated tests are diagnostics, not part of default CI.
