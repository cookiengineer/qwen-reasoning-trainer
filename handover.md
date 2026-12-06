# Qwen4 Handover: Blockwise / Chunked QSA for 1M

Status: feature branch `qwen4-support`, allowed to break.

Current state:

- MTP training and adapters: complete.
- Quantized grouped MoE: complete.
- Remaining feature item: **blockwise / chunked QSA for 1M**.
- Immediate enabler: **stream the 35B adapter merge** so trained-MTP
  speculative acceptance can be measured.

Last verified commits:

```
92e09da :book: Update Qwen4 MTP status
d02dd9e :sparkles: Add Qwen4 MTP training and adapters
4be4860 :zap: Add quantized grouped MoE kernels for Qwen4
a27c429 :sparkles: Add device QSA training attention path
f525f82 :zap: Fix cached causal attention and batch speculative verification
87052bd :zap: Add grouped MoE expert kernels for Qwen4
0eb0dd4 :sparkles: Add Qwen4 speculative refusal evaluation
03c0a40 :zap: Stage Qwen4 gradients per accumulation microstep
```

`make check` on `debby` is green at `d02dd9e` (`92e09da` is docs only).

## Working Rules

- All tests/builds run remotely: `bash run-tests.sh debby check`.
- Build binary remotely: `bash run-tests.sh debby build`.
- Real-model tests are env gated:
  - `QWEN4_REAL=/home/cookiengineer/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf`
- Host memory is the tight resource. Do not keep the host model resident during
  adapter-only device runs unless the merge path is active.
- Add CPU reference implementations for every new device kernel before Vulkan
  optimization.
- Every new block needs:
  - CPU/Vulkan parity test
  - finite-difference input-gradient test
  - device-vs-host forward/loss parity on the tiny model where possible

## Completed Baseline

- Qwen4 GGUF loading, multi-shard support, merge, inspect.
- Host Qwen4 forward, dense attention, QSA inference path.
- Device Qwen4 training: HC, PLE, MoE, GDN, dense full attention; routed and
  shared expert LoRA; AdamW; checkpoint save/resume; scratch and adapter
  arenas; adaptive seq length and gradient accumulation.
- Grouped MoE:
  - F32 fallback over dequantized parents
  - direct quantized grouped forward/transpose for F16, Q8_0, Q4_K, Q5_K,
    Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S
  - grouped adapters pinned to their `DeviceMoE` arenas
- MTP training and adapters:
  - host autograd MTP block and `trunkCE + mtpWeight*mtpCE`
  - device-resident MTP block with its own attention, MoE and final HC head
  - `nextn.eh_proj`, `nextn.hc_head_down`, `nextn.hc_head_up` adapters
  - checkpoint, merged overrides and abliteration layer coverage
  - `QWEN4_MTP_WEIGHT=0` trunk-only baseline
- Vulkan descriptor batch cap (32K sets) for large adapter sets.
- Batched speculative verification with exact greedy parity.
- Qwen4 checkpoint eval and speculative refusal evaluation.

Real 35B reference points:

| run | result |
|---|---|
| seq 64, quantized grouped, trunk only | loss 4.4027; 18.6s/step; 28.42 GiB peak VRAM |
| seq 512, quantized grouped, trunk only | loss 2.0384; 1m39.2s/step |
| seq 64, MTP on | loss 9.0793; 19.7s/step; 29.05 GiB peak VRAM |
| five MTP steps, one example | 9.0793 → 8.9106 |

## Immediate Enablement: 35B Merge Memory

### Problem

`--eval-checkpoint` rebuilds a host `Qwen4Model`, loads the adapter checkpoint,
and calls `WriteMerged`. The current `Qwen4Model.Overrides()` materializes a map
of every replacement before writing:

- non-expert tensors: one merged tensor each
- routed-expert parents: one full copy of the parent 3D tensor each, with every
  expert merged into it

For the 35B there are ~120 expert parents, and the host model already holds
~35 GiB of raw weights (23.6 GiB trunk + 11.5 GiB PLE). The map pushes the
process past the 55 GiB Go limit on `debby`, and the merge is OOM-killed.

### Plan

1. Add a streaming override API to `model/qwen4/overrides.go`:
   - `OverrideFunc(name string) (qwen38.Override, bool, error)`
   - `RewriteGGUFSetFunc(base, override, outPath)` builds `StreamTensor`
     closures that call the provider **during the write loop**, so only one
     tensor's replacement data is live at a time.
   - keep the map-based `RewriteGGUFSet` for small overrides/tests.
2. Add `TensorOverride(name)` providers:
   - `train.Qwen4Model` uses its adapter-entry index; non-expert entries merge
     directly, expert parents copy one parent raw at a time.
   - `DeviceQwen4Model` uses `AdapterLins()` after `SyncAdapters`.
3. Change `WriteMerged` on both models to use the streaming path.
4. If streaming alone still exceeds the limit, add an `AfterWrite(name)` hook
   and release base raw bytes after each tensor is written (PLE table first).
5. Tests:
   - streaming merged bytes equal the map-based `Overrides()` output on the
     tiny model, including MTP and routed-expert parents
   - real 35B merge completes on `debby`
   - merged model speculative decode matches the base greedy sequence; measure
     MTP acceptance/throughput

### Files

- `source/internal/model/qwen4/overrides.go`
- `source/internal/train/qwen4.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/cli/run.go` (`runQwen4EvalCheckpoint`)
- `source/internal/gguf/stream.go` if the writer needs a lazy callback

## Remaining Work: Blockwise / Chunked QSA for 1M

### Current State

- `source/internal/train/device_qwen4_qsa.go` implements training QSA:
  - indexer Q/K through device LoRA layers
  - host-side compressed group pooling
  - host-side per-query top-k selection
  - device sparse attention per query
  - sparse backward with host scatter-add
- `source/internal/model/qwen4/qsa.go` implements the same selection approach
  for inference.
- This is correctness-first and not 1M scalable:
  - selection is O(T² / r)
  - attention runs T separate dispatches
  - no persistent chunk state
- Existing coverage:
  - tiny-model device QSA forward matches the host QSA forward
  - QSA input gradient passes finite differences
  - `SetQSA` toggles the sparse path in device tests

### Target Design

1. **Device QSA state**
   - per indexed layer:
     - `pooled [idx_dim, n_groups]`
     - `pooledPos [n_groups]`
     - `raw [idx_dim, r]`
     - `rawCount`
     - `groupPos`
   - allocate device buffers once and keep them across chunks
   - serialize the state into checkpoint save/resume
2. **Device kernels**
   - `qsa_pool`: mean over r keys, RMSNorm, RoPE, append to pooled cache
   - `qsa_score`: score query blocks against pooled groups
   - `qsa_topk`: per-query-block top-k group selection with causal filtering
   - `qsa_gather`: gather selected K/V into a compact buffer
   - `qsa_attn`: chunked attention over selected keys plus local/current tail
   - `qsa_attn_back`: gradients for Q and selected K/V
   - `qsa_scatter`: scatter-add selected K/V gradients back to the full cache
3. **Blockwise selection**
   - choose a query block size B (start 128)
   - score groups using a block summary (first or mean query)
   - top-k groups per block, not per query
   - always include:
     - local window
     - current incomplete compression-group tail up to each query
   - for 1M add a two-level hierarchy:
     - super-groups for coarse scores
     - refine within selected super-groups
   - selection must be causal and deterministic
4. **Chunked execution**
   - process the sequence in model chunks (`--seq-len`, prefill chunks)
   - append indexer keys to QSA state each chunk
   - compute attention per query block from the pooled cache plus current chunk
   - never materialize dense `[T,T]` scores
5. **Integration**
   - replace the host selector in `DeviceQwen4Attention` when
     `T > blockThreshold`
   - keep the current host selector as a CPU reference for small T
   - add a feature flag for reference vs blockwise during bring-up
   - pass QSA state through `DeviceQwen4Model` forward/backward and checkpoints

### Phased Implementation

1. CPU reference blockwise selector and chunked state; tests vs per-query at
   B=1 and causality.
2. Device state buffers plus `qsa_pool`, `qsa_score`, `qsa_topk`; small-T parity.
3. `qsa_gather`, `qsa_attn`, `qsa_attn_back`, `qsa_scatter`; gradient checks.
4. Chunked integration, checkpoint state, multi-chunk continuation parity.
5. Scaling checks at 8k, 32k, 128k, then the 1M acceptance run.

### Tests

1. Small-sequence blockwise vs host parity (force B=4; also B=1 reference).
2. Causality: changing future tokens must not change earlier outputs.
3. Finite-difference gradients on Q, K, V for the blockwise path.
4. Multi-chunk forward equals single-pass forward for small T.
5. Checkpoint save/resume with pooled QSA state; continuation equals an
   uninterrupted run.
6. Scaling: 8k, 32k, 128k memory/time; final 1M run.

### Risks

- Block selection changes the selected set vs the per-query selector; reference
  parity is only expected when B=1 or a reference flag forces per-query.
- RoPE positions for pooled groups use group start positions; preserve this in
  chunked state.
- The current sparse path has zero indexer gradients because selection is
  non-differentiable. Add a straight-through or score-based auxiliary loss
  explicitly if indexer training is required.
- State serialization and chunk boundaries are the main correctness risks.

### Files

- `source/internal/train/device_qwen4_qsa.go`
- `source/internal/train/device_qwen4_attention.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/train/checkpoint.go`
- `source/internal/model/qwen4/qsa.go`
- `source/internal/model/qwen4/forward.go`
- `source/shaders/qsa_*`
- `source/internal/compute/backend.go`
- `source/internal/compute/cpu/qwen4.go`
- `source/internal/compute/vulkan/qwen4.go`

## Verification Commands

```sh
# Full check
bash run-tests.sh debby check

# Build binary
bash run-tests.sh debby build

# Real 35B device one step (quantized grouped + MTP)
ssh debby 'cd ~/qwen-reasoning-trainer && QWEN4_TRACE_MOE=1 ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 1 --rank 2 --alpha 4 --limit 1 \
  --adapter-out /tmp/qwen4-dev.gob --backend vulkan'

# MTP loss overfit (same example, five steps)
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 5 --rank 2 --alpha 4 --limit 1 --backend vulkan'

# Trunk-only baseline
ssh debby 'cd ~/qwen-reasoning-trainer && QWEN4_MTP_WEIGHT=0 ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 5 --rank 2 --alpha 4 --limit 1 --backend vulkan'

# Merge an adapter checkpoint (currently OOMs; target of the streaming merge)
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --eval-checkpoint /tmp/qwen4-dev.gob --out /tmp/qwen4-eval.gguf \
  --rank 2 --alpha 4 --backend cpu'

# Real speculative parity (base model)
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer run \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --prompt "The chemical symbol for gold is" --raw --generate 24 \
  --backend vulkan --speculative --draft-max 4'
```

## Notes

- Host memory is the tight resource on `debby`; the raw 35B weights alone are
  about 35 GiB.
- `DequantWeightNoScratch` is used by F32 grouped MoE to avoid filling the
  scratch arena with expert parents.
- The scratch arena is sized from sequence length and clamped to 4-12 GiB.
- `QWEN4_MOE_QUANT=0` forces the F32 grouped fallback.
- `QWEN4_MTP_WEIGHT=0` disables the auxiliary MTP loss without changing the
  adapter layout.
- `QWEN4_MOE_QUANT` and `QWEN4_TRACE_MOE` are debugging aids.
- Grouped-expert adapters are pinned to `DeviceMoE` arenas; do not copy them
  into the global adapter arenas or the grouped kernels will use stale values.
- Adapter checkpoints from before MTP training have a different adapter count
  and are rejected; retrain or migrate them explicitly.
- `QWEN4_REAL` and `QWEN4_REAL_BACKEND` env-gated tests are diagnostics, not
  part of default CI.
