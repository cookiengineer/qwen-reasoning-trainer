# Qwen4 Handover: Blockwise / Chunked QSA for 1M

Status: feature branch `qwen4-support`, allowed to break.

Current state:

- MTP training and adapters: complete.
- Quantized grouped MoE: complete.
- 35B streaming merge and trained-MTP acceptance measurement: complete.
- Remaining feature item: **blockwise / chunked QSA for 1M**.

Last verified commits:

```
408843c :zap: Auto-enable hierarchy for long QSA contexts
828748c :sparkles: Refine hierarchy candidate groups
0ab2288 :sparkles: Wire coarse hierarchical selection
72fa9d1 :construction: Add hierarchy selection scratch and config
15d99a8 :sparkles: Add hierarchy super state and checkpointing
f4102ac :white_check_mark: Isolate host-KV chunked test backend lifetimes
c046129 :bug: Handle partial raw groups larger than a chunk
717987f :chart_with_upwards_trend: Trace per-chunk device peaks
af67987 :chart_with_upwards_trend: Add device memory accounting
2163ec6 :zap: Add indexed QSA selected attention
244aed3 :sparkles: Add host-offloaded KV cache option
3f0ad88 :zap: Fit chunked Qwen4 training in 48 GiB
ae87dcd :sparkles: Resume long-context training at chunk boundaries
1f7fed9 :sparkles: Add checkpointable chunk state
766172d :white_check_mark: Cover the chunked trainer loop
90166f9 :sparkles: Add model-level chunked training loop
c5970a3 :zap: Add truncation-aware chunked attention backward
a7f47c9 :sparkles: Add device KV cache and chunked QSA pool state
05d9e89 :sparkles: Add chunked QSA continuation and state snapshots
9a17867 :zap: Add device QSA selected-attention kernels
a6c160c :zap: Add device QSA pooling and block selection kernels
cb998ff :sparkles: Add blockwise QSA reference and chunked state
9bc831b :zap: Stream Qwen4 adapter merges and report MTP acceptance
6a924ed :book: Refocus handover on QSA and merge memory
92e09da :book: Update Qwen4 MTP status
d02dd9e :sparkles: Add Qwen4 MTP training and adapters
4be4860 :zap: Add quantized grouped MoE kernels for Qwen4
a27c429 :sparkles: Add device QSA training attention path
f525f82 :zap: Fix cached causal attention and batch speculative verification
87052bd :zap: Add grouped MoE expert kernels for Qwen4
0eb0dd4 :sparkles: Add Qwen4 speculative refusal evaluation
03c0a40 :zap: Stage Qwen4 gradients per accumulation microstep
```

`make check` on `debby` is green at `408843c`.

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

## Completed Enabler: 35B Merge Memory

### Implementation

- `model/qwen4/overrides.go` now has a streaming override API:
  - `OverrideFunc(name) (qwen38.Override, bool, error)`
  - `RewriteGGUFSetFunc` calls it from each tensor's write callback, so only one
    replacement tensor is live at a time.
  - the map-based `RewriteGGUFSet` remains for small overrides/tests.
- `train.Qwen4Model` and `DeviceQwen4Model` expose `TensorOverride(name)`:
  - non-expert adapters merge directly
  - routed-expert parents copy and merge one parent at a time
  - the parent copy buffer is reused across tensors
- Both `WriteMerged` paths now use the streaming writer.

### Validation

- Tiny-model merges produce byte-identical tensors to the eager `Overrides()`
  map, including MTP nextn weights and routed-expert parents.
- Real 35B merge on `debby`:
  - `--eval-checkpoint /tmp/qwen4-mtp.gob --out /home/cookiengineer/qwen4-eval.gguf`
  - completed in 5m58s, output 33 GiB, inspect reports 41 blocks
- Trained-MTP speculative acceptance on the gold prompt
  (`--generate 32 --draft-max 4`):

  | model | drafted | accepted | acceptance | time |
  |---|---:|---:|---:|---:|
  | base 35B | 42 | 19 | 0.452 | 59.3s |
  | merged (one MTP step) | 39 | 19 | 0.487 | 56.1s |

- Merged speculative and plain decoding produced identical greedy token IDs.

### Follow-ups

- Train MTP for more than one step and re-measure; the current numbers only show
  the measurement path and a small one-step improvement.
- If merge memory is still tight on a smaller host, add an `AfterWrite` hook to
  release base raw bytes (PLE table first).

### Files

- `source/internal/model/qwen4/overrides.go`
- `source/internal/train/qwen4.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/cli/run.go`
- `source/internal/model/qwen4/generate.go` (acceptance stats)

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

### Progress

Phase 1 (CPU reference) is complete:

- shared `QSAState` with chunk-persistent compression groups
- `PrepareIndexerQ`, `QSASelectPerQuery`, `QSASelectBlockwise`
- `AttentionSelected` reference attention
- inference `State.QSA` now uses `QSAState`; the training selector uses the
  shared reference
- tests for B=1 parity, block causality/uniqueness, chunked state, and
  chunked attention versus single pass
- `QWEN4_QSA_BLOCK` bring-up switch (default 1 = per-query)

Phase 2 (device pool/selection) is complete:

- `compute.Qwen4QSABackend` with `QSAPool`, `QSAPrepareQ`, `QSAScore`,
  `QSATopK`
- CPU reference plus Vulkan `qsa_pool`, `qsa_prepare_q`, `qsa_score`,
  `qsa_topk` kernels
- resident QSA state in `DeviceQwen4Attention`; `QWEN4_QSA_DEVICE=1` enables
  the device selector (host selector remains the default/fallback)
- device selection matches the host per-query path on the tiny model
- Vulkan pool/prepare/score/top-k parity with CPU for block sizes 1 and 4
- score buffer is [nBlocks,NGroups]; a 64M-element guard requires
  `QWEN4_QSA_BLOCK` for long sequences
- the top-k kernel is correctness-first (one thread per block), not the final
  1M parallel reduction

Phase 3 (device selected attention) is complete:

- `QSAGather`, `QSAAttn`, `QSAAttnBack`, `QSAScatter` in the backend contract
- CPU reference plus Vulkan `qsa_gather`, `qsa_attn`, `qsa_attn_back`,
  `qsa_scatter` kernels
- `DeviceQwen4Attention` uses them for the forward and backward when
  `QWEN4_QSA_DEVICE=1`; the host per-query loop remains the fallback
- selected attention is capped at 2304 keys per query for the bring-up kernel;
  longer selections fall back to the host loop
- scatter uses float atomics on Vulkan and falls back to the host backward when
  the device lacks them
- tests cover CPU finite-difference gradients, Vulkan kernel parity, and the
  full QSA attention block gradient on CPU and Vulkan for both selectors

Phase 4 (host/reference continuation) is complete:

- `QSAState.Snapshot`/`RestoreQSAState` for checkpointable pooled state
- host prefix+suffix forward matches a full pass, including QSA pooling,
  PLE/GDN state and the KV cache

Phase 4 device chunking is complete for forward and backward attention:

- `Qwen4KVBackend.KVAppend` plus the `kv_append_f32` kernel
- `QSAPoolChunk` plus the `qsa_pool_chunk` kernel carry a raw partial group and
  `groupPos` across chunks
- `DeviceQwen4Attention` has a persistent F32 KV cache, `SetChunked`,
  `SetChunkCapacity` and `ResetChunk`
- chunked dense and QSA attention both match a full-sequence pass on CPU and
  Vulkan, including a prefix that ends mid-compression-group
- `Qwen4ChunkAttnBackend.AttentionChunk` plus `attention_chunk` run dense
  causal attention for the last nQ cache positions on device (no host fallback)
- `Qwen4ChunkAttnBackend.AttentionBackwardChunk` plus
  `attn_back_dkv_chunk` compute dQ over the full cache but materialise dK/dV
  only for the query chunk; the dense fallback keeps the full-backward path
- `QSAScatterChunk` plus the extended `qsa_scatter` kernel truncate prefix
  contributions and scatter into a chunk-sized gradient buffer
- prefix K/V gradients are truncated at the chunk boundary (no full-cache
  gradient buffers), so chunked training is BPTT-truncated
- chunked QSA requires `QWEN4_QSA_DEVICE=1` and device scatter
- `SetChunkCapacity` must cover the full sequence; growing it would reallocate
  the QSA pool and lose the prefix state
- `DeviceQwen4Model.SetChunkSize` drives a model-level chunked training loop:
  examples are split into graph-sized chunks, gradients are accumulated across
  chunks and staged once per microstep, and the loss is target-count weighted
  so it matches a full-sequence mean
- forward state is carried across chunks: attention KV/QSA pool, GDN conv
  history and delta state, and PLE n-gram/conv history
- chunked mode disables activation checkpointing (recompute would replay the
  stateful blocks) and truncates state gradients at each chunk boundary
- `QWEN4_CHUNK=<tokens>` selects the chunk size for device Qwen4 training; the
  device graph is built for that size, so chunks are graph-sized (the final
  chunk is padded and masked). Set `QWEN4_QSA_DEVICE=1` to keep QSA in chunked
  training; otherwise the CLI disables QSA and uses dense chunked attention
- layer gradients are already unreferenced after a chunk (each layer backward
  frees DX), so chunk accumulation keeps only adapter gradients
- `SaveChunkState`/`LoadChunkStateFor` stream the chunk state (attention KV,
  QSA pooled/raw state, GDN state/conv, PLE n-gram/conv, MTP attention) to a
  versioned file one tensor at a time
- `LoadChunkStateFor` reserves full-sequence capacity so the KV/QSA state does
  not have to grow mid-continuation; it sets a resume offset that the next
  `ForwardBackward` uses automatically
- `ForwardBackwardChunkedRange` processes `[start,end)` at graph-chunk
  boundaries with the full example's loss denominator, so prefix/suffix chunks
  can be accumulated into one result
- `QWEN4_CHUNK_STREAM=1` enables the long-context streaming trainer: one
  optimizer step per `accum` graph chunks, temporary chunk gradients merged
  across chunks, and `<resume>.chunk` checkpoints storing state plus the next
  example/offset
- the CLI writes the device checkpoint first and the chunk checkpoint second;
  resume ignores a chunk file whose step does not match the device checkpoint
- chunked mode preallocates persistent KV/QSA/GDN state before the scratch
  arena; allocating it from scratch corrupted state after `ResetScratch`
- each chunk runs inside a backend allocation scope, keeping only accumulated
  gradients and persistent state; MoE grouped-gradient arenas are released
  after merge
- 48 GiB profile: 512-token graph/chunk, 2 GiB scratch, 1 GiB pool; real 35B
  Qwen4 at seq 1024/2048 matches full-sequence loss and peaks at 44.82/44.88 GiB
- `QWEN4_KV_HOST=1` adds a checkpointed host F32 prefix cache for dense chunk
  attention; it disables QSA. Real 35B seq 1024 matches device-KV loss and
  peaks at 44.82 GiB
- indexed QSA selected attention reads K/V directly from the full device cache
  through `selIdx`; the per-query selected K/V copies are gone. The indexed
  backward scatters only chunk-local dK/dV with float atomics
- real 35B QSA at 4096 tokens (chunk 512, block 128) completes; peak 45.05 GiB,
  so a small GTT spill. `QWEN4_POOL_GB=0` can trim it
- dev memory accounting: at seq 1024 the steady live device footprint is
  26.36 GiB (model 22.75 + optimizer 0.61 + scratch 2 + pool 1); the 44.82 GiB
  peak is a per-chunk transient. Per-chunk tracing shows ~18 GiB of temporary
  allocations inside each 512-token chunk even though end-of-chunk live memory
  is 26.66 GiB. F32 KV 40 MiB vs Q8 10.6 MiB at this length; at 1M Q8 KV is
  ~10.9 GiB, so the chunk temporary footprint, not the steady state, is the
  next 1M blocker. Smaller graph chunks or per-chunk activation checkpointing
  are the levers.
- 1M remains blocked by the ~41 GiB F32 K/V cache for the ten full-attention
  layers; a quantized device cache is the likely final form

Next: parallel 1M top-k, device selection packing, two-level hierarchy and a
quantized device K/V cache.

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

1. **[DONE]** CPU reference blockwise selector and chunked state; tests vs
   per-query at B=1 and causality.
2. **[DONE, bring-up]** Device state buffers plus `qsa_pool`, `qsa_prepare_q`,
   `qsa_score`, `qsa_topk`; small-T parity. The top-k is single-thread per
   block and will be replaced in phase 5.
3. **[DONE, bring-up]** `qsa_gather`, `qsa_attn`, `qsa_attn_back`,
   `qsa_scatter`; gradient checks. MAXSEL is 2304; the selection packing is
   still host-side.
4. **[DONE]** Host chunked continuation, QSA snapshot/restore, device KV cache,
   raw-prefix pool state and truncation-aware chunked backward. Device chunk
   snapshot serialization remains.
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

# Merge an adapter checkpoint (write to /home: /tmp is small)
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer train \
  -m ~/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --eval-checkpoint /tmp/qwen4-dev.gob --out /home/cookiengineer/qwen4-eval.gguf \
  --rank 2 --alpha 4 --backend cpu'

# The CLI reports drafted/accepted/acceptance for speculative runs
ssh debby 'cd ~/qwen-reasoning-trainer && ./build/qwen-trainer run \
  -m /home/cookiengineer/qwen4-eval.gguf \
  --prompt "The chemical symbol for gold is" --raw --generate 32 \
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
- `QWEN4_QSA_DEVICE=1` uses the resident QSA pool/prepare/score/top-k plus
  gather/attention/backward/scatter path; the host per-query path is the
  default fallback.
- `QWEN4_QSA_BLOCK` sets the blockwise query-block size (default 1). Long
  device-QSA runs must raise it so the [nBlocks,NGroups] score buffer fits; the
  current 64M-element guard errors otherwise.
- The selected-attention kernel handles at most 2304 keys per query. Longer
  selections fall back to the host loop. Vulkan scatter needs
  VK_EXT_shader_atomic_float; without it the backward falls back to host.
  Chunked QSA cannot use these host fallbacks and errors instead.
- Chunked attention keeps the pool/state across a sequence. `QWEN4_CHUNK` sets
  the graph/chunk size for device training; the final chunk is padded and
  masked. Chunked mode disables activation checkpointing. Prefix K/V, conv and
  recurrent-state gradients are truncated at the chunk boundary.
- `QWEN4_MOE_QUANT` and `QWEN4_TRACE_MOE` are debugging aids.
- Grouped-expert adapters are pinned to `DeviceMoE` arenas; do not copy them
  into the global adapter arenas or the grouped kernels will use stale values.
- Adapter checkpoints from before MTP training have a different adapter count
  and are rejected; retrain or migrate them explicitly.
- `QWEN4_REAL` and `QWEN4_REAL_BACKEND` env-gated tests are diagnostics, not
  part of default CI.
