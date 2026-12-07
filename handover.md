# Qwen4 Handover: Chunked QSA, Hierarchy and 1M Scaling

Status: feature branch `qwen4-support`, allowed to break.

Current state:

- Qwen4 GGUF loading, host inference, device training, MTP, grouped MoE,
  chunked training, chunk checkpoint/resume and hierarchy super state are
  implemented.
- Device Q8_0 and host-RAM Q8_0 K/V caches for QSA are implemented.
- Remaining feature work: reduce the per-chunk device transient, device-side
  selection packing and parallel top-k, and 1M acceptance.

Last verified code commits:

```
55c5d7e :zap: Stream chunk gradients through the bank and harden scratch allocation
7eb2452 :sparkles: Add Q8 K/V caches and replay-safe chunk checkpointing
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
90166f9 :sparkles: Add model-level chunked training loop
c5970a3 :zap: Add truncation-aware chunked attention backward
a7f47c9 :sparkles: Add device KV cache and chunked QSA pool state
```

`make check` on `debby` is green at `55c5d7e`. Later commits are documentation.

## Working Rules

- All tests/builds run remotely: `bash run-tests.sh debby check`.
- Build binary remotely: `bash run-tests.sh debby build`.
- Real-model path:
  `QWEN4_REAL=/home/cookiengineer/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf`
- Host memory is tight. Do not keep the host model raw bytes resident during
  adapter-only device runs unless the merge path is active.
- Add CPU reference implementations before Vulkan optimization.
- Every new block needs CPU/Vulkan parity, finite-difference input gradients,
  and device-vs-host forward/loss parity where possible.
- Chunked training must be tested with real-model loss parity, not only the
  tiny model.

## Implemented

- Qwen4 device training: HC, PLE, MoE, GDN, full attention, routed/shared LoRA,
  AdamW, activation checkpointing, adapters/optimizer checkpoints.
- Quantized grouped MoE forward/transpose for F16, Q8_0, Q4_K, Q5_K, Q6_K,
  Q3_K, IQ4_NL, IQ4_XS and IQ3_S.
- MTP training and speculative decoding, including MTP adapters and merge.
- Streaming 35B merge and checkpoint evaluation.
- Device QSA path:
  - pooled compression groups, query preparation, block scores and top-k
  - selected attention, backward and scatter
  - persistent F32 K/V cache and raw-prefix QSA state
  - indexed selected attention: K/V read directly from the full device cache
    through selection indices; no per-query selected K/V copy
  - hierarchy super state (`R = r * QWEN4_QSA_SUPER`, default 64), super score
    and top-k, candidate-member refinement
- Chunked training:
  - graph-sized chunks across GDN, PLE, attention and MTP
  - raw-prefix pooling and truncation-aware backward
  - per-chunk activation checkpointing: replay-safe layer recompute with
    GDN/PLE state snapshots, rotated GDN state buffers, and suppressed KV/QSA
    cache appends
  - preallocated gradient bank with in-place `AddInto`/`FillZero`, so
    checkpointed chunk grads never allocate one buffer per adapter/chunk
  - chunk-stream mode also accumulates into that bank, so resumable
    long-context training does not pay per-chunk gradient allocations
  - optimizer moment arenas are allocated persistently even if the optimizer
    is constructed after `EnableScratch`
  - trunk-only runs (`QWEN4_MTP_WEIGHT=0`) keep the MTP block out of chunk state
    and `chunkSeqLen`, so streaming/resume do not require an unused MTP cache
  - chunk-state save/load including KV/QSA/GDN/PLE/MTP and hierarchy state
  - chunk-granular streaming resume (`QWEN4_CHUNK_STREAM=1`)
- Host-offloaded F32 K/V cache for dense chunk attention
  (`QWEN4_KV_HOST=1`); it disables QSA and is checkpointed.
- Device Q8_0 K/V cache (`QWEN4_KV_Q8=1`):
  - token-major cache, host-side Q8 encoding shared with CPU/checkpoints
  - Q8 dense chunk attention forward/backward
  - Q8 indexed selected attention forward/backward
- Host-RAM Q8_0 K/V cache (`QWEN4_KV_HOST=1 QWEN4_KV_Q8=1`):
  - host cache is the authoritative prefix; only a staging buffer lives in VRAM
  - per-block shared selection unions (one copy per query block, not per query)
  - compact Q8 attention forward/backward, dense phase via staged prefix
  - chunk checkpoints store the Q8 cache bytes directly
- Chunk checkpoints restore cache kind 2 (device Q8) and kind 3 (host Q8) by
  streaming raw bytes, so a 10 GiB cache never becomes one host copy.
- Device/host memory accounting and per-chunk peak tracing.

## Verified Real-Model Facts

Model: Qwen4-35B-A3B-UD-Q4_K_M, 48 GiB AMD card, 96 GiB host.

| Configuration | Result |
|---|---|
| seq 512, chunked defaults | loss 4.4284 |
| seq 1024, chunk 512, MTP off | loss 1.7300; peak 44.82 GiB |
| seq 2048, chunk 512, MTP off | loss 1.2916; peak 44.88 GiB |
| seq 1024, host KV, MTP off | loss 1.7301; peak 44.82 GiB |
| seq 4096, QSA indexed, block 128, MTP off | loss 1.1525; peak 45.05 GiB; ~25 min/step |
| seq 1024, chunk 512, device Q8, MTP off | loss 1.7271; peak 44.81 GiB; 5m35s |
| seq 1024, chunk 512, host Q8, MTP off | loss 1.7322; peak 44.88 GiB; 6m04s |
| seq 4096, QSA indexed, device Q8, block 128, MTP off | loss 1.1570; peak 44.94 GiB; 27m21s |
| seq 4096, QSA compact, host Q8, block 128, MTP off | loss 1.1495; peak 45.08 GiB; 26m38s |
| seq 1024, chunk 512, device Q8, checkpointed | loss 1.7317; peak 26.33 GiB; 3m40s |
| seq 4096, QSA compact, host Q8, checkpointed | loss 1.1589; peak 26.58 GiB; 14m27s |
| seq 1024, chunk stream, host Q8, 2 chunks/step | loss 1.7288; peak 26.20 GiB; 3m35s |
| seq 4096, chunk 1024, host Q8, checkpointed | loss 1.1512; peak 48.2 GiB; 13m13s |
| 1M allocation-only, host Q8 | device 24.32 GiB; host Q8 10.62 GiB; fits 44.98 GiB |

Memory profile at seq 1024:

- model resident: 22.75 GiB
- optimizer: 23.36 GiB
- scratch (2 GiB): 25.36 GiB
- end of chunk: 26.66 GiB live
- peak inside a 512-token chunk: 44.62–44.82 GiB

The peak is a per-chunk temporary transient of roughly 18 GiB in the
non-checkpointed path. Q8 K/V is ~10.9 GiB at 1M. With per-chunk activation
checkpointing and a preallocated gradient bank, the seq-1024 peak dropped to
26.33 GiB with no transient spike, so the cache is no longer the limiter; the
remaining 1M cost is time and the growing QSA pool/selection state. Q8 loss
drift relative to F32 is under 0.4% at 4096 tokens; host and device Q8 differ
only by run-to-run GPU variation (the tiny-model parity tests match at 1e-5).
Host Q8 removes the 10.9 GiB device prefix entirely; only the compact selection
staging buffer stays in VRAM.

## Findings and Rationale

### Q8 K/V caches

- The QSA cache is token-major `[token][nKV][headDim]` in both device and host
  modes. Token-major makes resizing a prefix copy and lets the dense, indexed
  and host-staging kernels share one addressing scheme.
- Q8 encoding happens on the host. An earlier device append shader used `1/d`
  and `packHalf2x16` and occasionally differed from the Go encoder because
  Vulkan FP32 division is not correctly rounded. `KVAppend` now downloads the
  F32 chunk, encodes with the shared `EncodeQ8_0KV` routine and `WriteKV`s the
  bytes, so CPU, device and checkpoint caches are byte-identical.
- `headDim % 64 == 0` is required: 34-byte blocks are assembled into 4-byte
  words and each head's byte region must be word-aligned. The real model's 128
  satisfies this.
- Device Q8 uses the indexed selected-attention path. Host Q8 uses a compact
  per-block union because the indexed kernel cannot read host memory. The union
  is exactly the last query's selection: groups are block-shared and the causal
  tail only grows, so every earlier query's list is a prefix of it.
- Host Q8's dense bootstrap uploads the whole prefix (≤2051 tokens). The sparse
  phase uploads only the per-block union (~9 MB/layer/chunk at 1M).
- Q8 loss drift vs F32 is under 0.4% at 4096 tokens. Host vs device Q8 spreads
  more (1.1495 vs 1.1570) because Q8 rounding near int8 ties amplifies
  run-to-run kernel differences; tiny-model parity is exact at 1e-5.
- Device and host Q8 are checkpoint kinds 2 and 3 but store identical raw
  bytes. Chunk-state version is 4, so older checkpoints are rejected.

### Transient, replay and the gradient bank

- The old ~18 GiB per-chunk peak was the un-checkpointed activation graph, not
  the K/V cache. Checkpointing keeps only the per-layer HC inputs and replays
  the layer in backward. With the bank the 512-token peak is flat at
  26.3–26.6 GiB.
- Replay must not re-apply stateful work:
  - attention replay skips KV append and QSA pooling; selection still uses the
    post-chunk pool and the causal cutoff.
  - GDN rotates two persistent recurrent buffers: the forward writes the new
    state into the alternate buffer and swaps; replay swaps back so backward
    sees the chunk-start state. Conv history is snapshotted.
  - PLE snapshots `prev`/`convHist`; replay restores them.
  - MTP is not replayed, so its activations stay resident. Trunk-only runs skip
    the MTP attention in chunk state and `chunkSeqLen`.
- Naive per-adapter `Scale` copies of checkpointed grads allocated thousands of
  tiny Vulkan buffers; one seq-1024 run did not finish in 60 minutes. Gradients
  now go into a preallocated per-adapter bank with in-place `AddInto`/`FillZero`
  before each scratch reset. The same bank serves stream and non-stream modes.
- `addGradBank` used to append one bank entry per size bucket, so
  `ResetGradBank` zeroed only the first bucket and B-factor grads accumulated
  across steps. Banks are now one slice per bank containing every bucket arena.
- Scratch hazards found and fixed: gradient accumulators and optimizer moment
  arenas must be allocated with scratch suspended, otherwise `ResetScratch`
  invalidates them. Stage buffers and GDN/PLE state are allocated before
  scratch for the same reason.
- Persistent stage/cache/state buffers must be in the chunk scope keep list;
  otherwise `EndScope` frees them between chunks and the Vulkan heap corrupts.

### Selection, hierarchy and speed

- Selection is block-shared: the device scores compressed groups per query
  block, top-k selects groups, and each query expands groups plus its causal
  tail. Hierarchy scores super-groups, expands members and refines with a host
  scoring pass.
- Host packing downloads block counts and expands to `[][]int32`. That is only
  a few MB per chunk at 4096 and is not the dominant cost.
- The dominant cost is that one workgroup handles one `(query, head)` and
  re-reads the selected K/V union. Every query in a 128-token block shares the
  union, so K/V is re-read ~128×. Block-shared tiling is the highest-value next
  speedup; packing and top-k are secondary.
- Flat top-k is single-thread per block; hierarchy reduces it to
  `nBlocks × nSupers`. The local window is still absent from the device
  selector.
- A 1024-token graph is ~9% faster but peaks at 48.2 GiB, above the card
  budget; 512 remains the safe default.

### 1M

- The 1M allocation-only run succeeds: 24.32 GiB device plus a 10.62 GiB host
  Q8 cache, about 17 GiB of VRAM headroom. The F32 estimate is 40 GiB and does
  not fit.
- Time, not memory, is the 1M limiter: 14m27s for 4096 tokens at the safe
  settings. A full 1M step is multi-day without further attention tiling or
  larger-graph efficiency.
- Host-Q8 checkpoints are ~10.9 GiB at 1M; save cadence and I/O still need
  measuring.

### Verification

- CPU reference comes first: Q8 encode/decode, compact and indexed attention,
  checkpoint kinds, host/device selection and chunk-stream bank parity.
- `make check` on debby is green at `55c5d7e`. Real-model results are in the
  table above. CPU checkpoint tests are exact; Vulkan comparisons use
  tolerances for GPU reduction order, and plain Vulkan was confirmed
  deterministic across repeat runs.

## Safe Debby Defaults

- `QWEN4_CHUNK=512`
- graph/chunk size 512; a 1024-token graph soft-recovers on the 48 GiB card
- chunked defaults: `QWEN4_SCRATCH_GB=2`, `QWEN4_POOL_GB=1`
- `QWEN4_QSA_DEVICE=1` for sparse QSA
- `QWEN4_QSA_BLOCK=128`
- `QWEN4_MTP_WEIGHT=0` for trunk-only measurements
- `QWEN4_TRACE_MEM=1` for per-chunk live/peak device memory
- per-chunk activation checkpointing is enabled by default for device training
- `QWEN4_KV_HOST=1` only for dense chunk attention; host F32 rejects QSA
- `QWEN4_KV_HOST=1 QWEN4_KV_Q8=1` for a host-RAM Q8 cache with QSA
- `QWEN4_KV_Q8=1` for a device Q8 cache with QSA
- Q8 caches need `headDim % 64 == 0` (the real model is 128)
- `QWEN4_ALLOC_ONLY=1` allocates model, caches and chunk state, then exits
  (used for the 1M footprint check)

## Hierarchy

- Super size: `QWEN4_QSA_SUPER` (default 64 groups).
- Super budget: `QWEN4_QSA_SUPER_BUDGET`, default covers the group budget.
- `QWEN4_QSA_HIER=1/0` forces hierarchy on/off; unset auto-enables when
  `nGroups > 8192`.
- Current flow: super score + top-k, expand selected members, rescore candidates
  against the block query, keep top `budget`, then add the causal tail.
- Hierarchy / super state is checkpointed.
- Super buffers must stay in the chunk allocation scope keep list; otherwise
  `EndScope` frees them after the first chunk and the Vulkan heap corrupts.

## Remaining Work

Priority order after `55c5d7e`. Numbers in parentheses are the measured
baselines to beat.

1. **Block-shared tiled attention (highest impact).** The selected-attention
   kernels launch one workgroup per `(query, head)` and re-read the selected
   K/V union for every query. Every query in a 128-token block shares the same
   groups, so the current indexed/compact paths re-read K/V roughly 128 times.
   - Add a forward/backward pair that tiles a query block against the shared
     union, stages K/V tiles once, keeps an online-softmax state per query,
     and applies each query's causal tail mask.
   - Target both the device indexed path and the host compact path; keep the
     per-query kernels as the reference.
   - Acceptance: tiny-model and real seq-4096 loss/grad parity, deterministic
     repeats, and a material 32k step-time reduction (goal ≥25% vs 14m27s at
     4096).
2. **Device-side selection packing.** Replace the host `[][]int32` expansion
   and `packQSASelection` upload with count/offset/pack kernels; keep only
   `selIdx`/`selOff` device buffers and download only the block counts.
   - Hierarchy: upload the refined groups/counts into the pack input buffer.
   - Keep the host compact path working from the same packed representation
     (or add a union-gather kernel).
   - Acceptance: selection parity with `QSASelectionFromGroups`, no host
     per-query expansion, lower 32k host CPU/memory and PCIe traffic.
3. **Parallel top-k and device refine.** Replace the single-thread-per-block
   top-k with an exact parallel candidate merge, deterministic tie-break by
   group index, and move `refineGroups` scoring to device if profiling shows
   it dominates at 32k+.
   - Acceptance: identical group sets/counts to the current kernels on random
     and real data; stable repeated results.
4. **Graph-size and scratch tuning.** A 1024-token graph is ~9% faster
   (13m13s vs 14m27s) but peaks at 48.2 GiB. Try a chunk-scaled scratch budget
   (`QWEN4_SCRATCH_GB=4/6/8`) and checkpoint granularity so 1024 stays under
   ~42 GiB; keep 512 as the default if it cannot.
   - Acceptance: 1024 peak ≤42 GiB, time below the 512 baseline, loss parity;
     otherwise document 512 as the safe default.
5. **Long-context time ladder and 1M target.** Memory is validated at 1M
   (24.32 GiB device + 10.62 GiB host Q8). Run 32k → 128k → 512k with the
   final attention/packing changes and record time, peak VRAM and host RSS.
   - Define a practical 1M target (e.g. hours per step) and use the ladder to
     decide between larger graphs, more streaming, or further attention tiling.
6. **Hierarchy recall on real data.** Compare hierarchy selection against flat
   and full attention at 32k/128k on the reasoning dataset; record selection
   recall and loss/ppl deltas. Hierarchy is approximate and currently has no
   real-data recall number.
7. **MTP checkpointing when enabled.** `QWEN4_MTP_WEIGHT>0` still keeps MTP
   activations resident during chunk replay. Add replay/snapshot support (or
   document the MTP transient) before long-context MTP runs.
8. **1M checkpoint I/O.** A host-Q8 chunk checkpoint is ~10.9 GiB. Measure
   save/load time and consider chunked/lazy cache writes or a save cadence
   that does not stall long runs.

Q8_0 K/V is complete on device and host; Q4_K/Q5_K are only worth adding if Q8
still misses the VRAM budget after items 1–4.

## Known Limits

- F32 K/V for ten full-attention layers at 1M is ~41 GiB; Q8_0 is ~10.9 GiB.
- Host F32 K/V cannot feed QSA (indexed attention reads device K/V). Host Q8
  feeds QSA through a small compact staging buffer instead.
- Host Q8 dense chunks upload the whole prefix (≤2051 tokens) each chunk; the
  sparse phase uploads only the per-block selection union.
- Selection packing and group expansion are still host-side; hierarchy refine
  scoring is host-side too.
- Selected attention launches one workgroup per `(query, head)` and re-reads
  the block-shared K/V union for every query; block-shared tiling is not
  implemented.
- A 1024-token graph is ~9% faster but peaks at 48.2 GiB; 512 is the safe
  default.
- Q8 cache encoding is host-side to keep CPU/device/checkpoint bytes identical.
- Chunk checkpoints use version 4; device Q8 is kind 2 and host Q8 kind 3.
- Flat top-k is single-thread per block; hierarchy avoids the worst scans.
- Local window is not included in the device selector.
- Indexer Q/K gradients are zero because selection is non-differentiable.
- Chunked checkpoint replay is per layer; MTP activations are still kept when
  `QWEN4_MTP_WEIGHT>0`.
- Scratch-arena allocations are suspended while gradient accumulators and
  optimizer moments are built, so they survive `ResetScratch`.
- Hierarchy is approximate; selection recall must be measured on real data.

## Files

- `source/internal/train/device_qwen4_qsa.go`
- `source/internal/train/device_qwen4_hostkv.go`
- `source/internal/train/device_qwen4_attention.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/train/device_qwen4_chunk_state.go`
- `source/internal/train/device_qwen4_train.go`
- `source/internal/compute/backend.go`
- `source/internal/compute/cpu/qsa.go`
- `source/internal/compute/vulkan/qsa.go`
- `source/internal/compute/vulkan/backend.go`
- `source/internal/quant/kv.go`
- `source/shaders/qsa_*.comp`
- `source/shaders/qsa_q8_io.glsl`
- `source/shaders/attention_chunk_q8_0.comp`
- `source/shaders/attn_back_*_q8_0.comp`
- `source/internal/model/qwen4/qsa_blockwise.go`

## Commands

```sh
bash run-tests.sh debby check
bash run-tests.sh debby build

env QWEN4_MTP_WEIGHT=0 QWEN4_CHUNK=512 \
  QWEN4_QSA_DEVICE=1 QWEN4_QSA_BLOCK=128 \
  ./build/qwen-trainer train \
  -m /home/cookiengineer/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 4096 --steps 1 --rank 1 --limit 1 --warmup 0 \
  --backend vulkan --log-level info
```

Device Q8 cache (add to the command above):

```sh
QWEN4_KV_Q8=1
```

Host-RAM Q8 cache (frees the device prefix; enables QSA):

```sh
QWEN4_KV_HOST=1 QWEN4_KV_Q8=1
```

Host F32 cache (dense only, QSA disabled):

```sh
QWEN4_KV_HOST=1
```

1M footprint check without running a step (allocates model, caches and chunk
state, then exits):

```sh
env QWEN4_MTP_WEIGHT=0 QWEN4_CHUNK=512 QWEN4_QSA_DEVICE=1 \
  QWEN4_QSA_BLOCK=128 QWEN4_KV_HOST=1 QWEN4_KV_Q8=1 QWEN4_ALLOC_ONLY=1 \
  ./build/qwen-trainer train \
  -m /home/cookiengineer/Models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 1048576 --steps 1 --rank 1 --limit 1 --warmup 0 \
  --backend vulkan --log-level info
```

## Notes

- `GOMEMLIMIT` is set to 60% of host RAM unless overridden.
- `/tmp` is a 47 GiB tmpfs on debby; large checkpoints there consume host RAM.
- Old Qwen4 checkpoint/state versions are rejected after hierarchy/cache-format
  bumps.
- Rebuild shaders with `make shaders` after shader changes.
