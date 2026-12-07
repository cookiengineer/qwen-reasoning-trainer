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

1. **Per-chunk transient.** Activation checkpointing plus the preallocated
   gradient bank removes the transient at seq 1024 (26.33 GiB peak). Extend the
   measurement to 512k/1M; the 1M device estimate is now ~28 GiB. The remaining
   cost at 1M is step time, not memory.
2. **Device-side selection packing.** Replace host `[][]int32` expansion with
   count/offset/pack kernels and keep only `selIdx`/`selOff` device buffers.
3. **Parallel top-k.** Exact candidate-buffer merge for super/refined candidates;
   deterministic tie-break by group index.
4. **Quantized K/V cache.** Done for Q8_0 on device and host; checkpoints carry
   raw bytes. Add Q4_K/other cache kinds only if Q8 still exceeds the VRAM
   budget after the transient work.
5. **1M acceptance.** Memory is validated: 24.32 GiB device plus a 10.62 GiB
   host Q8 cache at 1M. Step time is the remaining limiter (~14.5 min at 4k
   scales to days at 1M). A 1024-token graph is ~9% faster but peaks at 48.2 GiB
   (over the card budget), so 512 remains the safe default. The next real
   speedup is block-shared tiled attention (K/V reuse across a query block);
   selection packing and parallel top-k are secondary.

## Known Limits

- F32 K/V for ten full-attention layers at 1M is ~41 GiB; Q8_0 is ~10.9 GiB.
- Host F32 K/V cannot feed QSA (indexed attention reads device K/V). Host Q8
  feeds QSA through a small compact staging buffer instead.
- Host Q8 dense chunks upload the whole prefix (≤2051 tokens) each chunk; the
  sparse phase uploads only the per-block selection union.
- Selection packing and group expansion are still host-side.
- Flat top-k is single-thread per block; hierarchy avoids the worst scans.
- Local window is not included in the device selector.
- Indexer Q/K gradients are zero because selection is non-differentiable.
- Chunked checkpoint replay is per layer; MTP activations are still kept.
- Scratch-arena allocations are suspended while gradient accumulators are
  built, so accumulated grads survive `ResetScratch`.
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
