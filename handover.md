# Qwen4 Handover: Chunked QSA, Hierarchy and 1M Scaling

Status: feature branch `qwen4-support`, allowed to break.

Current state:

- Qwen4 GGUF loading, host inference, device training, MTP, grouped MoE,
  chunked training, chunk checkpoint/resume and hierarchy super state are
  implemented.
- Remaining feature work: reduce the per-chunk device transient, device-side
  selection packing and parallel top-k, and a quantized/host-indexed K/V cache
  for 1M.

Last verified code commits:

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
90166f9 :sparkles: Add model-level chunked training loop
c5970a3 :zap: Add truncation-aware chunked attention backward
a7f47c9 :sparkles: Add device KV cache and chunked QSA pool state
```

`make check` on `debby` is green at `408843c`. Later commits are documentation.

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
  - chunk-state save/load including KV/QSA/GDN/PLE/MTP and hierarchy state
  - chunk-granular streaming resume (`QWEN4_CHUNK_STREAM=1`)
- Host-offloaded F32 K/V cache for dense chunk attention
  (`QWEN4_KV_HOST=1`); it disables QSA and is checkpointed.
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

Memory profile at seq 1024:

- model resident: 22.75 GiB
- optimizer: 23.36 GiB
- scratch (2 GiB): 25.36 GiB
- end of chunk: 26.66 GiB live
- peak inside a 512-token chunk: 44.62–44.82 GiB

The peak is a per-chunk temporary transient of roughly 18 GiB. The Q8 K/V
estimate is only ~10.9 GiB at 1M, so the chunk transient is currently the main
1M blocker.

## Safe Debby Defaults

- `QWEN4_CHUNK=512`
- graph/chunk size 512; a 1024-token graph soft-recovers on the 48 GiB card
- chunked defaults: `QWEN4_SCRATCH_GB=2`, `QWEN4_POOL_GB=1`
- `QWEN4_QSA_DEVICE=1` for sparse QSA
- `QWEN4_QSA_BLOCK=128`
- `QWEN4_MTP_WEIGHT=0` for trunk-only measurements
- `QWEN4_TRACE_MEM=1` for per-chunk live/peak device memory
- `QWEN4_KV_HOST=1` only for dense chunk attention; QSA host mode is rejected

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

1. **Reduce the per-chunk transient.** This is the current 1M blocker.
   - Measure the largest temporaries with `QWEN4_TRACE_MEM`.
   - Prefer per-chunk activation checkpointing or smaller graph chunks.
2. **Device-side selection packing.** Replace host `[][]int32` expansion with
   count/offset/pack kernels and keep only `selIdx`/`selOff` device buffers.
3. **Parallel top-k.** Exact candidate-buffer merge for super/refined candidates;
   deterministic tie-break by group index.
4. **Quantized device K/V cache.** Q8_0 layout for selected indexed attention
   and append; checkpoint cache kind.
5. **1M acceptance.** 32k → 128k → 512k → 1M, with memory and time table.

## Known Limits

- F32 K/V for ten full-attention layers at 1M is ~41 GiB.
- Host KV does not help QSA because indexed attention reads device K/V.
- Selection packing and group expansion are still host-side.
- Flat top-k is single-thread per block; hierarchy avoids the worst scans.
- Local window is not included in the device selector.
- Indexer Q/K gradients are zero because selection is non-differentiable.
- Chunked mode disables activation checkpointing.
- Hierarchy is approximate; selection recall must be measured on real data.

## Files

- `source/internal/train/device_qwen4_qsa.go`
- `source/internal/train/device_qwen4_attention.go`
- `source/internal/train/device_qwen4_layer.go`
- `source/internal/train/device_qwen4_chunk_state.go`
- `source/internal/train/device_qwen4_train.go`
- `source/internal/compute/backend.go`
- `source/internal/compute/cpu/qsa.go`
- `source/internal/compute/vulkan/qsa.go`
- `source/shaders/qsa_*.comp`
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

## Notes

- `GOMEMLIMIT` is set to 60% of host RAM unless overridden.
- `/tmp` is a 47 GiB tmpfs on debby; large checkpoints there consume host RAM.
- Old Qwen4 checkpoint/state versions are rejected after hierarchy/cache-format
  bumps.
- Rebuild shaders with `make shaders` after shader changes.
