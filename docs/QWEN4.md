# Qwen4-35B-A3B (qwen4exp)

This project now reads and runs the **Qwen4-35B-A3B** GGUF family in addition to
Qwen3.8-27B. The on-disk architecture remains `qwen4exp`; this document calls the
model **Qwen4**.

## Artifacts

The Unsloth Q4_K_M quantization is split into two GGUFs:

| file | bytes | contents |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | 911 tensors, the model trunk |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `per_layer_token_embd.weight`, IQ4_NL, `[128, 160003584]` |

The second file is mandatory: it holds the 20.5B-value PLE n-gram table. Merge
the shards into one file with:

```sh
./build/qwen-trainer merge \
  --model models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --out   models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf
```

`merge` streams both shards, removes `split.*`, recalculates tensor offsets, and
writes a normal single-file GGUF. `inspect` also accepts either shard or a
directory and reports `Shards: 2`.

## Architecture summary

- 41 blocks = 40 trunk + 1 MTP block. Only the trunk is run.
- 30 GatedDeltaNet layers and 10 QSA (Qwen Sparse Attention) layers, 3:1.
- hidden 2048, 16 query / 2 KV heads, `head_dim=256`, 1,048,576 context.
- 256 routed experts, top-8, one shared expert.
- 4 hyper-connection residual streams with low-rank 256.
- PLE at block 1 (zero-based): n-gram size 3, 8 heads per n-gram order, 128
  values per head.
- QSA indexer: 4 heads x 128, top-k 2048 tokens, compression ratio 4.
- GatedDeltaNet output gate is **sigmoid** (Qwen3.8 uses SiLU).
- The final hyper-connection mixer replaces `output_norm`.
- Norm gammas in the GGUF are stored folded (`1 + w`); apply them directly.

Tensor types in shard 1: `q5_K`, `q4_K`, `q6_K`, `iq4_xs`, `q8_0`, `f32`,
`bf16`, `f16`; the PLE table is `iq4_nl`. Expert tensors are 3D
(`[in, out, experts]`) and each expert is a contiguous `[in, out]` slice.

## Current support

- Sharded GGUF reading and single-file merge.
- `qwen4exp` metadata parsing, inspect report, tensor histogram.
- Qwen4 tokenizer pre-type (`qwen35` pre-split plus `ignore_merges`).
- Host forward for the complete trunk: hyper-connections, MoE router/shared
  experts/routed experts, PLE, GatedDeltaNet, dense full attention.
- Vulkan hybrid forward: large quantized matmuls run on the GPU, while
  hyper-connection routing, PLE row gathers and host-side attention state stay
  on the CPU. This is the current inference path (`--backend auto`).
- Qwen4 abliteration targets:
  - `attn_output` / `ssm_out`
  - `ffn_down_shexp`
  - all routed `ffn_down_exps` experts with `--moe-experts`
  - type-preserving rewrite back to the original quantization type.
  - a one-prompt all-expert smoke test ablated 7,482 matrices successfully.
- Qwen4 refusal-rate and KL evaluation (`evaluate --prompts`, optional `--base`).

- QSA indexer implemented: raw-key group pooling, K normalization + RoPE,
  indexer scoring, top-k group selection, tail retention, and selected-block
  attention. Dense attention remains the exact fast path up to the indexer
  budget.

Known gaps, in priority order:

1. Blockwise/chunked QSA and real 1M-context validation. The current device QSA
   selector is host-computed and per-query, and the host KV cache scales with
   context, so neither is yet suitable for 1M tokens on the 48 GB target.

## Commands

```sh
make build
./build/qwen-trainer inspect   -m models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf
./build/qwen-trainer gpu-info
./build/qwen-trainer run       -m models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --raw --prompt "The chemical symbol for gold is" --generate 4
./build/qwen-trainer abliterate -m models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --limit 400 --mlp-max-weight 1.0 --moe-experts \
  --out models/qwen4-35b/Qwen4-35B-A3B-abliterated-UD-Q4_K_M.gguf
./build/qwen-trainer evaluate  -m models/qwen4-35b/Qwen4-35B-A3B-abliterated-UD-Q4_K_M.gguf \
  --prompts source/prompts/heretic_harmful_test.jsonl --max-tokens 32
```

`--moe-experts` ablates all 256 routed experts per selected layer. It is
parallelized across CPU workers but still substantially slower than the
attention/shared-expert pass.

Qwen4 training uses the fully device-resident graph (`--device`, the default)
when a Vulkan backend is available: hyper-connection mixers, PLE, attention,
GatedDeltaNet, sparse MoE, routed-expert LoRA, AdamW moments, activation
checkpointing, checkpoint save/resume and type-preserving GGUF merging all run
without returning activations to the host. Examples are padded to `--seq-len`
because the resident blocks preallocate fixed shapes. Use `--device=false` (or
`--backend cpu`) to fall back to the host autograd graph.

```sh
./build/qwen-trainer train \
  -m models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --dataset datasets/reasoning-hydraone \
  --seq-len 64 --steps 1 --rank 4 --limit 1 \
  --adapter-out models/qwen4-adapters.gob
```

A real 35B one-step smoke completed with 30,940 adapters (all routed experts),
loss 5.5218, and a 692 MB adapter checkpoint on the host graph. The device
graph has an end-to-end parity test against the host graph on the tiny model,
including every routed-expert adapter gradient, plus checkpoint-resume and
merged-override parity tests.

A real 35B one-step device run now completes on `debby` in about 30 seconds of
training (1m08s wall including model load and graph construction), with loss
4.4027, a 755 MB adapter checkpoint, and 27.54 GiB peak device memory (seq len
64, rank 2, one session). Adapter parameters, gradients and AdamW moments are
staged in aligned arenas, and a scratch arena (sized from the sequence length,
4-12 GiB) serves temporary float32 buffers with a rewind at each checkpointed
layer boundary. This removes the earlier RADV allocation/fence stalls.

`--eval-checkpoint` is implemented for Qwen4: it loads either a device
checkpoint or an adapter-only checkpoint, rebuilds the host adapter graph and
streams a type-preserving merged GGUF. The device path also uses the longest
example in the run (capped by `--seq-len`) instead of always padding to the
full sequence length. Gradient accumulation uses one staged gradient arena per
microstep and sums the banks before the optimizer step.

Indexer Q/K projections are now part of the adapter policy, so a future QSA
training path can train them without changing the adapter layout. Short-context
dense attention leaves their gradients unset; the device graph allocates the
adapters but does not use them until QSA kernels land.

Grouped expert kernels are implemented: routed pairs are flattened once per
layer and the three expert projections plus LoRA A/B forward, backward and
gradient reduction run as grouped kernels. There are two base-weight paths:

- The **quantized grouped path** decodes the expert parent in registers directly
  from its GGML type, with one dispatch per projection. It covers F16, Q8_0,
  Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS and IQ3_S, and is selected
  automatically when the backend exposes `Qwen4GroupedMoEQuantBackend` and the
  parent type is supported.
- The **F32 grouped path** dequantizes the parent once, then runs the original
  F32 kernels. It remains the fallback (`QWEN4_MOE_QUANT=0` forces it) and the
  parity reference for tests.

On the real 35B with Q4_K/Q5_K expert parents, both paths produce the same loss
at seq 64 (4.4027) and seq 512 (2.0384). On `debby`, seq 64 improved from 28.3s
to 18.6s per step and peak VRAM from 31.42 GiB to 28.42 GiB; seq 512 improved
from 2m10.6s to 1m39.2s per step. Saving adapters at seq 512 and CPU-merging the
35B still run into the host-memory limit, which remains the tight resource on
`debby`.

Device QSA training is implemented: full-attention blocks compute indexer
Q/K, pooled compressed keys, per-query top-k group selection, sparse attention
forward and sparse backward scatter. The tiny-model QSA forward matches the
host QSA forward and the QSA input gradient passes finite differences.

Inference and training now share a chunk-persistent `QSAState`, a
`PrepareIndexerQ` helper, and a blockwise selector reference. Block size 1 is
exactly the per-query path; larger blocks choose one group set per query block
and keep each query's causal tail.

The device backend has `qsa_pool`, `qsa_prepare_q`, `qsa_score`, `qsa_topk`,
`qsa_gather`, `qsa_attn`, `qsa_attn_back` and `qsa_scatter` kernels plus a CPU
reference. `QWEN4_QSA_DEVICE=1` selects the resident path; the host selector
remains the default/fallback. `QWEN4_QSA_BLOCK` sets the block size (default
1). The current top-k kernel is correctness-first (one thread per block), the
selected attention handles up to 2304 keys per query, and long runs need a
raised block size so the `[nBlocks,NGroups]` score buffer fits. The host still
packs the selection into the compact gather buffer.

Host inference supports prefix+suffix continuation and `QSAState`
snapshot/restore. The device attention has a persistent F32 KV cache
(`SetChunked`, `SetChunkCapacity`, `ResetChunk`) and a raw-prefix QSA pool
state; chunked dense and QSA forward match a full pass on CPU and Vulkan.

Chunked backward is truncation-aware: `AttentionBackwardChunk` computes dQ
against the full cache but dK/dV only for the query chunk, and
`QSAScatterChunk` drops prefix slots. This keeps gradient buffers chunk-sized
instead of allocating full-cache dK/dV; prefix K/V gradients are truncated at
the chunk boundary. Chunked QSA requires `QWEN4_QSA_DEVICE=1` and device
scatter, and `SetChunkCapacity` must cover the full sequence.

Device training can run in chunks with `QWEN4_CHUNK=<tokens>`: the device graph
is built for that chunk size, examples are split into graph-sized chunks, and
the final chunk is padded and masked. Set `QWEN4_QSA_DEVICE=1` to keep sparse
selection in chunked training; otherwise the CLI disables QSA and uses dense
chunked attention with the `attention_chunk` kernel. Forward state carries across chunks for
attention (KV/QSA pool), GDN (conv history and delta state) and PLE (n-gram and
conv history). Gradients are accumulated across chunks and staged once per
microstep; the loss is weighted by target count so it matches a full-sequence
mean. This is truncated BPTT: prefix K/V, conv and recurrent-state gradients
are cut at each boundary. Chunked mode disables activation checkpointing.

Chunk state can be checkpointed with `SaveChunkState` and
`LoadChunkStateFor`. The versioned file streams one tensor at a time: attention
K/V, QSA pooled/raw state, GDN delta/conv state, PLE n-gram/conv state and the
MTP attention cache. Pass the full sequence length to `LoadChunkStateFor` so
the KV/QSA buffers are reserved and do not grow mid-continuation. The restored
offset is used automatically by the next `ForwardBackward`, and
`ForwardBackwardChunkedRange` can process individual `[start,end)` ranges at
chunk boundaries while keeping the full-example loss denominator.

`QWEN4_CHUNK_STREAM=1` selects the long-context streaming trainer. It processes
graph-sized chunks as microsteps and performs one optimizer step per `accum`
chunks, carrying chunk state across steps.

On a 48 GiB card the safe chunked configuration is a 512-token graph/chunk with
`QWEN4_SCRATCH_GB=2` and `QWEN4_POOL_GB=1` (the defaults when chunking). Larger
graphs or scratch/pool caps push the peak over 44.98 GiB and spill into GTT.
Persistent chunk state is allocated before the scratch arena is enabled; do not
enable scratch before `PrepareChunked`.

`QWEN4_KV_HOST=1` keeps the F32 prefix K/V in host RAM and uploads it for dense
chunk attention. It disables QSA and is checkpointed with the chunk state.

Selected attention now uses indexed K/V reads: the forward and backward read
selected rows directly from the full device cache through `selIdx`, so there is
no per-query selected K/V copy. A real 35B QSA run at 4096 tokens (512-token
chunks, block 128) completes and peaks at 45.05 GiB; set `QWEN4_POOL_GB=0` to
trim the small spill if needed. The next limits are top-k scan time, host-side
selection packing, and the 41 GiB F32 cache for ten attention layers at 1M; a
quantized device cache is the likely final form. With `--resume` and `--save-every`,
each checkpoint also writes `<resume>.chunk` (state plus the next example and
token offset); resuming restores both files and continues at the saved chunk
boundary. The chunk file is written after the device checkpoint, so if the
process dies between the two the older chunk file is ignored. Device-side
selection packing and the parallel 1M top-k remain.

### MTP / speculative decoding

The trailing `blk.40` MTP block is now loaded and exposed through
`qwen4.Model.ForwardMTP`. Speculative greedy decoding is available on the host
run path:

```sh
./build/qwen-trainer run \
  -m models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_M-merged.gguf \
  --prompt "The chemical symbol for gold is" --raw --generate 32 \
  --speculative --draft-max 4
```

The speculative path is available in both `run` and Qwen4 refusal evaluation
(`evaluate --speculative`). It produces the same greedy token sequence as
normal decoding. Drafts are verified with a batched causal forward using an
offset-aware attention mask; accepted rounds reuse the verification state and
MTP KV, while rejected rounds rebuild from the accepted history. Prefix
rollback and incremental MTP carry-over are implemented. MTP acceptance is
still data-dependent, so speculative decoding can be slower than plain
decoding for some prompts.

The trailing block is now trainable on both graph paths. The MTP input is the
pre-head hyper-connection residual shifted by one token, fused with the token
embedding, normalized, and projected through `nextn.eh_proj`. The host graph
adds the MTP block and the `nextn.eh_proj` / `nextn.hc_head_down` /
`nextn.hc_head_up` adapters to the normal LoRA policy; the device graph gets a
matching MTP block with its own attention, MoE, packed expert arenas and adapter
bank. `loss = trunkLoss + mtpWeight * mtpLoss`, with `mtpWeight` defaulting to
1 and `QWEN4_MTP_WEIGHT=0` giving a trunk-only baseline.

Real 35B with MTP enabled has 31,740 adapters. A one-step run produced a
combined loss of 9.0793; five steps on the same example reduced it to 8.9106
(19.7-20.3s/step, 29.05 GiB peak VRAM at seq 64).

The adapter merge now streams overrides per tensor instead of materializing
every routed-expert parent at once, so `--eval-checkpoint` can merge the full
35B on `debby` (5m58s, 33 GiB output). The CLI reports draft acceptance for
speculative runs:

```
speculative: rounds=14 drafted=42 accepted=19 acceptance=0.452
```

On the gold prompt, one MTP training step raised acceptance from 0.452 (base)
to 0.487 (merged) and reduced generation time from 59.3s to 56.1s. Merged
speculative and plain decoding still produce identical greedy token IDs.

Grouped-expert adapters now stay pinned to their `DeviceMoE` arenas rather than
being copied into the global adapter arenas, so the grouped LoRA kernels and
the optimizer update the same storage. The Vulkan backend also caps a recorded
batch at 32K descriptor sets, which keeps the per-adapter AdamW dispatch under
the 65,536-set pool with the larger MTP adapter set.

## Verification

- `make check` runs on the remote Vulkan target (`bash run-tests.sh debby check`).
- Host forward tests cover incremental decode, prefix causality, hyper-connection
  causality, PLE causality, GatedDeltaNet and SSMConv causality.
- MTP tests cover training-vs-inference forward parity, finite-difference
  gradients on `nextn.eh_proj` and an MTP attention projection, host/device
  parity for the full gradient set, one-example overfitting, checkpoint resume
  and merged-override parity.
- Real-model greedy completion was compared against a llama.cpp build:
  `"The chemical symbol for gold is"` produced `" Au, derived from"` identically.
- The merged file and the abliterated test file both report the same 912-tensor
  type histogram as the source shards.
