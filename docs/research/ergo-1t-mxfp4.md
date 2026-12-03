# Amazon Ergo 1.1T MXFP4: out-of-core MoE on one consumer GPU

Date: 2026-12-02. Status: support, load fixes, placement, thread, speculative
and I/O screens are complete, along with a lossy Q8-dense opt-in. Synapse
integration is pending.

## Question and answer

Can the official 626 GB MXFP4 Ergo checkpoint (1.1T total, 55B active
parameters) run accurately on this machine, and how should the work be
divided across GPU, CPU, RAM and SSD?

**Yes, accurately, at about 0.4 tok/s decode.** That is the measured ceiling
for exact inference here. Decode is limited by SSD bandwidth for routed
experts that miss the page cache, not by compute. None of the following
moved it beyond noise: speculative decoding (DSpark), madvise prefetch of
selected experts, or more threads. Placing more dense layers on the GPU is
the only lever that helped. Quantizing the dense weights to Q8_0 frees the
VRAM for that and reaches 0.59 tok/s (+48%), but it is lossy: KLD 0.0088
and 86% top-1 agreement. It may only ship as an explicit opt-in.

Machine: Ryzen 9 9950X (16C/32T), 126 GB RAM, RTX 5070 Ti 16 GB, model on a
Samsung 990 PRO (ntfs3).

## Backend

- Upstream llama.cpp master `9ec9e1a`, which includes Ergo support from
  ggml-org/llama.cpp#33485, built with CUDA sm_120.
- Patch: [llama-9ec9e1a-ergo-out-of-core.patch](../../third_party/patches/llama-9ec9e1a-ergo-out-of-core.patch)
  (SHA-256 `54a353b7fc67447da0a79e732b382006610ecb231e97534059885afe4120e573`).
  It has two changes:
  1. **Loader prefetch budget** (`llama-model-loader.cpp`). When the model
     files exceed physical RAM, only the leading files are prefetched, up to
     RAM/2. Without this, load-time readahead of 626 GB evicts everything and
     loading takes many minutes.
  2. **`t_layer_inp` capture in `models/ergo.cpp`**. Ergo never recorded
     per-layer inputs, so feature-consuming speculators (DSpark/EAGLE)
     asserted `layer input tensor is null`. This is an upstream bug fix.
- Not shipped:
  - `GGML_CPU_MOE_WILLNEED`, a negative result (section 6).
  - The `LLAMA_DRAFT_NANCHECK` debug hook.

## Required flags and recommended placement

```
llama-server -m Ergo-MXFP4-00001-of-00033.gguf --cpu-moe --no-repack \
  -ngl 16 --no-op-offload -c 8192 -t 24 -np 1
```

Why each flag:

| Flag | Reason |
|---|---|
| `--cpu-moe` | 575 GB of routed experts stay in mmap on the CPU. |
| `--no-repack` | Repacking would copy every expert into anonymous memory. |
| `--no-op-offload` | Without it, prefill uploads every expert matrix to the GPU per batch, so out-of-core prefill never finishes. |
| `-ngl 16` | Dense attention, shared expert and KV for 16 layers fit beside the compute buffer in 16 GB. |
| `-t 24` | Best measured thread count (section 5). |

Division of labor:

| Tier | Holds |
|---|---|
| GPU | Dense weights for the first N layers, plus the KV cache. |
| CPU (24 threads) | Remaining dense layers and all routed MXFP4 experts. |
| RAM page cache | Hot experts. |
| SSD | Misses. |

## Measurements

### Placement and quantization

All rows are single-prompt decode at `-t 24` unless noted.

| Config | Decode tok/s | Prefill tok/s |
|---|---|---|
| BF16 dense, `-ngl 16`, `-t 16` (baseline) | 0.38–0.40 | 0.55 |
| BF16 dense, `-ngl 16`, `-t 24` | 0.40 | 0.63 |
| Q8 dense, `-ngl 34` | 0.575 | — |
| Q8 dense, `-ngl 38` | 0.594 | 0.74 |
| Q8 dense, `-ngl 40` | OOM | — |

Final matched run: five prompts × 128 generated tokens each (code, math,
prose, facts, and a repeat of code), `-t 24`. Evidence:
[ergo-1t-mxfp4-summary.json](../../benchmarks/results/ergo-1t-mxfp4-summary.json).

| Config | Decode tok/s, mean (range) | Prefill tok/s | SSD read per decode token | Peak RSS | VRAM |
|---|---|---|---|---|---|
| BF16 dense, `-ngl 16` (lossless) | **0.392** (0.372–0.413) | 0.598 | 6.39 GB | 113.7 GiB | 14.8 GB |
| Q8 dense, `-ngl 38` (lossy opt-in) | **0.590** (0.559–0.640) | 0.697 | 5.14 GB | 114.5 GiB | 15.8 GB |

Q8 dense is 1.51× faster. Both configs gave coherent, correct answers (for
example, the math prompt's 6:10 pm). Prefill read 380–495 GB per prompt.
Load took 32–34 s.

### Quality of Q8 dense (lossy)

Run with `llama-perplexity --kl-divergence`, 2 chunks × 256 tokens, against
BF16 logits.

| Variant | KLD | Top-1 agreement |
|---|---|---|
| Noise floor (BF16, `-ngl 10` vs 16) | 0.000027 | 99.2% |
| Q8 all dense weights | 0.0088 | 85.8% |
| Q8 layers, BF16 output head | 0.0073 | 91.7% |
| Q8 shared expert only | 0.0083 | 93.3% |
| Q8 attention only | 0.0084 | 93.3% |

The PPL ratio for all-Q8 is 0.994, so the quality loss does not show in
perplexity. Any Q8 subset gives about the same KLD. Small weight errors flip
top-k routing decisions, and a flip changes which experts run, which
amplifies the error. Q8 subsets therefore buy no quality and cost speed, so
the only lossy candidate is all-dense Q8. Expert weights are never altered.

### Threads

| Threads | Decode tok/s | Prefill tok/s |
|---|---|---|
| 16 | 0.38 | 0.55 |
| 24 | 0.40 | 0.625 |
| 32 (SMT) | 0.098 | — |

Using SMT threads collapses throughput by 4×, so the thread count must be
derived from physical cores, not logical CPUs.

## Routing trace

Real model, 4 prompts × 64 tokens, using the `ergo_trace` callback.

- The hottest 10% of experts (56 GB) cover 51% of decode accesses.
- LRU expert hit rate at 32, 64 and 96 GB of cache: 39%, 56% and 67%.
- Consecutive tokens share 31% of their experts.
- For a block of B tokens, distinct experts relative to one token: 2.8× at
  B=4 and 4.5× at B=8.

About 18 GB of experts are touched per token, and roughly 7 GB of that
misses RAM (measured 5.6–6.9 GB read per decode token). At the SSD's effective
3.4 GB/s that alone accounts for the decode time.

## Speculative decoding (DSpark)

The official DSpark draft (converted to BF16 and Q8_0) loads after the
`t_layer_inp` fix. Two more things are required:

- **`-ctkd bf16 -ctvd bf16`.** Ergo's residual stream reaches about 4e8 and
  draft V values about 7.7e4, which overflow the default F16 draft KV cache
  to inf, so every draft logit is NaN and acceptance is 0%. The weights were
  verified clean.
- **`-ngl 14` for a CPU draft.** The draft context still reserves about
  1 GB of CUDA buffers.

| Draft max | Acceptance | Mean accepted | Decode tok/s |
|---|---|---|---|
| 8 | 25% | 2.71 | 0.14 |
| 3 | 82% | — | 0.37 |

Both are below the 0.40 baseline. Verifying a block reads the union of its
tokens' experts (2.8–4.5× one token), and decode is bound by expert bytes,
so speculation cannot win until experts sit in fast memory. Keep DSpark for
a future configuration where they do.

## I/O

During decode the SSD is 93% busy at 3.4 GB/s with an average request of
24 KB (`read_ahead_kb` and `max_sectors_kb` are both 128). Synthetic
17.8 MB expert-slice reads:

| Method | GB/s |
|---|---|
| Page faults | ~4.2 |
| `MADV_WILLNEED` | ~4.2 |
| `O_DIRECT` | 4.9–5.8 |

`GGML_CPU_MOE_WILLNEED`, which madvises selected experts at
`MUL_MAT_ID`, was A/B tested at 0.379/0.383 vs 0.384/0.386 tok/s: noise.
A user-space expert cache layered over mmap is not retried, because
[deepseek-v41-disk-inference.md](deepseek-v41-disk-inference.md) measured
2–4× losses for that design. The remaining headroom is about 1.5× from
O_DIRECT-style large reads, an engine change still to be designed.

Prefill of any prompt longer than ~50 tokens touches nearly every expert
(about 424 GB read for a short coding prompt), so time to first token is
minutes, not seconds.

## Recommendation for Synapse

1. Ship the loader prefetch budget and the `ergo.cpp` fix with an
   Ergo-capable backend pin.
2. Detect the out-of-core case from GGUF metadata and file size versus RAM,
   never from the model name. In that case apply `--cpu-moe --no-repack
   --no-op-offload`, use physical-core threads, and derive `-ngl` from free
   VRAM.
3. Keep Q8 dense strictly as a labeled lossy opt-in, quoting the KLD above.
4. Do not enable speculation for out-of-core MoE.
