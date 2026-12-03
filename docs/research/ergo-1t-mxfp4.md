# Amazon Ergo 1.1T MXFP4: out-of-core MoE on one consumer GPU

Date: 2026-12-02. Status: local inference demonstrated in a standalone
llama.cpp research build. Further optimization is paused. No Synapse support
or production defaults were added.

## Question and answer

Can the official 626 GB MXFP4 Ergo checkpoint (1.1T total, 55B active
parameters) run accurately on this machine, and how should the work be
divided across GPU, CPU, RAM and SSD?

**Yes, at 0.392 tok/s mean decode without further weight quantization.**
The official [MXFP4 checkpoint](https://huggingface.co/Amazon-FMR/Ergo)
was converted to 33 GGUF shards for this test. Streaming routed experts
from SSD was a major cost. Strata-inspired sequential read-ahead improved
prefill in a short screen. A direct-I/O pool with background reads reached
0.423 tok/s versus 0.404 for its single-prompt control, but did not reduce
total elapsed time. Neither approach was qualified for release.

An experimental Q8_0 requantization of the dense weights made room for
more GPU layers and reached 0.590 tok/s (1.51x), but changed output
probabilities: KLD 0.0088 and 85.8% top-1 agreement in a bounded check.
It is not an official model variant or a Synapse option.

Machine: Ryzen 9 9950X (16 cores, 32 threads), 123 GiB RAM, RTX 5070 Ti
16 GB, Samsung 990 PRO NVMe (ntfs3).

## Backend

- Upstream llama.cpp `9ec9e1a60ba0d0a1f06d51e71c14abb46adf2470`,
  including [ggml-org/llama.cpp#33485](https://github.com/ggml-org/llama.cpp/pull/33485),
  built with CUDA sm_120.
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
  - `GGML_CPU_MOE_WILLNEED`, a [negative result](#io).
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
| `--no-op-offload` | Avoids copying large expert matrices to the GPU during prefill. |
| `-ngl 16` | Dense attention, shared expert and KV for 16 layers fit beside the compute buffer in 16 GB. |
| `-t 24` | Fastest in this machine's [thread screen](#threads). |

Division of labor:

| Tier | Holds |
|---|---|
| GPU | Dense weights for the first N layers, plus the KV cache. |
| CPU (24 threads) | Remaining dense layers and all routed MXFP4 experts. |
| RAM page cache | Hot experts. |
| SSD | Misses. |

## Measurements

### Placement and quantization

The initial placement screen used one prompt per run at `-t 24` unless noted.

| Config | Decode tok/s | Prefill tok/s |
|---|---|---|
| BF16 dense, `-ngl 16`, `-t 16` (baseline) | 0.38–0.40 | 0.55 |
| BF16 dense, `-ngl 16`, `-t 24` | 0.40 | 0.63 |
| Q8 dense, `-ngl 34` | 0.575 | — |
| Q8 dense, `-ngl 38` | 0.594 | 0.74 |
| Q8 dense, `-ngl 40` | OOM | — |

Matched run: five requests (code, math, prose, facts, and a repeat of code),
128 generated tokens per request. Each configuration loaded once and served
the requests serially via `/v1/chat/completions` with streaming, temperature
0, seed 1 and `cache_prompt=false`. Means below use the backend's reported
per-request rates. Read counts come from the server process, with prefill
approximated at the first response event. Evidence:
[ergo-1t-mxfp4-summary.json](../../benchmarks/results/ergo-1t-mxfp4-summary.json).

| Config | Decode tok/s, mean (range) | Prefill tok/s | SSD read per decode token | Peak RSS | Peak device VRAM |
|---|---|---|---|---|---|
| BF16 dense, `-ngl 16` (original precision) | **0.392** (0.372–0.413) | 0.598 | 6.39 GB | 113.69 GiB | 14,757 MiB |
| Q8 dense, `-ngl 38` (lossy experiment) | **0.590** (0.559–0.640) | 0.697 | 5.14 GB | 114.47 GiB | 15,779 MiB |

This is a throughput smoke test, not an answer-quality evaluation. The
fixed output budget includes reasoning tokens. On the original-precision
run, estimated prefill reads ranged from 378 to 495 GB per request. Both
loads took 32–34 s.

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

The PPL ratio for all-dense Q8 is 0.994, despite the lower top-1
agreement. The tested Q8 subsets had similar KLD and somewhat higher
top-1 agreement. Changes to top-k routing are one plausible explanation
for the divergence, not a proven attribution. Routed expert weights
were not requantized.

### Threads

| Threads | Decode tok/s | Prefill tok/s |
|---|---|---|
| 16 | 0.38 | 0.55 |
| 24 | 0.40 | 0.625 |
| 32 (SMT) | 0.098 | — |

Using all 32 logical threads was about 4× slower than using 24 in this
screen. This does not establish a general thread-count policy.

## Routing trace

Real model, 4 prompts × 64 tokens, using the `ergo_trace` callback.

- The hottest 10% of experts (56 GB) cover 51% of decode accesses.
- LRU expert hit rate at 32, 64 and 96 GB of cache: 39%, 56% and 67%.
- Consecutive tokens share 31% of their experts.
- For a block of B tokens, distinct experts relative to one token: 2.8× at
  B=4 and 4.5× at B=8.

About 18 GB of expert weights are touched per token in the trace. In the
separate original-precision benchmark, process-attributed physical reads
were 5.6–6.9 GB per decode token. At the observed traffic, sustaining
15 tok/s would require about 96 GB/s of storage reads before allowing for
compute. This is a bandwidth calculation for this workload, not a
hardware-independent ceiling.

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

Both are below the 0.40 baseline. Verification touches the union of the
block's selected experts. The routing trace's larger working set per
block illustrates why acceptance alone is not enough when experts are
on SSD.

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
The [DeepSeek V4.1 study](deepseek-v41-disk-inference.md) measured
2–4× losses for a user-space cache layered on top of mmap. The direct-I/O
prototype below instead bypassed page faults for routed expert reads.

### Strata-inspired read-ahead and direct I/O

[Strata's sequential read-ahead notes](https://github.com/Niko1221/Strata/blob/03bb4f48bad58361bd44a3a5b360fa20ab0de6a8/docs/DETAILS.md#linux-file-tier)
and SSD scheduling code informed these experiments. No Strata release was
used to run Ergo; the measurements are from a modified llama.cpp build.

These are exploratory runs on Linux 6.12, each on one 62-token chat
prompt about an autumn morning in a mountain village with 64 generated
tokens at temperature 0. Original-precision weights, one slot, 8K context,
16 GPU layers and 24 CPU threads were fixed. There was no OS cache purge.
SSD counters are whole-run partition deltas, including load, prefill and
decode; wall time includes server startup and shutdown. Treat differences
between individual runs as leads rather than stable estimates.

| Arm | Decode tok/s | Prefill tok/s | SSD reads (GB) | Mean read request (KiB) | Wall (s) |
|---|---:|---:|---:|---:|---:|
| Default mmap control (read-ahead screen) | 0.386 | 0.571 | 851 | 39 | 292 |
| Sequential advice, run 1 | 0.364 | 0.743 | 1065 | 51 | 305 |
| Sequential advice, run 2 | 0.391 | 0.778 | 960 | 51 | 274 |
| Random advice | 0.118 | 0.236 | 936 | 4 | 837 |
| Blocking populate, 1 MiB chunks | 0.314 | 0.583 | 836 | 119 | 332 |
| Sequential + blocking populate, 1 MiB | 0.275 | 0.814 | 982 | 120 | 324 |
| Sequential + blocking populate, 256 KiB | 0.240 | 0.740 | 1313 | 120 | 375 |
| Background mmap look-ahead, 8 I/O threads | 0.366 | 0.675 | 881 | 70 | 299 |
| Background mmap look-ahead + current op, 16 I/O threads | 0.359 | 0.685 | 868 | 87 | 301 |
| Sequential + background mmap look-ahead, 8 I/O threads | 0.249 | 0.762 | 1523 | 95 | 368 |
| Default mmap control (pool screen) | 0.404 | 0.603 | 860 | 40 | 283 |
| 60 GB direct-I/O pool, synchronous | 0.387 | 0.620 | 1009 | 124 | 358 |
| 60 GB direct-I/O pool, 8 I/O threads | 0.423 | 0.633 | 1002 | 123 | 331 |

- **Read-ahead:** sequential advice improved prefill by 30–36% against
  the screen's control, with no consistent decode gain and more physical
  reads. Blocking populate and mmap look-ahead did not improve decode.
- **Direct I/O:** the 60 GB clock-evicted pool served original expert
  bytes into RAM, with the background arm reading the next projection's
  selected experts early. It improved decode by 4.8% over its control,
  but read 142 GB more and took 48 s longer overall. The captured text
  excerpts matched the control in both completed pool runs; full token
  IDs and logits were not compared. The first synchronous attempt failed
  on a direct read; the 85 GB background arm was stopped during prefill
  and produced no final timing.
- **Attribution:** a separate mmap control showed file reclaim, major
  faults and TLB invalidations during generation. These were system-wide
  counters and do not establish how much latency came from reclaim versus
  SSD reads, CPU expert work or dense weight streaming. Larger read
  requests did not translate into a faster full request.

Keep the original-precision mmap configuration as the reference for
future work. The I/O prototypes are not included in the published patch,
and none of these experiments warrants a Synapse backend change.
