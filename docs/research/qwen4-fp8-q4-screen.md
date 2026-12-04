# Qwen4-35B-A3B: FP8, Q4, vision and MTP screen

Date: 2026-12-04 UTC. Status: **research-only, narrowly tested**. The official
FP8 checkpoint and upstream Q4 GGUF each passed one text and one image smoke.
Q4 MTP activated but its longer output differed from target-only decoding.
FP8 MTP was not tested. No Synapse backend, profile or default was changed.

The [sanitized evidence](../../benchmarks/results/qwen4-fp8-q4-screen-summary.json)
contains exact asset identities, per-run timings and the negative result.
Detailed local logs and generated text are not published.

## Host and artifacts

Ryzen 9 9950X, 123.48 GiB host RAM, RTX 5070 Ti 16 GB; tested model files
were on a local ext4 SATA SSD. The recently recovered WD NVMe and the dirty
Samsung NTFS volume were not used for these tests.

| Asset | Revision and integrity |
| --- | --- |
| [Qwen FP8 Safetensors](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | 55 files, 60.20 GB total; every file verified against its published content identity |
| [ggml-org Q4 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/139730111990ae9f6dee8c4660d15a3b7a127c95) | 36.01 GB base, 0.90 GB BF16 vision projector and 1.29 GB Q4 MTP head; each SHA-256 verified |

The FP8 path used pinned Transformers commit
`e5f7ee364564d7ab48ae13507bbbb7bd4326fbda` and the CUDA FP8 kernel at
`d46ff509c2cad46f4390ca41fe9d7dcbb1559d92`. The Q4 path used the isolated
official llama.cpp b12969 CUDA build, commit
`74e7f44650e264c311e777cd894e24f9847dc050`, with its release archive
SHA-256 recorded in the evidence.

## FP8: text and vision smoke

The original FP8 weights remained quantized. The PLE table and 40 expert
layers were confirmed `float8_e4m3fn`, with whole-model dequantization
disabled. The compatibility prototype keeps expert tensors on CPU and copies
each full layer's FP8 tensors to CUDA on every forward; selected projections
use the pinned CUDA FP8 kernel, which dynamically quantizes activations.
CPU parameters are restored after each layer. This is not a tuned engine.

| Check | Result | Output tokens, including stop | Decode observation |
| --- | --- | ---: | ---: |
| `17 * 23`, integer only | `391` | 4 | 0.366 tok/s |
| Synthetic solid-red image, dominant color | `red` | 2 | 0.365 tok/s |

The first request staged 128.88 GB of expert tensors across 160 layer calls;
the image request staged 64.44 GB across 80 calls. The tiny output lengths
and intentionally inefficient staging make these observations unsuitable as
an FP8 throughput benchmark or a comparison with Q4. Peak observed process
RSS was 101.82 GB, with zero observed process swap; peak CUDA allocation was
1.08 GB. RSS includes file-backed pages and is not additive to the OS cache.

The pinned Transformers implementation ignores the checkpoint's MTP tensors.
**FP8 MTP was not tested**. No FP8/BF16 numerical parity or broad quality
claim follows from the smoke tests.

## Q4: MTP activation is not equivalence

The separate llama.cpp backend loaded the verified BF16 vision projector for
both modes, with 4K context, 10 GPU layers, F16 KV, 8 generation / 16 batch
threads and one slot. Both modes answered the integer and solid-red image
checks correctly. The MTP mode had its context initialization marker and
actually drafted tokens: 6 proposed / 1 accepted for arithmetic, and
3 proposed / 0 accepted for the image request. This confirms activation,
not numerical equivalence.

For a single 63-token CPU-cache explanation prompt, with temperature 0,
seed 1, prompt caching off and exactly 128 generated tokens:

| Mode | Decode tok/s, 3 runs | Median tok/s | Median full request |
| --- | --- | ---: | ---: |
| Target-only | 19.06, 19.32, 20.11 | **19.32** | 7.48 s |
| MTP | 24.10, 24.81, 24.86 | **24.81** | 6.01 s |

MTP proposed 182 and accepted 66 tokens in each chat request. The measured
median decode rate was 28.45% higher, but **all three MTP outputs differed
from target-only**. A separate native `/completion` token-ID check first
diverged at zero-based index 107 of 128. These observations do not identify
the cause or establish which answer is more accurate. They block an
accuracy-preserving MTP claim and production promotion.

The throughput screen used one prompt and a fixed target-only-then-MTP order,
without bracketed controls. Its numbers are a technical lead, not a general
speed guarantee. The native token check is not a full-vocabulary logit test.

## Remaining gates

- Diagnose Q4 MTP with same-placement, teacher-forced full-vocabulary
  comparisons and matched controls before promoting it.
- Test official FP8 MTP only with a runtime and placement that actually
  execute the original FP8 checkpoint on the available hardware.
- Separately qualify broader text, coding, tool calls, vision/video,
  near-capacity inputs, concurrency and other platforms.
- Do not infer cross-format speed or quality from these different backends,
  placements and short workloads. No hybrid engine was qualified.
