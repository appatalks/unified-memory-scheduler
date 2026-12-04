# Installed Synapse Qwen4 qualification follow-up

## Installation and scope

Synapse 0.3.0rc1 was rebuilt from application commit
`8154161051a95d419d40189365e304a52d0cc0a2` and reinstalled with the user's
consent. Previous application, launcher, installation receipt and configuration
were backed up. A private copy of the previously built b12969 candidate,
commit `74e7f44650e264c311e777cd894e24f9847dc050`, was configured explicitly.
The old hybrid backend was not overwritten. The candidate is not a generally
qualified production default.

The Qwen4 Q4_K_M model is ggml-org revision
`06c1bf24df22f0045948928730f4ac8169a81f30`. Its three model shards were
previously downloaded with consent and SHA-256 verified. These tests do not
re-quantize weights, skip experts, enable drafting or use Strata. The BF16
and FP8 Transformers checkpoints are not served by this Synapse GGUF path.

## Matched installed-app throughput

Both arms used the actual installed Synapse archive and installed candidate,
with temporary configuration directories for the benchmark. Settings were
16,384 context, F16 KV, 8 generation / 16 batch threads, automatic placement,
1,024 MiB fit target, temperature zero, seed one and prompt caching disabled.
The machine was a Ryzen 9 9950X, RTX 5070 Ti 16 GB and approximately 123 GiB
RAM. The projector was not loaded: these are text-only timings.

Standard automatic placement was compared with the same backend's native
10 GiB expert cache. The order was standard, cache, cache, standard, standard,
cache. Each load ran five short answer checks followed by three distinct
generation prompts, each required to produce exactly 512 tokens. The prompts
covered CPU caches, work queues and databases. There were nine timed requests
per arm, 9,216 generated timing tokens in total, and 30/30 answer checks passed.
Every cache arm confirmed allocation and F16 cache activation through Synapse.

| Arm | Median decode | Gain over Standard |
| --- | ---: | ---: |
| Standard automatic placement | 73.30 tok/s | - |
| Native expert cache, 10 GiB | 112.71 tok/s | +53.8% |

These are medians over all nine requests per arm, not an average of per-load
medians. Every load starts with a fresh backend/cache; later requests have a
warmed expert cache. This is a bounded multi-prompt test, not a sustained-speed,
long-context, image or general answer-quality guarantee. Decode timings exclude
model loading, prompt processing and HTTP overhead.

## Numerical qualification

The existing strict gate was retained: maximum absolute logit difference
at most 0.01, relative L2 at most 0.001 and the same top token at every
teacher-forced position. All comparisons used matching tokens and the same
installed backend, 2K context and F16 KV. GPU layer counts and native cache
allocations were verified from backend logs.

| Qwen4 comparison | Positions passing | Maximum relative L2 |
| --- | ---: | ---: |
| CPU experts without cache vs 10 GiB GPU expert cache, same non-expert placement | 0/16 | 10.53% |
| 1 GiB vs 10 GiB GPU cache, initial prompt | 16/16 | 0 |
| 1 GiB vs 10 GiB GPU cache, 32-token prefill and continuation | 128/128 | 0 |
| 1 GiB vs 10 GiB GPU cache, held-out application text | 256/256 | 0 |
| 1 GiB vs 10 GiB GPU cache, held-out research text with 64-token prefill | 256/256 | 0 |

The three longer cache-capacity comparisons total 640 exactly matching
full-vocabulary positions. This supports cache-capacity invariance on these
Qwen4 cases, but does not resolve the CPU/GPU arithmetic difference or
establish which result is more accurate. It does not turn the throughput gain
into a qualified production recommendation.
The longer inputs were the Synapse README and application notes at application
commit `8154161051a95d419d40189365e304a52d0cc0a2`, and the earlier
`synapse-screen.md` report at research commit
`7506335a88185ac216a09894fbccce51ef1b5d5d`.

The same 128-position cache-capacity check was repeated on the required other
families, using a 32-token prefill and 1 GiB vs 4 GiB cache:

| Model | Positions passing | Maximum relative L2 |
| --- | ---: | ---: |
| Qwen3-Coder-30B-A3B Q4_K_M | 128/128 | 0 |
| Qwen3.8-Flash-Next abliterated IQ3_S | 32/128 | 15.26% |
| GPT-OSS-120B MXFP4 | 105/128 | 0.56% |

These failures block a blanket cache/backend default across MoE families.
The cause remains unresolved. No threshold was relaxed, failed case discarded
or speculative speedup substituted. MTP, Strata and broad vision qualification
remain blocked.

## Approved local settings and vision mode

The user explicitly selected the faster experimental text configuration while
these limitations were explained. Actual installed-app Auto Tune completed
nine 16K trials. Standard and the fitting cache arms passed the 14,344-token
anchor-retrieval probe. The 14, 12 and 11 GiB cache trials failed GPU allocation;
10 GiB was selected and remembered. Its separate short hash-table generation
probe reported 129.16 tok/s versus 75.86 tok/s for Standard; these are not the
multi-prompt table measurements.

The local saved choice is Qwen4 Q4, Automatic, 16K context, F16 KV and a
10 GiB native cache. The launcher's startup policy bypasses discovery of the
old incompatible hybrid profile; the saved model's Automatic selection still
loads its measured native-cache winner. The previous installation/profile
remains backed up. No global installer or production backend default changed.

At 16K, a separate Standard/projector mode correctly identified solid red,
green and blue images through the installed OpenAI-compatible API. No native
expert cache was active in that mode. The remembered text configuration was
then restored. A fresh installed-app restart reloaded the measured 10 GiB
choice, verified cache activation and passed arithmetic. The owned test server
and backend were stopped gracefully; models are not automatically loaded at
application startup.

## Tools and retained evidence

`matched_installed_screen.py` orchestrates the alternating installed-archive
tests. The expanded `teacher-forced-logits.cpp` and
`compare_backend_logits.py` support same-backend CPU-expert placement,
explicit cache capacities, longer teacher-forced sequences and multi-token
prefill. Probe source must match the candidate backend headers/libraries.
The comparison tests cover changed logits, different tokenization, long
capture reading and truncation.

Raw logs, timings, answer text and logits remain ignored local evidence;
they contain installation paths and are not release assets. This report
records both the speed result and the unresolved numerical gates.
