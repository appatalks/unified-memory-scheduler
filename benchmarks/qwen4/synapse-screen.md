# Qwen4 Synapse candidate screen

The PR #16 worktree was tested in an isolated loopback Synapse instance with a
temporary configuration directory and no installed profiles. The candidate was
upstream llama.cpp b12969, commit `74e7f44650e264c311e777cd894e24f9847dc050`;
the control was b11669, commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`.
The machine was a Ryzen 9 9950X, RTX 5070 Ti 16 GB and approximately 123 GiB
RAM. Trials used 4K context, F16 KV, automatic placement, a 1 GiB fit target,
8 generation and 16 batch threads, temperature zero, and one slot.

The ggml-org Qwen4-35B-A3B Q4_K_M model was the previously verified GGUF at
revision `139730111990ae9f6dee8c4660d15a3b7a127c95`, SHA-256
`064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`.
On b12969, the text arithmetic check returned the expected answer. Three
128-token requests on the same synthetic prompt, without an expert cache,
reported 76.46, 77.39 and 78.94 tok/s (median **77.39 tok/s**). This is a
single-prompt warm screen, not a sustained or general quality benchmark.
Synapse did not pass the available projector to the backend: the image
request failed with an explicit projector-needed error. A subsequent Synapse
change passed the matching BF16 projector explicitly, checked the backend's
activation marker, and passed the arithmetic and solid-red image API smokes.
Auto Tune completed a standard 4K trial with the projector. These checks do
not qualify general vision quality.

With the same screen settings, the existing and candidate backends yielded:

| Model | b11669 median | b12969 median |
| --- | ---: | ---: |
| Qwen3-Coder-30B-A3B Q4_K_M | 87.32 tok/s | 89.38 tok/s |
| Qwen3.8-Flash-Next abliterated IQ3_S | 30.89 tok/s | 32.22 tok/s |
| GPT-OSS-120B MXFP4 | 25.64 tok/s | 25.63 tok/s |

These are three 128-token requests per backend, one prompt, fixed control-first
order, not a counterbalanced regression study. The short arithmetic answers
passed, but generated text or reasoning differed between builds. No
full-vocabulary comparison was performed; numerical parity and non-regression
are not established. Qwen3.8 and GPT-OSS used low reasoning effort. Qwen3.8
explicitly rejected the initial `off` setting, which was not counted as a pass.

The initial Qwen4 Auto Tune attempt failed because its template rejected
`enable_thinking=false` together with `reasoning_effort=low`. A targeted
Synapse change retries only that explicit conflict with reasoning effort
`off`; other errors remain failures. With this change, the 4K standard
near-capacity anchor check passed and Auto Tune completed. Its native expert
cache trials reported allocation markers; the 14 GiB and 12 GiB requests ran
out of GPU memory. The selected 10 GiB trial reported 128.83 tok/s on Auto
Tune's separate prompt, versus 77.42 tok/s for its standard trial. These
adaptive-cache observations are not numerical qualification and must not be
promoted as a production recommendation without same-target parity and
cross-family validation.

## Full-vocabulary numerical gate

The same model file and explicitly positioned teacher-forced tokens were
compared at 16 positions using 2K context, F16 KV, 8 generation / 16 batch
threads and the same CPU backend variant. The gate requires every position
to have maximum absolute logit difference at most 0.01, relative L2 at most
0.001 and the same top token. Same-backend CPU self-controls passed 16/16
for all three models. Comparing b11669 with b12969:

| Model | Positions passing | Maximum relative L2 | Top-token differences |
| --- | ---: | ---: | ---: |
| Qwen3-Coder-30B-A3B Q4_K_M | 1/16 | 8.70% | 1 |
| Qwen3.8-Flash-Next abliterated IQ3_S | 1/16 | 6.17% | 0 |
| GPT-OSS-120B MXFP4 | 0/16 | 4.56% | 0 |

These are differences from the existing backend, not proof that either output
is more accurate. The strict gate and single prompt are not a calibrated
general quality assessment, but they prevent promotion of b12969 as a broadly
qualified replacement. The release and independently source-built b12969
passed the same gate at 16/16 Qwen3-Coder positions.
Disabling Flash Attention on both Qwen3-Coder builds still passed only 1/16
positions (maximum relative L2 7.71%); the cause is unresolved.

No MTP, Strata, broad vision, Windows or macOS build, or full-vocabulary
quality comparison was qualified here. The candidate has not
replaced the installed backend or become the Synapse default. Raw reports are
ignored locally because they contain machine paths and generated text.

## Current upstream bundle

The previously tested revision stopped resolving publicly. The current
ggml-org revision `06c1bf24df22f0045948928730f4ac8169a81f30` is a distinct
three-shard Q4_K_M model and Q8_0 projector, downloaded with consent and
verified against the publisher's SHA-256 values. The b11669 control rejected
its `qwen4` pre-tokenizer. The isolated b12969 Synapse candidate verified
projector activation and passed one arithmetic and one solid-red image API
smoke. Its three 128-token requests reported 71.49, 74.26 and 75.62 tok/s
(median **74.26 tok/s**) with the projector loaded. Auto Tune completed its
4K standard trial and reloaded the remembered projector-aware choice. These
are narrow smoke and single-prompt results, not cross-precision, general
vision, numerical-parity or sustained-performance qualification.

On the current Q4 model, b12969's CPU and fixed 10-GPU-layer placements each
passed a same-placement 16-position self-control. Their cross-placement
comparison passed 0/16 positions at the same strict gate, with a maximum
relative L2 difference of 10.61% and one top-token difference. The GPU layer
count was verified from the backend log. This is not the automatic placement
used for the throughput screen, and neither placement is a ground-truth
quality reference.
Disabling Flash Attention on both placements still passed 0/16 positions
(maximum relative L2 9.10%, one top-token difference), so that setting alone
did not resolve this screen's discrepancy.

A separate Linux/CUDA server was built from the pinned b12969 source commit
using GNU 14.2 and CUDA 13.1, then passed the same narrow Qwen4 text, image and
projector-aware Auto Tune checks through isolated Synapse. Its server SHA-256
was `b3f83aae26f5e0e31177b53de1abf72628a238f539a0c6df695a37f271f6d722`;
its CUDA plugin SHA-256 was
`5852bad618f85c9af676ca2f0d61848894a2114432c5a88803bf4a24fd2ac1dc`.
The build pulled a prebuilt UI asset labelled `latest`, so it is not a
reproducible production artifact. No installed backend was changed.

## Reproduction

`synapse_screen.py` starts an owned loopback Synapse instance with a temporary
configuration, requires explicit model/backend paths, and can test a projector
and Auto Tune. Its image smoke requires Pillow. `teacher-forced-logits.cpp`
must be compiled separately against each backend's matching source headers and
shared libraries; `compare_backend_logits.py` runs those probes with NumPy,
explicit CPU/GPU placement and a 4 GiB available-RAM / 512 MiB process-swap
guard. Raw logs and logits are private local outputs. The fixed thresholds are
a strict engineering screen, not independently calibrated quality limits.
