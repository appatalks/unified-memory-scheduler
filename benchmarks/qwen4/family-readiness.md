# Qwen4 family readiness follow-up

This follow-up distinguishes the Q4 GGUF, the original BF16 checkpoint and
official FP8 checkpoint. It does not promote an unqualified backend or
substitute Q8 weights for FP8.

## Correcting the cross-family cache controls

The earlier Qwen3.8 1 GiB/4 GiB comparison did not keep execution coverage
constant. The 1 GiB log explicitly reports two expert groups with zero
cache slots and two warnings that layers are not cached. The 4 GiB arm
caches those groups. The first 32 prefill positions match; divergence begins
at the first single-token continuation.

The GPT-OSS control also changes execution eligibility during its 32-token
prefill: the small bank has 80 expert slots, while the larger bank has 323.
The backend's cache lookup can serve a batch only when its slots accommodate
the selected experts. The small arm has no large-batch cache statistics;
the large arm does. This identifies a confound, not a proof that every
numerical difference is harmless.

With the same backend and explicitly matched controls:

| Model | Cache capacities | Prefill | Full-vocabulary result |
| --- | --- | ---: | --- |
| Qwen3.8-Flash-Next abliterated IQ3_S | 2 GiB / 4 GiB, all expert groups cached | 1 | 128/128 positions exactly equal |
| Qwen3.8-Flash-Next abliterated IQ3_S | 2 GiB / 4 GiB, all expert groups cached | 32 | 128/128 positions exactly equal |
| GPT-OSS-120B MXFP4 | 1 GiB / 4 GiB | 1 | 128/128 positions exactly equal |

These are additional controls, not replacements that erase the earlier
failures. The larger-prefill arithmetic differences and CPU/GPU differences
remain separate qualification work. No numerical threshold was relaxed.

The proposed Synapse guard rejects an explicit partial-cache warning even
when the backend subsequently reports a nonzero allocation. The research
capture tool likewise refuses to classify a partial-cache arm as a matched
GPU-cache control. The guard follows backend facts, not model names.

## Original BF16: native intake

The original Qwen BF16 checkpoint revision is
`c06f0c19d9411aba77f8d5948f69ae825c7161cb`.
Its existing research GGUF is 111,092,620,704 bytes with SHA-256
`f6c0b012101bff09402dd4428ef40a192ead9d92af34e24f181f29d5324891fd`.
A complete precision inventory finds 698 BF16 and 324 F32 tensors, with
no F16 or quantized tensors. Prior verification covers selected source
tensors, the complete PLE table and architecture/tokenizer metadata; it is
not yet a complete every-tensor conversion audit.

Unlike the earlier Strata prototype, this intake uses ordinary upstream
llama.cpp b12969 through Synapse. At 4K, both Standard and a 6 GiB native
expert cache passed five arithmetic, sorting, logic and code-answer smokes.
The cached arm also completed three 128-token generation prompts.

A matched 16K/512-token test subsequently ran the same alternating
Standard/cache order and three generation prompts as the Q4 benchmark:
nine timing requests per arm, plus 30 short answer checks. All completed.
Standard's median was **18.80 tok/s** and the 6 GiB cache median was
**15.27 tok/s**, a **18.8% regression**. This tested cache is not a BF16
recommendation or an exhaustive bank-size search. No projector or MTP was
loaded in either arm. The CPU/GPU, conversion and reference limitations
below still apply.
A separate 8 GiB-cache pilot used the same 16K context and three 512-token
generation prompts. It fit, passed the five answer smokes, and reported
15.33, 16.76 and 16.81 tok/s (median 16.76). This single-load pilot also
does not beat the measured Standard median, but is not part of the
nine-request table comparison.

An independent 16-position comparison uses the retained original
Transformers BF16 reference with input IDs 1 through 16 and reference SHA-256
`a91771d11344e8ab43c671e66b1bdad8c96040ca8a3d855c16af7c556c27a4ee`.
The native CPU BF16 GGUF fails the existing strict gate at all 16 positions:
maximum relative L2 is 20.83%, with one top-token difference. The reference
uses a 12 GiB GPU-weight budget, so this is not a matched-arithmetic
placement comparison. It is nevertheless unresolved evidence, not a
qualification pass.

## Official FP8: exact native intake blocked

The official FP8 checkpoint revision is
`4d35041fcd017a5608bd83bb65388757919d029c`.
The unmodified converter at backend commit
`74e7f44650e264c311e777cd894e24f9847dc050` was invoked with automatic output
precision, no MTP and dry-run mode. It refuses the original blocked FP8
expert scales:

```text
FP8 weight 'model.layers.0.mlp.experts.0.gate_proj.weight' has an unsupported
block/group scale (scale shape [4, 16], weight shape [512, 2048]);
only per-tensor or per-output-channel scales are supported.
```

The source stores 128-by-128 block scales. The converter's proposed
`--fp8-as-q8` workaround is a different quantization and was not used.
No converted FP8 model was written and the original checkpoint was not
modified. Existing Transformers FP8 research measurements must not be
presented as native Synapse measurements.

Native FP8 needs a validated exact representation and execution path for
these block scales. Merely changing the installer pin cannot provide it.
Likewise, enabling an experimental Strata pack does not resolve its prior
numerical failures.

## Setup implications

The public standard/backend installation still requires a deliberate
Qwen4-capable backend update; the separately pinned b11669 hybrid patch must
not be applied blindly to b12969. No backend installation pin or global
engine default was changed in this follow-up. Out-of-the-box support for
all three precision formats remains incomplete.
