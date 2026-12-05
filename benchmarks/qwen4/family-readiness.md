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

## Official FP8: compact native intake blocked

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
No converted FP8 model was written in that automatic-precision experiment,
and the original checkpoint was not modified. Existing Transformers FP8 research measurements must not be
presented as native Synapse measurements.

Native FP8 needs a validated exact representation and execution path for
these block scales. Merely changing the installer pin cannot provide it.
Likewise, enabling an experimental Strata pack does not resolve its prior
numerical failures.

## Precision-controlled coefficient references

Subsequent, default-off research separates unchanged coefficients from
execution precision. These results do not qualify ordinary F16 KV,
Flash Attention, MTP, Strata, or the previously measured acceleration gains.

The unmodified upstream converter produced a canonical BF16 candidate of
111,092,612,544 bytes and 882 tensors. Its native control matched the older
BF16 conversion exactly; repacking was not the cause of that discrepancy.
A complete source-tensor audit remains necessary.

With explicit storage consent, the official FP8 checkpoint was decoded into
a **222,083,276,576-byte F32 compatibility candidate**. Exhaustive checks of
2,015,233 scale values, 522 unique scales and every finite E4M3FN encoding
prove that each scale-times-encoding product is exactly representable in F32.
Separate bulk and dense audits cover all 1,022 converted tensors, including
30,720 routed expert matrices and all 128 PLE parts. This is neither compact
native FP8 storage nor the original runtime's dynamic FP8 activation
quantization; it preserves the decoded coefficient values.

The candidate precision controls use F32 KV with Flash Attention disabled.
CPU matrix inputs are F32 rather than implicitly rounded to BF16 or an
activation quantization. CUDA uses coefficient-preserving F32 cuBLAS with
pedantic math; graph fusions that could bypass this dispatch are disabled.
CPU packed accelerators are also disabled because they bypass the selected
dot-product traits. Quantized CPU tiled/llamafile paths cannot run with the
reference F32 input contract. CUDA recurrent MMA is disabled in this profile
because it approximates F32 inputs with two BF16 components.
Original stored weights are not changed by either
execution control.

The initial Q4 CPU coefficient-reference comparison was itself incomplete:
its routed experts still used `CPU_REPACK`. A first-layer trace exposed
approximately 1.2% relative L2 differences at the expert gate/up projections,
despite preceding tensors agreeing to approximately one part per million.
Do not interpret that failed comparison as evidence against an independently
verified coefficient-preserving CUDA matrix operation.
The subsequent 128-token CPU Q4 prefill also exposed a tiled-kernel contract
mismatch: it failed all 128 positions, with maximum absolute difference
26.38. Disabling that ineligible quantized path restored all three prompts
to the unchanged gate. Both failures are retained as negative findings.

With both bypasses controlled and the original numerical gate unchanged
(maximum absolute difference 0.01, relative L2 0.001, identical top token):

| Candidate | Reference and scope | Result |
| --- | --- | --- |
| Q4_K_M, CUDA 1 GiB cache | CPU original Q4 coefficients; three real 128-token prompts | 384/384 positions pass |
| Q4_K_M, CUDA 4 GiB cache | Same CPU reference and prompts | 384/384 positions pass |
| Q4_K_M, CUDA 1 GiB cache, 32-token prefill | Same single-token CPU reference and prompts | 384/384 positions pass |
| Canonical BF16, CPU | Independent original BF16 coefficients with F32 arithmetic; three real 128-token prompts | 384/384 positions pass |
| Canonical BF16, CUDA 1 GiB / 6 GiB caches | Same original-coefficient reference and prompts | 384/384 positions pass per capacity |
| Canonical BF16, CUDA 6 GiB cache, 32-token prefill | Same single-token original-coefficient reference and prompts | 384/384 positions pass |
| Exact-decoded FP8 F32, CPU | Independent original FP8 coefficients with F32 arithmetic; three real 128-token prompts | 384/384 positions pass |
| Exact-decoded FP8 F32, three GPU layers, 1 GiB / 4 GiB caches | Same original-coefficient reference and prompts | 384/384 positions pass per capacity |
| Exact-decoded FP8 F32, three GPU layers, 4 GiB cache, 32-token prefill | Same single-token original-coefficient reference and prompts | 384/384 positions pass |
| Q4_K_M, CPU, 128-token prefill | Same CPU coefficient reference and all three prompts | 384/384 positions pass |
| All three formats, CUDA, 128-token prefill | First prompt's coefficient reference | 128/128 positions pass per format |
| BF16 and exact-decoded FP8 F32, CPU, 128-token prefill | First prompt's original-coefficient reference | 128/128 positions pass per format |

The Q4 maximum absolute difference across these controls is below 0.000042.
The BF16 maximum is below 0.000046; decoded FP8 is below 0.000035.
The 128-token-prefill captures include one additional native continuation
token; only the 128 reference positions are scored. These are bounded
numerical screens, not a complete installed-app, generation, vision,
cross-family, or cross-platform qualification. No new timing gain is claimed.
The precision patch is private research and has not replaced the installed
backend or changed Synapse defaults.

An initial 384-position original-FP8 reference attempt was stopped by the
unchanged 512 MiB process-swap guard while other full-model probes overlapped.
It had not completed all positions and is not a numerical qualification
result. Full-model reference runs must be serialized; the guard is not
relaxed to obtain a pass.

Initial additional MoE-family screens compare CPU coefficient arithmetic
against three CUDA layers and a 1 GiB cache, with the same F32 KV/Flash-off
controls and fixed IDs 1–16. Qwen3-Coder-30B-A3B, many-expert
Qwen3.8-Flash-Next IQ3_S, and GPT-OSS-120B MXFP4 each pass 16/16 positions.
Qwen3.8 initially refused unsupported IQ3_XXS/IQ2_S storage; the reference
decoder coverage was extended and independently tested before retrying.
These screens are not cross-family performance or comprehensive quality
qualification.

The default-off Q4 CUDA capture remains bit-exact to its retained baseline.
Fourteen focused Python tests, CPU coefficient-dot checks and CUDA ordinary/
indexed matrix checks pass. The isolated
[default-off backend patch](../../third_party/patches/llama-b12969-coefficient-f32-experimental.patch)
applies cleanly to upstream `74e7f44650e264c311e777cd894e24f9847dc050`;
its SHA-256 is
`67a86d62279ee2d0ba2c80c1928652178d7b5e73d4966f74a100cc2b3c3d1bc6`.
Do not apply the separate b11669 hybrid patch to this source.

The [path-sanitized per-position evidence](precision-results.json) includes
the exact final patch's three-prompt CUDA controls, all three CPU Q4
large-prefill controls, final cross-family screens, baseline-preservation
result, original-reference hashes, prompts, token IDs, and retained negative
findings. It explicitly records that production readiness and new
performance gains have not been established.

The reference tools use Torch 2.14.1 and Transformers source
`e5f7ee364564d7ab48ae13507bbbb7bd4326fbda`, eager attention/experts,
local-only checkpoint loading, F32 activations, and unchanged original
coefficient storage. `f32_reference.py` now includes its verified PLE
loading helpers; the three helper functions are AST-identical to the
legacy implementation used for the recorded reference captures.
`--helpers` remains optional for reproducing those legacy captures.
BF16 requires the complete verified PLE replica directory and a native
verification report, not a path to the raw table file. FP8 requires its
checkpoint-bound exact-decoding proof. Feed the same explicit token IDs to
both the native probe and reference, and reset the cache between prompts.

## Setup implications

The public standard/backend installation still requires a deliberate
Qwen4-capable backend update; the separately pinned b11669 hybrid patch must
not be applied blindly to b12969. No backend installation pin or global
engine default was changed in this follow-up. Out-of-the-box support for
all three precision formats remains incomplete.
