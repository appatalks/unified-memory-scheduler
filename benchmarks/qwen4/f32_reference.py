"""Capture original BF16/FP8 coefficients with explicit CPU reference arithmetic."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
from types import MethodType

from save_json import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "logits"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--helpers", type=Path, help="Optional legacy run_tiering helper directory.")
    parser.add_argument("--ple", type=Path)
    parser.add_argument("--native-reference", type=Path)
    parser.add_argument("--weight-format", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--exact-proof", type=Path)
    parser.add_argument("--input-ids")
    parser.add_argument("--input-sequences", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--native-bf16-inputs", action="store_true")
    args = parser.parse_args()
    if args.input_sequences:
        if args.input_ids is not None:
            parser.error("Choose explicit IDs or a sequence file, not both.")
        sequences = json.loads(args.input_sequences.read_text())
    else:
        sequences = [[int(value) for value in
                      (args.input_ids or "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16").split(",")]]
    if (not isinstance(sequences, list) or not 1 <= len(sequences) <= 4 or
            any(not isinstance(sequence, list) or not 1 <= len(sequence) <= 128 or
                any(type(value) is not int or value < 0 for value in sequence) for sequence in sequences)):
        parser.error("Provide 1-4 sequences of 1-128 nonnegative teacher-forced IDs.")
    ids = [token for sequence in sequences for token in sequence]
    if args.output.exists() or args.logits.exists():
        parser.error("Refusing to overwrite reference outputs.")
    if args.weight_format == "bf16" and (args.ple is None or args.native_reference is None):
        parser.error("Original BF16 requires the verified PLE replica and native-reference report.")
    if args.weight_format == "fp8" and (args.exact_proof is None or args.native_bf16_inputs):
        parser.error("Original FP8 requires an exact decoding proof and F32 input arithmetic.")
    if args.helpers:
        sys.path.insert(0, str(args.helpers.resolve(strict=True)))
        from run_tiering import checked_loading_info, install_mapped_ple_loader, map_resident_ple
        helper_source = args.helpers / "run_tiering.py"
    else:
        from reference_loading import checked_loading_info, install_mapped_ple_loader, map_resident_ple
        helper_source = Path(__file__).with_name("reference_loading.py")
    import torch
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from selected_precision import SelectedPrecision

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    activations = None
    if args.weight_format == "bf16":
        native = json.loads(args.native_reference.read_text())
        activations = install_mapped_ple_loader(
            args.ple, native["resident_ple"]["sha256"], config.text_config.split_ngram_parts)
    else:
        proof = json.loads(args.exact_proof.read_text())
        if (proof.get("status") != "exact_f32_decoding_proved" or
                proof.get("index_sha256") != hashlib.sha256((args.model / "model.safetensors.index.json").read_bytes()).hexdigest() or
                proof.get("config_sha256") != hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()):
            raise ValueError("Exact FP8 coefficient proof does not match the checkpoint descriptors.")
    report = {"status": "loading", "input_ids": ids, "arithmetic": "CPU F32",
              "input_sequences": sequences,
              "weight_storage": f"Original {args.weight_format}, with exact selected-expert and non-expert widening.",
              "helpers_sha256": hashlib.sha256(helper_source.read_bytes()).hexdigest(),
              "guard": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    stop = threading.Event()
    stages = []
    expert_linears = []
    original_linear = None

    def interrupt(signum, frame):
        raise RuntimeError(f"Reference stopped by signal {signum}.")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGALRM, interrupt)
    signal.alarm(1800)

    def guard():
        status = Path("/proc/self/status")
        initial = None
        while not stop.wait(0.5):
            try:
                data = status.read_text()
                swap = next(int(line.split()[1]) * 1024 for line in data.splitlines() if line.startswith("VmSwap:"))
                available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemAvailable:"))
            except (OSError, ValueError, StopIteration) as error:
                report["guard"]["reason"] = f"Cannot monitor reference memory: {error}"
                os.kill(os.getpid(), signal.SIGTERM)
                return
            if initial is None:
                initial = swap
            if available < 4 * 1024**3 or swap > initial + 512 * 1024**2:
                report["guard"].update(reason="Available RAM or process-swap safety reserve reached.",
                                       available_bytes=available, process_swap_bytes=swap, initial_swap_bytes=initial)
                os.kill(os.getpid(), signal.SIGTERM)
                return

    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        print(f"Loading original {args.weight_format} checkpoint for a CPU F32-arithmetic control.", flush=True)
        model, loading = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": "cpu"},
            attn_implementation="eager", experts_implementation="eager",
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        report["loading"] = checked_loading_info(loading)
        if args.weight_format == "bf16":
            if len(activations) != 1:
                raise RuntimeError("The exact mapped PLE loader did not activate once.")
            report["ple"] = map_resident_ple(model, args.ple)
        elif model.hf_quantizer.quantization_config.dequantize:
            raise RuntimeError("FP8 loader dequantized original storage before the reference could validate it.")
        model.eval().requires_grad_(False)
        model.set_use_kernels(False)
        layers = model.model.language_model.layers
        ple = layers[config.text_config.ple_layer_ids[0] - 1].ple.ple_embedding.ngram_embedding
        excluded = {id(ple.weight)}
        for layer in layers:
            excluded.update(id(value) for value in layer.mlp.experts.parameters(recurse=False))
        report["parameter_bytes_by_dtype"] = {}
        for parameter in model.parameters():
            name = str(parameter.dtype)
            report["parameter_bytes_by_dtype"][name] = (
                report["parameter_bytes_by_dtype"].get(name, 0) + parameter.numel() * parameter.element_size())
        report["largest_widened_parameters"] = sorted(
            ({"name": name, "bytes": value.numel() * value.element_size(), "shape": list(value.shape)}
             for name, value in model.named_parameters() if id(value) not in excluded),
            key=lambda item: item["bytes"], reverse=True)[:5]
        save(args.output, report)
        for name, parameter in list(model.named_parameters()):
            if id(parameter) in excluded:
                continue
            if parameter.dtype == torch.float8_e4m3fn:
                raise ValueError(f"FP8 storage outside the qualified expert/PLE layout: {name}")
            parent, _, attribute = name.rpartition(".")
            model.get_submodule(parent)._parameters[attribute] = torch.nn.Parameter(
                parameter.detach().to(torch.float32), requires_grad=False)
        ple_hook = ple.register_forward_hook(lambda module, inputs, output: output.to(torch.float32))
        for layer in model.model.language_model.layers:
            expert = layer.mlp.experts
            if args.weight_format == "bf16":
                stages.append(SelectedPrecision(expert))
            else:
                from fp8_reference import exact_linear
                if expert.gate_up_proj.dtype != torch.float8_e4m3fn or expert.down_proj.dtype != torch.float8_e4m3fn:
                    raise ValueError("The reference expert storage is not the original FP8 representation.")
                expert_linears.append((expert, expert.linear))
                expert._exact_reference_calls = 0
                expert.linear = MethodType(exact_linear, expert)
        if args.native_bf16_inputs:
            rounding_pointers = {
                parameter.data_ptr() for name, parameter in model.named_parameters()
                if parameter.ndim >= 2 and ".mlp.experts." not in name and ".ngram_embedding." not in name
                and not name.endswith((".mlp.gate.weight", ".mlp.shared_expert_gate.weight"))
            }
            original_linear = torch.nn.functional.linear

            def native_linear(states, weight, bias=None):
                if states.dtype == torch.float32 and (
                        weight.data_ptr() in rounding_pointers or any(stage.active for stage in stages)):
                    states = states.to(torch.bfloat16).to(torch.float32)
                return original_linear(states, weight, bias)

            torch.nn.functional.linear = native_linear
            report["linear_input_precision"] = "BF16-rounded inputs for BF16 native matrices; F32 routers."
        gc.collect()
        report["expert_layers"] = len(stages) + len(expert_linears)
        if args.weight_format == "fp8":
            report["activation_precision"] = "F32, not the original runtime's dynamic FP8 activation quantization."
        report["status"] = "capturing"
        save(args.output, report)
        rows = []
        with torch.inference_mode():
            for case, sequence in enumerate(sequences):
                cache = None
                for position, token in enumerate(sequence):
                    result = model(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True, logits_to_keep=1)
                    cache = result.cache
                    row = result.logits[0, -1].float()
                    if not torch.isfinite(row).all():
                        raise RuntimeError("Reference emitted nonfinite logits.")
                    rows.append(row.cpu())
                    if (position + 1) % 16 == 0 or position + 1 == len(sequence):
                        print(f"Captured case {case + 1}/{len(sequences)}, position {position + 1}/{len(sequence)}", flush=True)
        values = torch.stack(rows).numpy().astype("<f4", copy=False)
        if expert_linears:
            calls = sum(expert._exact_reference_calls for expert, _ in expert_linears)
            expected = config.text_config.num_hidden_layers * len(ids) * config.text_config.num_experts_per_tok * 2
        else:
            calls = sum(stage.calls for stage in stages)
            expected = config.text_config.num_hidden_layers * len(ids)
        if calls != expected:
            raise RuntimeError("The reference did not execute every selected expert projection.")
        args.logits.parent.mkdir(parents=True, exist_ok=True)
        with args.logits.open("xb") as stream:
            stream.write(values.tobytes())
        report.update(status="captured", vocab=values.shape[1],
                      logits_sha256=hashlib.sha256(args.logits.read_bytes()).hexdigest(),
                      expert_forward_calls=calls)
        ple_hook.remove()
    except (OSError, RuntimeError, ValueError) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.alarm(0)
        if original_linear is not None:
            torch.nn.functional.linear = original_linear
        stop.set()
        watcher.join(timeout=2)
        for stage in stages:
            stage.close()
        for expert, original in expert_linears:
            expert.linear = original
        save(args.output, report)


if __name__ == "__main__":
    main()
