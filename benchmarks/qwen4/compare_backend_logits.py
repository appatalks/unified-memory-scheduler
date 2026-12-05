"""Compare matched CPU full-vocabulary logits from two local llama.cpp builds."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from save_json import save


def read_capture(path):
    with path.open("rb") as source:
        header = np.fromfile(source, dtype="<i4", count=2)
        if len(header) != 2 or not (1 <= header[0] <= 512 and 1 <= header[1] <= 2_000_000):
            raise ValueError("Invalid logit capture header.")
        count, vocabulary = map(int, header)
        tokens = np.fromfile(source, dtype="<i4", count=count)
        logits = np.fromfile(source, dtype="<f4", count=count * vocabulary)
        if (len(tokens) != count or len(logits) != count * vocabulary or source.read(1) or
                not np.isfinite(logits).all()):
            raise ValueError("Incomplete or nonfinite logit capture.")
    return tokens, logits.reshape(count, vocabulary)


def compare(reference, candidate):
    reference_tokens, reference_rows = reference
    candidate_tokens, candidate_rows = candidate
    if reference_rows.shape != candidate_rows.shape or not np.array_equal(reference_tokens, candidate_tokens):
        raise ValueError("Tokenization or vocabulary differs; logits are not aligned.")
    results = []
    for position, (left, right) in enumerate(zip(reference_rows, candidate_rows)):
        a = left.astype(np.float64)
        b = right.astype(np.float64)
        difference = b - a
        max_abs = float(np.max(np.abs(difference)))
        relative = float(np.linalg.norm(difference) / max(np.linalg.norm(a), 1e-30))
        top_equal = int(np.argmax(a)) == int(np.argmax(b))
        results.append({"position": position, "max_absolute": max_abs, "relative_l2": relative,
                        "top_equal": top_equal, "passes": max_abs <= 0.01 and relative <= 0.001 and top_equal})
    return results


def verify_activation(text, gpu_layers, cache_mib):
    if gpu_layers:
        allocation = re.search(r"CUDA0 model buffer size\s*=\s*([0-9.]+)\s*MiB", text)
        if (f"offloaded {gpu_layers}/" not in text or allocation is None or float(allocation[1]) <= 0):
            raise RuntimeError(f"Backend did not confirm {gpu_layers} GPU layers and allocation.")
    if cache_mib:
        if re.search(r"MoE cache budget is too small for \d+ layers, they are not cached", text):
            raise RuntimeError("Cache comparison has incomplete layer coverage; the execution paths are not matched.")
        allocation = re.search(r"CUDA0\s+MoE cache size\s*=\s*([0-9.]+)\s*MiB", text)
        if allocation is None or not 0 < float(allocation[1]) <= cache_mib:
            raise RuntimeError("Backend did not confirm the requested expert cache.")


def capture(probe, backend, model, output, log, gpu_layers, flash_attention, cache_mib=0, cpu_experts=False,
            prompt=None, tokens=16, prefill=1, token_ids=False, kv_type="f16", bf16_f32=False, reference_f32=False,
            cuda_reference_f32=False):
    if kv_type not in ("f16", "f32") or (kv_type != "f16" and prompt is None):
        raise ValueError("A supported KV precision and explicit prompt are required for an F32 KV control.")
    if bf16_f32 and (gpu_layers or cache_mib):
        raise ValueError("The research BF16/F32 precision component is CPU-only.")
    if cuda_reference_f32:
        if not gpu_layers:
            raise ValueError("The research CUDA precision component requires GPU placement.")
        reference_f32 = True
    with tempfile.TemporaryDirectory(prefix="synapse-logits-") as directory, log.open("x") as stream:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("LLAMA_", "GGML_", "VRAMBRIDGE_", "STRATA_", "LD_"))}
        env.update({"HOME": directory, "XDG_CONFIG_HOME": directory, "XDG_CACHE_HOME": directory,
                    "CUDA_VISIBLE_DEVICES": "0" if gpu_layers else ""})
        if bf16_f32:
            env["GGML_CPU_BF16_F32"] = "1"
        if reference_f32:
            env["GGML_CPU_REFERENCE_F32"] = "1"
        if cuda_reference_f32:
            env["GGML_CUDA_REFERENCE_F32"] = "1"
        command = [str(probe), str(model), str(backend), str(output), str(gpu_layers), flash_attention]
        if cache_mib or cpu_experts or prompt is not None:
            command += [str(cache_mib), "1" if cpu_experts else "0"]
        if prompt is not None:
            command += [str(prompt), str(tokens), str(prefill)]
            if token_ids or kv_type != "f16":
                command.append("token-ids" if token_ids else "text")
            if kv_type != "f16":
                command.append(kv_type)
        process = subprocess.Popen(command,
                                   stdout=stream, stderr=subprocess.STDOUT, env=env)
        baseline = None
        deadline = time.monotonic() + 900
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Logit probe exceeded the 15-minute limit.")
                try:
                    status = Path(f"/proc/{process.pid}/status").read_text()
                    if "VmSize:" not in status:
                        time.sleep(0.5)
                        continue
                    swap = next(int(line.split()[1]) * 1024 for line in status.splitlines()
                                if line.startswith("VmSwap:"))
                    memory = Path("/proc/meminfo").read_text()
                    available = next(int(line.split()[1]) * 1024 for line in memory.splitlines()
                                     if line.startswith("MemAvailable:"))
                except (OSError, StopIteration, ValueError):
                    if process.poll() is not None:
                        break
                    raise RuntimeError("Cannot monitor the owned logit probe's memory.")
                if baseline is None:
                    baseline = swap
                if available < 4 * 1024**3 or swap > baseline + 512 * 1024**2:
                    raise RuntimeError("Logit probe exceeded the RAM or swap safety guard.")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"Logit probe exited with code {process.returncode}; see {log}.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    verify_activation(text, gpu_layers, cache_mib)
    if (bf16_f32 or reference_f32) and "SYNAPSE_RESEARCH_F32_CPU_BUFFERS: packed accelerators disabled" not in text:
        raise RuntimeError("The backend did not confirm bypassing packed CPU precision kernels.")
    if bf16_f32 and ("SYNAPSE_RESEARCH_BF16_F32: original BF16 weights, F32 matrix inputs" not in text or
                     "SYNAPSE_RESEARCH_BF16_F32_DOT: executed with original BF16 coefficients" not in text):
        raise RuntimeError("The backend did not confirm the requested BF16/F32 precision component.")
    if reference_f32:
        if "SYNAPSE_RESEARCH_REFERENCE_F32: original stored coefficients, F32 matrix inputs" not in text:
            raise RuntimeError("The backend did not confirm the requested F32 coefficient-reference mode.")
        if not gpu_layers and not cache_mib and not (
                "SYNAPSE_RESEARCH_REFERENCE_F32_DOT:" in text or "SYNAPSE_RESEARCH_BF16_F32_DOT:" in text):
            raise RuntimeError("The coefficient-reference dot product did not execute.")
    if cuda_reference_f32 and "SYNAPSE_RESEARCH_CUDA_REFERENCE_F32_EXECUTED:" not in text:
        raise RuntimeError("The coefficient-preserving CUDA precision path did not execute.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference-probe", "candidate-probe", "reference-backend", "candidate-backend", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-gpu-layers", type=int, default=0)
    parser.add_argument("--candidate-gpu-layers", type=int, default=0)
    parser.add_argument("--flash-attention", choices=("auto", "off"), default="auto")
    parser.add_argument("--cpu-experts", action="store_true")
    parser.add_argument("--reference-cache-mib", type=int, default=0)
    parser.add_argument("--candidate-cache-mib", type=int, default=0)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--prefill", type=int, default=1)
    parser.add_argument("--token-ids", action="store_true")
    parser.add_argument("--kv-type", choices=("f16", "f32"), default="f16")
    args = parser.parse_args()
    if not all(0 <= value <= 256 for value in (args.reference_gpu_layers, args.candidate_gpu_layers)):
        parser.error("GPU layers must be between 0 and 256.")
    if (not all(0 <= value <= 65536 for value in (args.reference_cache_mib, args.candidate_cache_mib)) or
            ((args.reference_cache_mib or args.candidate_cache_mib) and not args.cpu_experts)):
        parser.error("Expert cache must be 0-65536 MiB and requires --cpu-experts.")
    if not 16 <= args.tokens <= 512 or not 1 <= args.prefill <= min(128, args.tokens - 1):
        parser.error("Tokens must be 16-512; prefill must be 1-128 and smaller than tokens.")
    if args.prompt is None and (args.tokens != 16 or args.prefill != 1 or args.token_ids or args.kv_type != "f16"):
        parser.error("Custom token and prefill counts require --prompt.")
    if args.output.exists():
        parser.error("Output directory already exists.")
    args.output.mkdir(parents=True, mode=0o700)
    report_path = args.output / "comparison.json"
    report = {"status": "running", "model": str(args.model), "positions": args.tokens,
              "settings": {"reference_gpu_layers": args.reference_gpu_layers,
                           "candidate_gpu_layers": args.candidate_gpu_layers,
                           "context": 2048, "kv": args.kv_type, "threads": 8, "batch_threads": 16,
                           "flash_attention": args.flash_attention, "cpu_experts": args.cpu_experts,
                           "reference_cache_mib": args.reference_cache_mib,
                           "candidate_cache_mib": args.candidate_cache_mib,
                           "prefill": args.prefill, "prompt": str(args.prompt) if args.prompt else None,
                           "explicit_token_ids": args.token_ids},
              "threshold": {"max_absolute": 0.01, "relative_l2": 0.001, "top_token_equal": True},
              "scope": "One teacher-forced prompt and fixed placements; not general quality qualification."}
    save(report_path, report)
    try:
        for label, probe, backend in (("reference", args.reference_probe, args.reference_backend),
                                      ("candidate", args.candidate_probe, args.candidate_backend)):
            capture(probe.resolve(strict=True), backend.resolve(strict=True), args.model.resolve(strict=True),
                    args.output / f"{label}.bin", args.output / f"{label}.log",
                    args.candidate_gpu_layers if label == "candidate" else args.reference_gpu_layers,
                    args.flash_attention, args.candidate_cache_mib if label == "candidate" else args.reference_cache_mib,
                    args.cpu_experts, args.prompt, args.tokens, args.prefill, args.token_ids, args.kv_type)
            print(f"{label} capture completed", flush=True)
        rows = compare(read_capture(args.output / "reference.bin"), read_capture(args.output / "candidate.bin"))
        report["rows"] = rows
        report["status"] = "passed" if all(row["passes"] for row in rows) else "failed"
        print(f"Logit comparison: {report['status']}; {sum(row['passes'] for row in rows)}/{len(rows)} positions pass.",
              flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save(report_path, report)
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
