"""Screen a local model and backend through an isolated Synapse instance."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from PIL import Image

from save_json import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synapse", type=Path, required=True)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--allow-supported-engines", action="store_true")
    parser.add_argument("--reasoning-effort", choices=("off", "low"), default="off")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    synapse = args.synapse.resolve(strict=True)
    backend = args.backend.resolve(strict=True)
    model = args.model.resolve(strict=True)
    projector = args.projector.resolve(strict=True) if args.projector else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running", "synapse": str(synapse), "backend": str(backend),
        "model": str(model), "cases": [], "guard": {}, "context": 4096,
        "reasoning_effort": args.reasoning_effort,
        "projector": str(projector) if projector else None,
        "limitations": [
            "One synthetic arithmetic question and one generation prompt are not general quality qualification.",
            "Three repeated requests in one fixed order are a throughput screen, not a sustained benchmark.",
            "No speculative decoding, hybrid profile or Strata pack is enabled.",
        ],
    }
    save(args.output, report)
    with tempfile.TemporaryDirectory(prefix="qwen4-synapse-") as directory:
        for key in list(os.environ):
            if key.startswith(("LLAMA_ARG_", "GGML_", "VRAMBRIDGE_", "HF_", "LD_")):
                del os.environ[key]
        os.environ.update({"HOME": directory, "XDG_CONFIG_HOME": directory, "XDG_CACHE_HOME": directory})
        sys.path.insert(0, str(synapse))
        from synapse_app import app

        runtime = app.Runtime(str(backend), execution_mode="auto")
        server = app.AppServer(("127.0.0.1", 0), runtime, update_checks=False,
                               tuning_store=Path(directory) / "tuning.json",
                               model_library_dir=directory, model_search_roots=[])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stop = threading.Event()

        def watch():
            baseline = {}
            while not stop.wait(0.5):
                with runtime.lock:
                    process = runtime.process
                    stopping = runtime.state == "stopping"
                if stopping or process is None or process.poll() is not None:
                    continue
                try:
                    status = Path(f"/proc/{process.pid}/status").read_text()
                    meminfo = Path("/proc/meminfo").read_text()
                    if "VmSize:" not in status:
                        continue
                    swap = next(int(line.split()[1]) * 1024 for line in status.splitlines()
                                if line.startswith("VmSwap:"))
                    available = next(int(line.split()[1]) * 1024 for line in meminfo.splitlines()
                                     if line.startswith("MemAvailable:"))
                except (OSError, StopIteration, ValueError) as error:
                    with runtime.lock:
                        stopping = runtime.state == "stopping" or runtime.process is not process
                    if stopping or process.poll() is not None:
                        continue
                    report["guard"]["reason"] = f"Cannot monitor backend memory: {type(error).__name__}: {error}"
                    process.terminate()
                    return
                baseline.setdefault(process.pid, swap)
                if available < 4 * 1024**3 or swap > baseline[process.pid] + 512 * 1024**2:
                    report["guard"]["reason"] = "Available memory or backend swap exceeded the safety limit."
                    process.terminate()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def request(path, data=None, timeout=300):
            body = None if data is None else json.dumps(data).encode()
            req = urllib.request.Request(base + path, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)

        def chat(name, content, expected=None, repetitions=1):
            for repetition in range(repetitions):
                payload = {
                    "model": model.name, "messages": [{"role": "user", "content": content}],
                    "temperature": 0, "seed": 1, "max_tokens": 256 if expected else 128,
                    "reasoning_effort": args.reasoning_effort, "stream": False, "cache_prompt": False,
                }
                started = time.monotonic()
                try:
                    output = request("/v1/chat/completions", payload)
                    message = output["choices"][0]["message"]
                    text = message.get("content") or ""
                    reasoning = message.get("reasoning_content") or ""
                    timings = output.get("timings", {})
                    usage = output["usage"]
                    passed = (text.strip().lower().strip(".! ") == expected if expected else
                              usage["completion_tokens"] == 128 and bool(text or reasoning) and
                              isinstance(timings.get("predicted_per_second"), (int, float)) and
                              timings["predicted_per_second"] > 0)
                    case = {"name": name, "repetition": repetition + 1, "passed": passed,
                            "text": text, "reasoning": reasoning, "usage": usage, "timings": timings,
                            "elapsed_seconds": time.monotonic() - started}
                except urllib.error.HTTPError as error:
                    case = {"name": name, "repetition": repetition + 1, "passed": False,
                            "http_status": error.code, "error": error.read().decode(errors="replace")}
                report["cases"].append(case)
                save(args.output, report)
                print(f"{name} #{repetition + 1}: passed={case['passed']}", flush=True)

        try:
            request("/api/v1/model/load", {
                "model": str(model), "execution_mode": "auto", "context": 4096,
                "placement": "auto", "cpu_threads": 8, "batch_threads": 16,
                "fit_target_mib": 1024, "kv_cache_type": "f16", "expert_cache_mib": 0,
                "mmproj": str(projector) if projector else None,
            })
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                status = request("/api/v1/status")
                if status["state"] == "ready":
                    break
                if status["state"] == "error":
                    raise RuntimeError(f"Synapse model load failed: {status['error']}")
                time.sleep(0.5)
            else:
                raise TimeoutError("Synapse model load did not become ready in 600 seconds.")
            if status["execution_profile"] != "standard" or status["backend"] != str(backend):
                raise RuntimeError("Synapse selected an unexpected backend or execution profile.")
            if projector and not status["mmproj_verified"]:
                raise RuntimeError("Synapse did not verify projector activation.")
            report["loaded_status"] = status
            save(args.output, report)
            chat("text_arithmetic", "What is 17 times 23? Reply with only the integer.", "391")
            if args.vision:
                image = Image.new("RGB", (224, 224), color=(255, 0, 0))
                encoded = io.BytesIO()
                image.save(encoded, format="PNG")
                image_url = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
                chat("vision_solid_red", [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": "What is the dominant color of this image? Answer with one word."},
                ], "red")
            if not args.skip_speed:
                chat("text_128_token_screen",
                     "Explain CPU caches in detail: locality, cache lines, associativity, coherence, misses, "
                     "write policies, prefetching, and their impact on performance. Write at least 500 words.",
                     repetitions=3)
            rates = [case["timings"]["predicted_per_second"] for case in report["cases"]
                     if case["name"] == "text_128_token_screen" and case["passed"]]
            if len(rates) == 3:
                report["median_decode_tokens_per_second"] = statistics.median(rates)
            report["status"] = "passed" if all(case["passed"] for case in report["cases"]) else "failed"
            if args.tune:
                options = {"model": str(model), "confirm": True, "context": 4096,
                           "mmproj": str(projector) if projector else None}
                if not args.allow_supported_engines:
                    options["include_hybrid"] = False
                request("/api/v1/tuning/start", options)
                deadline = time.monotonic() + 1800
                phase = None
                while True:
                    tuning = request("/api/v1/status")["tuning"]
                    report["tuning"] = tuning
                    save(args.output, report)
                    if tuning["phase"] != phase:
                        phase = tuning["phase"]
                        print(f"Auto Tune: {phase}", flush=True)
                    if not tuning["active"]:
                        break
                    if report["guard"] or time.monotonic() >= deadline:
                        request("/api/v1/tuning/cancel", {})
                        raise TimeoutError("Auto Tune exceeded the safety guard or 30-minute limit.")
                    time.sleep(2)
                report["tuning"] = tuning
                if tuning["state"] != "completed" or not tuning["recommendation"]:
                    report["status"] = "failed"
                elif projector:
                    after = request("/api/v1/status")
                    report["after_tuning_status"] = after
                    if after["mmproj"] != str(projector) or not after["mmproj_verified"]:
                        raise RuntimeError("Auto Tune did not restore the verified projector.")
                    if args.allow_supported_engines and after["engine_source"] != "measured":
                        raise RuntimeError("Auto Tune did not restore its remembered engine choice.")
        except (OSError, RuntimeError, TimeoutError, ValueError, KeyError) as error:
            report["status"] = "error"
            report["error"] = f"{type(error).__name__}: {error}"
            report["final_status"] = runtime.status()
            raise
        finally:
            stop.set()
            watcher.join(timeout=2)
            runtime.stop(closing=True)
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            save(args.output, report)
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
