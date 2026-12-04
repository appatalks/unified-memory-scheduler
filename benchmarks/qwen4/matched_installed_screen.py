"""Counterbalance uncached and cached screens through an installed Synapse archive."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

from save_json import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("synapse", "backend", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache-mib", type=int, required=True)
    parser.add_argument("--context", type=int, default=16384)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report directory.")
    args.output.mkdir(parents=True, mode=0o700)
    report = {"status": "running", "arms": [], "order": ["standard", "cache", "cache", "standard", "standard", "cache"],
              "settings": {"context": args.context, "generation_tokens": 512, "cache_mib": args.cache_mib},
              "limitations": [
                  "Three generation prompts, three cold backend loads per arm; later requests have warmed expert caches.",
                  "Each request must generate exactly 512 tokens; rates exclude prompt processing and loading.",
                  "Answer smokes and throughput do not establish numerical parity or general quality.",
              ]}
    path = args.output / "summary.json"
    save(path, report)
    for index, label in enumerate(report["order"]):
        output = args.output / f"{index + 1}-{label}.json"
        log = args.output / f"{index + 1}-{label}.log"
        command = [
            sys.executable, str(Path(__file__).with_name("synapse_screen.py")),
            "--synapse", str(args.synapse), "--backend", str(args.backend), "--model", str(args.model),
            "--output", str(output), "--expert-cache-mib", str(args.cache_mib if label == "cache" else 0),
            "--context", str(args.context), "--generation-tokens", "512", "--repetitions", "1", "--quality-suite",
        ]
        with log.open("x") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if not output.is_file():
            raise RuntimeError(f"No report for {label} arm {index + 1}; see {log}.")
        data = json.loads(output.read_text())
        report["arms"].append({"arm": label, "report": output.name, "exit_code": result.returncode, "result": data})
        save(path, report)
        print(f"Arm {index + 1} {label}: {data['status']}; median={data.get('median_decode_tokens_per_second')}",
              flush=True)
        if data.get("guard") or data["status"] == "error":
            report["status"] = "error"
            save(path, report)
            raise RuntimeError(f"Screen could not safely complete; see {output}.")
    rates = {}
    for label in ("standard", "cache"):
        values = [case["timings"]["predicted_per_second"] for arm in report["arms"] if arm["arm"] == label
                  for case in arm["result"]["cases"] if case["name"].startswith("text_generation") and case["passed"]]
        if len(values) != 9:
            raise RuntimeError(f"{label} did not complete nine fixed-length requests.")
        rates[label] = statistics.median(values)
    report["median_decode_tokens_per_second"] = rates
    report["gain_percent"] = 100 * (rates["cache"] / rates["standard"] - 1)
    report["answer_smokes_passed"] = all(arm["result"]["status"] == "passed" for arm in report["arms"])
    report["status"] = "passed" if report["answer_smokes_passed"] else "failed"
    save(path, report)
    print(f"Matched screen: {report['status']}; rates={rates}; gain={report['gain_percent']:.2f}%", flush=True)
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
