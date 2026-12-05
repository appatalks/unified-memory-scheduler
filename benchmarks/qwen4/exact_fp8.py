"""Verify that scaled FP8 weights can be widened to F32 without rounding."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from save_json import save


def verify_products(scales, values):
    scales = np.asarray(scales, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if (scales.ndim != 1 or values.ndim != 1 or not scales.size or not values.size or
            not np.isfinite(scales).all() or not np.isfinite(values).all()):
        raise ValueError("Exact decoding requires finite scales and values.")
    rounded = 0
    for start in range(0, len(scales), 1024):
        exact = scales[start:start + 1024, None] * values[None, :]
        widened = exact.astype(np.float32).astype(np.float64)
        rounded += int(np.count_nonzero(exact != widened))
    if rounded:
        raise ValueError(f"{rounded} scaled FP8 values cannot be represented exactly in F32.")
    return int(len(scales) * len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    import torch
    from safetensors import safe_open

    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    groups = defaultdict(list)
    for name, shard in index.items():
        if name.endswith((".weight_scale_inv", ".weight_scale")):
            groups[shard].append(name)
    if not groups:
        raise ValueError("No FP8 weight scales were found.")
    unique = set()
    count = 0
    scale_dtypes = defaultdict(int)
    for shard, names in groups.items():
        path = (args.model / shard).resolve(strict=True)
        if not path.is_relative_to(args.model.resolve(strict=True)):
            raise ValueError("Checkpoint index points outside the model directory.")
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in names:
                values = source.get_tensor(name)
                if values.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                    raise ValueError(f"Unsupported weight scale dtype: {name}")
                scale_dtypes[str(values.dtype)] += 1
                array = values.double().numpy().reshape(-1)
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite weight scales: {name}")
                unique.update(map(float, np.unique(array)))
                count += array.size
    raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().double().numpy()
    finite = raw[np.isfinite(raw)]
    checked = verify_products(sorted(unique), finite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, {
        "status": "exact_f32_decoding_proved", "scale_tensors": sum(map(len, groups.values())),
        "index_sha256": hashlib.sha256((args.model / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "scale_values": count, "unique_scales": len(unique), "finite_fp8_encodings": len(finite),
        "scale_tensor_dtypes": dict(scale_dtypes),
        "unique_products_checked": checked,
        "scope": "Every stored weight scale times every finite E4M3FN encoding is exactly representable in F32.",
        "limitations": [
            "This proves decoded weight representability, not converter correctness or model-level numerical parity.",
            "F32 storage is wider than FP8 and does not provide native compact FP8 execution.",
            "Dynamic activation quantization and runtime arithmetic are separate qualification requirements.",
        ],
    })


if __name__ == "__main__":
    main()
