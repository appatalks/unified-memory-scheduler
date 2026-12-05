"""Independently audit all routed FP8 experts and PLE values in an F32 GGUF."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from save_json import save


def decode_blocks(weight, scales, block):
    rows, columns = weight.shape
    br, bc = block
    if rows % br or columns % bc or scales.shape != (rows // br, columns // bc):
        raise ValueError("Block scales do not cover the original matrix.")
    return (weight.reshape(rows // br, br, columns // bc, bc) *
            scales[:, None, :, None]).reshape(rows, columns)


def require_equal(expected, actual, label):
    if (expected.shape != actual.shape or expected.dtype != np.float32 or actual.dtype != np.float32 or
            not np.isfinite(expected).all() or
            not np.array_equal(expected.view(np.uint32), actual.view(np.uint32))):
        raise ValueError(f"Exact source coefficient mismatch: {label}")


def reorder_v(array, axis, key_heads, value_heads, width):
    front = np.moveaxis(array, axis, 0)
    if value_heads % key_heads or front.shape[0] != value_heads * width:
        raise ValueError("V-head permutation dimensions do not match the source.")
    grouped = front.reshape(key_heads, value_heads // key_heads, width, *front.shape[1:])
    return np.moveaxis(grouped.swapaxes(0, 1).reshape(front.shape), 0, axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "gguf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "bulk", "dense"), default="all")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing audit.")
    import gguf
    import torch
    from safetensors import safe_open

    source = args.model.resolve(strict=True)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    block = tuple(config["quantization_config"]["weight_block_size"])
    reader = gguf.GGUFReader(args.gguf)
    targets = {tensor.name: tensor for tensor in reader.tensors}
    if any(tensor.tensor_type != gguf.GGMLQuantizationType.F32 for tensor in reader.tensors):
        raise ValueError("Exact widened FP8 audit requires an all-F32 candidate.")
    report = {"status": "auditing", "routed_expert_matrices": 0, "target_bytes_verified": 0,
              "source_index_sha256": hashlib.sha256((source / "model.safetensors.index.json").read_bytes()).hexdigest(),
              "scope": args.scope, "verified_tensor_names": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    try:
        with ExitStack() as stack:
            files = {}
            for name in sorted(set(index.values())):
                path = (source / name).resolve(strict=True)
                if not path.is_relative_to(source):
                    raise ValueError("Checkpoint shard is outside the source directory.")
                files[name] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))

            def tensor(name):
                return files[index[name]].get_tensor(name)

            verified = set()
            prefix = "model.language_model"
            if args.scope != "bulk":
                mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN4EXP, text["num_hidden_layers"])
                key_heads = text["linear_num_key_heads"]
                value_heads = text["linear_num_value_heads"]
                head_width = text["linear_value_head_dim"]
                integer_fields = {
                    "layer_multipliers": "qwen4exp.ple.layer_multipliers",
                    "ngram_heads_offsets": "qwen4exp.ple.head_offsets",
                    "ngram_heads_vocab_sizes": "qwen4exp.ple.head_vocab_sizes",
                }
                for name in index:
                    if (not name.startswith(prefix + ".") and name != "lm_head.weight") or ".mlp.experts." in name or ".ngram_embedding." in name:
                        continue
                    suffix = name.rsplit(".", 1)[-1]
                    if suffix in integer_fields:
                        expected = tensor(name)
                        if expected.dtype != torch.int64 or expected.tolist() != reader.fields[integer_fields[suffix]].contents():
                            raise ValueError(f"Integer metadata changed: {name}")
                        continue
                    original = tensor(name)
                    if original.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                        raise ValueError(f"Unexpected dense source precision: {name}")
                    data = original.float().numpy()
                    normalized = name.replace(prefix + ".", "model.")
                    if ".indexer.index_qk_proj.weight" in name:
                        layer = int(normalized.split(".")[2])
                        query_rows = text["indexer_n_heads"] * text["indexer_head_dim"]
                        for role, expected in ((gguf.MODEL_TENSOR.INDEXER_Q_PROJ, data[:query_rows]),
                                               (gguf.MODEL_TENSOR.INDEXER_K_PROJ, data[query_rows:])):
                            target = gguf.TENSOR_NAMES[role].format(bid=layer) + ".weight"
                            require_equal(expected, targets[target].data, name)
                            report["target_bytes_verified"] += expected.nbytes
                            verified.add(target)
                        continue
                    if "linear_attn." in name:
                        if ".in_proj_qkv." in name:
                            qk = text["linear_key_head_dim"] * key_heads * 2
                            data = np.concatenate((data[:qk], reorder_v(data[qk:], 0, key_heads, value_heads, head_width)))
                        elif ".in_proj_z." in name:
                            data = reorder_v(data, 0, key_heads, value_heads, head_width)
                        elif any(part in name for part in (".in_proj_a.", ".in_proj_b.", ".A_log", ".dt_bias")):
                            data = reorder_v(data, 0, key_heads, value_heads, 1)
                        elif ".conv1d." in name:
                            data = data.squeeze()
                            qk = text["linear_key_head_dim"] * key_heads * 2
                            data = np.concatenate((data[:qk], reorder_v(data[qk:], 0, key_heads, value_heads, head_width)))
                        elif ".out_proj." in name:
                            data = reorder_v(data, 1, key_heads, value_heads, head_width)
                    if name.endswith(".A_log"):
                        data = -torch.from_numpy(np.ascontiguousarray(data)).exp().numpy()
                    elif name.endswith(".dt_bias"):
                        normalized = normalized.removesuffix(".dt_bias") + ".dt_proj.bias"
                    elif "conv1d" in name:
                        data = data.squeeze()
                    elif ((name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight")) or
                          name.endswith((".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight"))):
                        data = data + 1
                    target = mapping.get_name(normalized, try_suffixes=(".weight", ".bias"))
                    if target is None:
                        raise ValueError(f"Unmapped original tensor: {name}")
                    require_equal(data, targets[target].data, name)
                    report["target_bytes_verified"] += data.nbytes
                    verified.add(target)
                report["dense_tensors_verified"] = len(verified)
                report["verified_tensor_names"] = sorted(verified)
                save(args.output, report)
                print(f"Verified {len(verified)} dense tensors and integer metadata", flush=True)

            for layer in range(text["num_hidden_layers"] if args.scope != "dense" else 0):
                for projection, target in (("gate", "gate"), ("up", "up"), ("down", "down")):
                    actual = targets[f"blk.{layer}.ffn_{target}_exps.weight"].data
                    verified.add(f"blk.{layer}.ffn_{target}_exps.weight")
                    for expert in range(text["num_experts"]):
                        name = f"{prefix}.layers.{layer}.mlp.experts.{expert}.{projection}_proj.weight"
                        weight = tensor(name)
                        scales = tensor(name + "_scale_inv")
                        if weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
                            raise ValueError(f"Original expert representation changed: {name}")
                        expected = decode_blocks(weight.float().numpy(), scales.numpy(), block)
                        require_equal(expected, actual[expert], name)
                        report["routed_expert_matrices"] += 1
                        report["target_bytes_verified"] += expected.nbytes
                save(args.output, report)
                print(f"Verified all routed coefficients in layer {layer + 1}/{text['num_hidden_layers']}", flush=True)

            if args.scope == "dense":
                report["status"] = "exact_dense_metadata_verified"
                return
            parts = []
            for name in index:
                match = re.search(r"\.ngram_embedding\.shard_(\d+)(?:\.weight)?$", name)
                if match:
                    parts.append((int(match[1]), name))
            parts.sort()
            if [number for number, _ in parts] != list(range(text["split_ngram_parts"])):
                raise ValueError("Original PLE shard coverage is incomplete.")
            scale_name = parts[0][1].split(".ngram_embedding.shard_")[0] + ".ngram_embedding.weight_scale"
            scale = tensor(scale_name).float().numpy().reshape(-1)
            if scale.size != 1:
                raise ValueError("Expected the original scalar PLE scale.")
            actual = targets["per_layer_token_embd.weight"].data
            offset = 0
            for number, name in parts:
                weight = tensor(name)
                if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or weight.shape[1] != actual.shape[1]:
                    raise ValueError("Original PLE representation or width changed.")
                for start in range(0, weight.shape[0], 8192):
                    expected = weight[start:start + 8192].float().numpy() * scale[0]
                    require_equal(expected, actual[offset + start:offset + start + len(expected)], name)
                    report["target_bytes_verified"] += expected.nbytes
                offset += weight.shape[0]
                save(args.output, report)
                print(f"Verified PLE part {number + 1}/{len(parts)}", flush=True)
            if offset != actual.shape[0]:
                raise ValueError("Converted PLE contains unexpected rows.")
            verified.add("per_layer_token_embd.weight")
            if args.scope == "all" and verified != set(targets):
                raise ValueError(f"Unverified converted tensors remain: {sorted(set(targets) - verified)[:5]}")
            report.update(status="exact_full_conversion_verified" if args.scope == "all" else "exact_experts_and_ple_verified",
                          ple_rows=offset, verified_tensor_names=sorted(verified),
                          remaining_tensor_count=len(targets) - len(verified))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(args.output, report)


if __name__ == "__main__":
    main()
