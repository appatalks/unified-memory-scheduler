"""Verified BF16 PLE loading shared by coefficient-reference captures."""

import hashlib
import json


def checked_loading_info(info):
    result = {key: sorted(info[key])
              for key in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    result["error_msgs"] = list(info["error_msgs"])
    if result["missing_keys"] or result["mismatched_keys"] or result["error_msgs"]:
        raise RuntimeError(f"Native checkpoint loading is incomplete: {result}")
    if any(not key.startswith("mtp.") for key in result["unexpected_keys"]):
        raise RuntimeError(f"Unexpected native checkpoint weights: {result['unexpected_keys']}")
    return result


def install_mapped_ple_loader(directory, verified_native_hash, expected_parts):
    import torch
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping,
    )
    from transformers.core_model_loading import Concatenate, WeightConverter

    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / manifest["file"]
    info = path.stat()
    if (manifest["status"] != "verified" or manifest["sha256"] != verified_native_hash or
            info.st_size != manifest["bytes"] or info.st_mtime_ns != manifest["mtime_ns"]):
        raise ValueError("The mapped loader requires a replica previously matched to the complete native table.")
    activations = []

    class MappedConcatenate(Concatenate):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            tensors = []
            for pattern in source_patterns:
                values = input_dict.pop(pattern)
                tensors.extend(values if isinstance(values, list) else [values])
            if (len(tensors) != expected_parts or
                    any(tensor.dtype != torch.bfloat16 or tensor.ndim != 2 for tensor in tensors)):
                raise ValueError("Native PLE part descriptors differ from the qualified BF16 source.")
            width = tensors[0].shape[1]
            rows = sum(tensor.shape[0] for tensor in tensors)
            if any(tensor.shape[1] != width for tensor in tensors) or rows * width * 2 != manifest["bytes"]:
                raise ValueError("Native PLE dimensions differ from the verified replica.")
            value = torch.from_file(str(path), shared=False, size=rows * width, dtype=torch.bfloat16)
            activations.append({"rows": rows, "width": width, "sha256": verified_native_hash})
            return {self.get_target_pattern(target_patterns): value.reshape(rows, width)}

    mapping = get_checkpoint_conversion_mapping("qwen4_moe_text")
    replaced = 0
    for transform in mapping:
        if isinstance(transform, WeightConverter) and "ngram_embedding.weight" in transform.target_patterns:
            transform.operations = [MappedConcatenate(dim=0, num_shards_attribute="split_ngram_parts")]
            replaced += 1
    if replaced != 1:
        raise RuntimeError(f"Expected one native PLE concatenation contract, found {replaced}.")
    register_checkpoint_conversion_mapping("qwen4_moe_text", mapping, overwrite=True)
    return activations


def map_resident_ple(model, directory):
    import torch

    manifest = json.loads((directory / "manifest.json").read_text())
    module = model.model.language_model.layers[
        model.config.text_config.ple_layer_ids[0] - 1].ple.ple_embedding.ngram_embedding
    original = module.weight
    if original.device.type != "cpu" or original.dtype != torch.bfloat16 or not original.is_contiguous():
        raise RuntimeError("The original PLE reference must be contiguous CPU BF16.")
    if manifest["status"] != "verified" or manifest["bytes"] != original.numel() * 2:
        raise ValueError("The verified PLE replica does not match the native table.")
    digest = hashlib.sha256(memoryview(original.detach().view(torch.uint8).numpy())).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError("The complete native PLE table differs from the verified replica.")
    path = directory / manifest["file"]
    info = path.stat()
    if path.is_symlink() or info.st_size != manifest["bytes"] or info.st_mtime_ns != manifest["mtime_ns"]:
        raise ValueError("The PLE replica changed after verification.")
    mapped = torch.from_file(str(path), shared=False, size=original.numel(), dtype=original.dtype)
    module.weight = torch.nn.Parameter(mapped.reshape(original.shape), requires_grad=False)
    return {"bytes": manifest["bytes"], "sha256": digest,
            "storage": "File-backed native nn.Embedding; full native table content hash matched.",
            "file": str(path)}
