"""F32 arithmetic over original block-scaled FP8 coefficients; not an FP8 kernel."""

import torch


def exact_linear(module, states, weight, scale, activation_scale=None):
    if (states.device.type != "cpu" or states.dtype != torch.float32 or
            weight.device.type != "cpu" or weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or
            scale.device.type != "cpu" or scale.dtype != torch.float32 or activation_scale is not None):
        raise ValueError("Exact FP8 coefficient reference requires CPU F32 arithmetic and original dynamic FP8 weights.")
    rows, columns = weight.shape
    block_rows, block_columns = module.block_size
    if rows % block_rows or columns % block_columns or scale.shape != (rows // block_rows, columns // block_columns):
        raise ValueError("Original FP8 block scales do not cover the weight matrix.")
    decoded = weight.float().reshape(rows // block_rows, block_rows, columns // block_columns, block_columns)
    decoded = (decoded * scale[:, None, :, None]).reshape(rows, columns)
    if not torch.isfinite(decoded).all():
        raise ValueError("Original FP8 coefficients decode to nonfinite values.")
    output = torch.nn.functional.linear(states, decoded)
    module._exact_reference_calls = getattr(module, "_exact_reference_calls", 0) + 1
    return output
