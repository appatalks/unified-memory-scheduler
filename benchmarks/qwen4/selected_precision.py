"""Use exact F32 expert values in a CPU reference without expanding every expert."""

import torch


class SelectedPrecision:
    def __init__(self, module):
        self.module = module
        self.parameters = dict(module.named_parameters(recurse=False))
        self.num_experts = module.num_experts
        if (not self.parameters or any(value.device.type != "cpu" or value.requires_grad or
                                       value.dtype not in (torch.bfloat16, torch.float16, torch.float32) or
                                       value.ndim < 1 or value.shape[0] != self.num_experts
                                       for value in self.parameters.values())):
            raise ValueError("Reference experts must be frozen, CPU-resident floating-point parameters.")
        self.active = False
        self.calls = 0
        self.before = module.register_forward_pre_hook(self._before, with_kwargs=True)
        self.after = module.register_forward_hook(self._after, with_kwargs=True, always_call=True)

    def _restore(self):
        for name, value in self.parameters.items():
            self.module._parameters[name] = value
        self.module.num_experts = self.num_experts
        self.active = False

    def _before(self, module, args, kwargs):
        if self.active:
            raise RuntimeError("Concurrent precision-reference calls are unsupported.")
        self.active = True
        try:
            if len(args) != 3 or kwargs or args[0].dtype != torch.float32 or args[0].device.type != "cpu":
                raise ValueError("Precision reference requires CPU F32 states, expert IDs and routing weights.")
            ids = args[1]
            if (ids.dtype != torch.long or ids.device.type != "cpu" or not ids.numel() or
                    int(ids.min()) < 0 or int(ids.max()) >= self.num_experts):
                raise ValueError("Reference expert IDs are outside the original target.")
            selected = torch.unique(ids, sorted=True)
            for name, value in self.parameters.items():
                staged = value.index_select(0, selected).to(torch.float32)
                module._parameters[name] = torch.nn.Parameter(staged, requires_grad=False)
            module.num_experts = selected.numel()
            self.calls += 1
            return (args[0], torch.searchsorted(selected, ids), args[2]), kwargs
        except (RuntimeError, ValueError):
            self._restore()
            raise

    def _after(self, module, args, kwargs, output):
        self._restore()
        return output

    def close(self):
        if self.active:
            raise RuntimeError("Cannot remove precision hooks during a forward.")
        self.before.remove()
        self.after.remove()
