"""Portable PyTorch checkpoints for CUDA and Ascend."""

from contextlib import contextmanager
from copy import copy

import torch


def _rebuild_npu_tensor(storage, offset, size, stride, requires_grad, hooks, npu_format):
    # torch_npu saved an ordinary CPU storage plus a device-only format hint.
    return torch._utils._rebuild_tensor_v2(storage, offset, size, stride, requires_grad, hooks)


# Match the two pickle names without importing or installing torch_npu on CUDA.
# PyTorch 2.4 looks up safe globals by __module__ and __name__.
_rebuild_npu_tensor.__module__ = "torch_npu.utils.storage"


class Format(int):
    __module__ = "torch_npu.npu._format"


@contextmanager
def _legacy_npu_support():
    if hasattr(torch, "npu"):
        # torch_npu registers its own CPU rebuilders.
        yield
        return

    rebuilders = [_rebuild_npu_tensor, Format]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(rebuilders):
            yield
    else:
        # PyTorch 2.4 has the allowlist API but no context manager.
        previous = list(torch.serialization.get_safe_globals())
        torch.serialization.add_safe_globals(rebuilders)
        try:
            yield
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(previous)


def load_checkpoint(path):
    """Stage the entire checkpoint on CPU, including both optimizers."""
    with _legacy_npu_support():
        return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint_to_cpu(value):
    """Copy nested checkpoint tensors without moving the live training state."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        # Preserve OrderedDict and the module version metadata in state_dict.
        result = copy(value)
        for key, item in value.items():
            result[key] = checkpoint_to_cpu(item)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(checkpoint_to_cpu(item) for item in value)
    return value
