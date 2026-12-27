"""Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest discover -s tests."""

import io
import pickle
import sys
import unittest
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import patch

import torch

from utils.checkpoint import _rebuild_npu_tensor, checkpoint_to_cpu, load_checkpoint


Format = IntEnum("Format", {"ND": 2}, module="torch_npu.npu._format")


class LegacyTensor:
    """Simulate the old Ascend tensor reduction without an NPU."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __reduce__(self):
        _, args = self.tensor.__reduce_ex__(2)
        return _rebuild_npu_tensor, (*args, Format.ND)


class CheckpointTest(unittest.TestCase):
    def test_legacy_npu_tensors(self):
        weight = torch.arange(12.0).reshape(3, 4).T[1:]
        stream = io.BytesIO()
        # Only the fixture writer has access to these modules.
        with patch.dict(sys.modules, {
            "torch_npu": SimpleNamespace(),
            "torch_npu.utils": SimpleNamespace(),
            "torch_npu.npu": SimpleNamespace(),
            "torch_npu.utils.storage": SimpleNamespace(_rebuild_npu_tensor=_rebuild_npu_tensor),
            "torch_npu.npu._format": SimpleNamespace(Format=Format),
        }):
            torch.save({
                "state_dict": {"weight": LegacyTensor(weight)},
                "optimizer": {"state": {0: {"exp_avg": LegacyTensor(weight)}}},
            }, stream)
        stream.seek(0)
        before = set(torch.serialization.get_safe_globals())
        state = load_checkpoint(stream)
        self.assertEqual(before, set(torch.serialization.get_safe_globals()))
        for tensor in (state["state_dict"]["weight"], state["optimizer"]["state"][0]["exp_avg"]):
            torch.testing.assert_close(tensor, weight, check_stride=True)
            self.assertEqual(tensor.storage_offset(), weight.storage_offset())

    def test_portable_save_keeps_optimizer_state(self):
        net = torch.nn.Linear(2, 1)
        params = list(net.parameters())
        opts = [torch.optim.Adam([p]) for p in params]
        net(torch.ones(1, 2)).sum().backward()
        for opt in opts:
            opt.step()
        state = {
            "epoch": 5,
            "state_dict": net.state_dict(),
            "optimizer": opts[0].state_dict(),
            "aux_optimizer": opts[1].state_dict(),
        }
        portable = checkpoint_to_cpu(state)
        self.assertIsNot(portable["optimizer"]["state"], state["optimizer"]["state"])
        stream = io.BytesIO()
        torch.save(portable, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=True)
        torch.testing.assert_close(restored, state, rtol=0, atol=0)
        self.assertEqual(restored["state_dict"]._metadata, state["state_dict"]._metadata)
        stream.seek(0)
        torch.testing.assert_close(load_checkpoint(stream), state, rtol=0, atol=0)

    def test_unknown_globals_still_rejected(self):
        stream = io.BytesIO()
        torch.save(SimpleNamespace(), stream)
        stream.seek(0)
        before = set(torch.serialization.get_safe_globals())
        with self.assertRaises((pickle.UnpicklingError, RuntimeError)):
            load_checkpoint(stream)
        self.assertEqual(before, set(torch.serialization.get_safe_globals()))
