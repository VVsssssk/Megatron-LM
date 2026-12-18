# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM100 checks for frozen VEP4. The byte permutation can also run under TRITON_INTERPRET."""

import os

import pytest
import torch

from megatron.core.transformer.moe.virtual_ep_te import _direct_permute, _valid_swiglu_mxfp8


def _device():
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Requires SM100 or the Triton interpreter")
    return "cuda"


def _unpack_scales(tensor):
    rows, cols = tensor.shape
    return tensor.view(rows // 128, cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, cols)


@pytest.mark.parametrize("valid", [False, True])
def test_direct_permute(valid):
    device = _device()
    source = torch.randint(0, 256, (11, 4224), dtype=torch.uint8, device=device)
    rows = torch.arange(256, dtype=torch.int32, device=device) % 11
    rows[::5] = -1
    ends = torch.zeros(65, dtype=torch.int32, device=device)
    ends[-1] = 128
    data = torch.full((256, 4096), 23, dtype=torch.uint8, device=device)
    scales = torch.full((256, 128), 23, dtype=torch.uint8, device=device)
    _direct_permute[(256, 4)](source, rows, ends, data, scales, valid)
    packed = source[rows.clamp_min(0).long()]
    packed[rows < 0, :4096] = 0
    packed[rows < 0, 4096:] = 127
    if valid:
        packed[128:] = 23
    assert torch.equal(data, packed[:, :4096])
    assert torch.equal(_unpack_scales(scales), packed[:, 4096:])


def test_valid_swiglu_mxfp8():
    device = _device()
    x = torch.zeros((256, 4096), dtype=torch.bfloat16, device=device)
    x[:, :2048] = 12
    x[:, 2048:] = (torch.arange(2048, device=device) % 17) - 8
    ends = torch.zeros(65, dtype=torch.int32, device=device)
    ends[-1] = 128
    data = torch.full((256, 2048), 23, dtype=torch.uint8, device=device)
    scales = torch.full((256, 64), 23, dtype=torch.uint8, device=device)
    _valid_swiglu_mxfp8[(256, 2)](x, ends, data, scales, 8.0, 1024, SOFTWARE=not x.is_cuda)
    assert (data[128:] == 23).all() and (scales[128:] == 23).all()
    scale = torch.exp2(_unpack_scales(scales)[:128].float() - 127)
    restored = data[:128].view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, dim=1)
    torch.testing.assert_close(restored, x[:128, 2048:].float() * 8)
