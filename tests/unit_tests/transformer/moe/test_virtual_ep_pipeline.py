# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Verify the return pipeline and alignment using the Triton interpreter or CUDA."""

import os

import pytest
import torch

from megatron.core.transformer.moe.ops.virtual_ep_group_kernels import (
    prefix_local_routes,
    unpack_seed_bf16,
)
from megatron.core.transformer.moe.virtual_ep_te import _weighted_reduce


@pytest.fixture
def device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA or TRITON_INTERPRET=1")
    return "cuda"


@pytest.mark.parametrize("parts", [1, 2, 4])
def test_return_pipeline(device, parts):
    # Four execution ranks, two groups. Each seed receives four rows per source.
    ranks, size, tokens, hidden = 8, 4, 32, 32
    n = size * tokens
    experts = (torch.arange(n * hidden, device=device) % 37).to(torch.bfloat16).view(n, hidden)
    inv = torch.arange(n * 6, device=device, dtype=torch.int32).view(n, 6) % n
    inv[::2, 2:] = -1
    inv[::7, :] = -1
    probs = (torch.arange(n, device=device).float() % 8) / 8
    expected = torch.zeros((n, hidden), device=device)
    for k in range(6):
        idx = inv[:, k].long()
        scaled = (experts[idx].float() * probs[idx, None]).bfloat16()
        expected[idx >= 0] += scaled[idx >= 0].float()
    output = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
    # Triton's CPU interpreter truncates float32 -> BF16. These inputs have
    # exact products, so only the final sum requires emulating that conversion.
    # CUDA must agree with the native PyTorch round-to-nearest-even result.
    if device == "cpu":
        expected = (expected.view(torch.int32) & -65536).view(torch.float32)
    for p in range(parts):
        partial = torch.empty((n // parts, hidden), device=device, dtype=torch.bfloat16)
        _weighted_reduce[(n // parts, 1)](
            experts, inv, probs, partial, hidden, 6, hidden, p, parts, tokens // ranks
        )
        ref = expected.view(size, ranks, parts, -1, hidden)[:, :, p].reshape_as(partial)
        assert torch.equal(partial, ref.bfloat16())
        # Each AllToAll source supplies its own slice in original token order.
        t = tokens // parts
        ids = torch.arange(t, device=device)
        seeds = (ids % (ranks // size)) * size + (ids // (ranks // size)) % size
        incoming = torch.empty((t, hidden), dtype=torch.bfloat16, device=device)
        incoming[seeds * (t // ranks) + ids // ranks] = (
            (ids + p * t)[:, None].expand(-1, hidden).bfloat16()
        )
        unpack_seed_bf16[(t,)](
            incoming, output[p * t : (p + 1) * t], t, hidden, ranks, size, hidden
        )
    assert torch.equal(
        output, torch.arange(tokens, device=device)[:, None].expand(-1, hidden).bfloat16()
    )


@pytest.mark.parametrize("alignment", [64, 128, 256])
def test_storage_offsets(device, alignment):
    counts = torch.tensor(
        [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512] + [0] * 52,
        dtype=torch.int32,
        device=device,
    )
    offsets = counts.new_empty(65)
    error = counts.new_zeros(1)
    physical = max(alignment, 128)
    splits = ((counts + alignment - 1) // alignment) * alignment
    for budget in (40960, 128):
        prefix_local_routes[(1,)](
            counts, offsets, torch.empty_like(counts), error, 64, physical, budget, 64
        )
        assert (offsets % 128 == 0).all()
        assert (offsets[:-1] + splits <= offsets[1:]).all()
        assert (splits >= counts).all()
        assert int(error.item()) == int(offsets[-1] > budget)
