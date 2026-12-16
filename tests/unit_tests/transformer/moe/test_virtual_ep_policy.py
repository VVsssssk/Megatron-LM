# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""VEP fixed mapping and communication contracts without CUDA."""

import pytest

from megatron.core.transformer.moe.virtual_ep_group_policy import VirtualEpGroupGeometry
from megatron.core.transformer.moe.virtual_ep_policy import (
    fixed_virtual_ep_layout,
    virtual_ep_target,
)


@pytest.mark.parametrize("size", [4, 8, 16, 32])
def test_home_replica_and_token_groups(size):
    rows = fixed_virtual_ep_layout(256, 64, size)
    geometry = VirtualEpGroupGeometry(64, size, 4096)
    for rank, row in enumerate(rows):
        assert row[:4] == tuple(range(4 * rank, 4 * rank + 4))
        assert len(row) == 256 // size
        assert list(row[4:]) == [
            4 * r + i for r in range(rank % size, 64, size) if r != rank for i in range(4)
        ]
    for token in range(geometry.groups * 2):
        for expert in range(256):
            rank = virtual_ep_target(token, expert, experts=256, ranks=64, virtual_ep_size=size)
            assert rank // size == token % geometry.groups
            assert expert in rows[rank]


@pytest.mark.parametrize("size", [4, 8, 16])
def test_payload_roundtrip(size):
    g = VirtualEpGroupGeometry(64, size, 4096)
    order = g.source_send_permutation()
    assert sorted(order) == list(range(4096))
    for t in range(4096):
        assert order[g.source_return_row(t)] == t
        seed = g.seed_for_token(t)
        for src in [0, 31, 63]:
            row = seed % size * 4096 + src * g.tokens_per_split + t // 64
            assert g.group_row_source(t % g.groups, row) == (src, t)
    assert g.expert_row_capacity(128) >= 6 * g.group_tokens + 127 * g.local_experts


@pytest.mark.parametrize("size", [True, 0, -1, 3, 64, 128])
def test_bad_group(size):
    with pytest.raises(ValueError):
        fixed_virtual_ep_layout(256, 64, size)
    with pytest.raises(ValueError):
        VirtualEpGroupGeometry(64, size, 4096)


def test_vep_router_preserves_ordered_pairs_only_in_frozen_eval():
    from types import SimpleNamespace

    import torch

    from megatron.core.transformer.moe.router import TopKRouter

    config = SimpleNamespace(
        moe_megakernel_backend=None,
        moe_token_dispatcher_type="flex",
        moe_expert_capacity_factor=None,
        moe_router_fusion=False,
        moe_flex_dispatcher_backend="hybridep",
        moe_virtual_expert_load_balance=False,
    )
    router = SimpleNamespace(config=config, training=False)
    assert TopKRouter._dense_route_indices_dtype(router) is None
    assert not TopKRouter._compact_route_probs(router, True)
    router._frozen_vep_compact = True
    with torch.enable_grad(), pytest.raises(RuntimeError, match="frozen evaluation"):
        TopKRouter._dense_route_indices_dtype(router)
    with torch.no_grad():
        assert TopKRouter._dense_route_indices_dtype(router) == torch.int64
        assert TopKRouter._compact_route_probs(router, True)
        router.training = True
        with pytest.raises(RuntimeError, match="frozen evaluation"):
            TopKRouter._dense_route_indices_dtype(router)
    del router._frozen_vep_compact
    assert TopKRouter._dense_route_indices_dtype(router) is None


@pytest.mark.parametrize('size', [4, 8, 16])
def test_gathered_weight_rows(size):
    from megatron.core.transformer.moe.virtual_ep_policy import gathered_weight_rows

    fc1, fc2 = 4096 * 4096, 4096 * 2048
    stride = 4 * (fc1 + fc2) * 33 // 32
    for rank, slots in enumerate(fixed_virtual_ep_layout(256, 64, size)):
        for offset, elements, width in [(0, fc1, 4096), (fc1 * 4 * 33 // 32, fc2, 2048)]:
            rows = gathered_weight_rows(slots, size, 4, stride, offset, elements, width)
            for row, expert in zip(rows, slots):
                team, relative = divmod(row * width, stride)
                assert (team * size + rank % size) * 4 + (relative - offset) // elements == expert
                assert (relative - offset) % elements == 0


def test_gathered_weight_bad_offsets():
    from megatron.core.transformer.moe.virtual_ep_policy import gathered_weight_rows

    for layout, offset in [([0, 1, 2, 3], 3), ([0, 1, 2, 3], 256), ([0, 1, 2, 4], 0)]:
        with pytest.raises(ValueError):
            gathered_weight_rows(layout, 8, 4, 256, offset, 32, 16)


def test_grouped_post_probability_scaling_and_gradients():
    import torch

    from megatron.core.transformer.moe.experts import TEGroupedMLP

    values = torch.tensor([[1.5, -2.25], [2.0, -1.5]], dtype=torch.bfloat16, requires_grad=True)
    probabilities = torch.tensor([0.23, 0.75], requires_grad=True)
    scaled = TEGroupedMLP._apply_post_probs(values, probabilities)
    expected = (values.float() * probabilities[:, None]).bfloat16()
    assert scaled.dtype == torch.bfloat16
    assert torch.equal(scaled, expected)
    scaled.float().sum().backward()
    assert torch.equal(values.grad, probabilities[:, None].expand_as(values).bfloat16())
    assert torch.equal(probabilities.grad, values.float().sum(1))
