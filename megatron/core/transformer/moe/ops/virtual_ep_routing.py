# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checked real-route mapping to fixed virtual groups, including physical width4096."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dense(
    Routes,
    Probs,
    Lookup,
    Physical,
    Weights,
    Error,
    T: tl.constexpr,
    E: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    BE: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.arange(0, BE)
    selected = tl.load(
        Routes + token[:, None] * E + expert[None, :],
        (token[:, None] < T) & (expert[None, :] < E),
        other=0,
    )
    count = tl.sum(selected.to(tl.int32), 1)
    invalid = (token < T) & (count != 0) & (count != K)
    target = (token[:, None] % (R // V)) * V + (expert[None, :] // (E // R)) % V
    physical = tl.load(
        Lookup + expert[None, :] * R + target,
        (token[:, None] < T) & (expert[None, :] < E),
        other=-1,
    )
    valid = (physical >= 0) & (physical < W)
    invalid |= tl.sum((selected & ~valid).to(tl.int32), 1) != 0
    if tl.sum(invalid.to(tl.int32), 0):
        tl.atomic_or(Error, 1)
    prob = tl.load(
        Probs + token[:, None] * E + expert[None, :],
        (token[:, None] < T) & (expert[None, :] < E),
        other=0,
    )
    store = selected & valid & (token[:, None] < T)
    safe = tl.maximum(physical, 0)
    tl.store(Physical + token[:, None] * W + safe, True, store)
    tl.store(Weights + token[:, None] * W + safe, prob, store)


@triton.jit
def _compact(
    Ids,
    Probs,
    Lookup,
    Physical,
    Weights,
    Error,
    T: tl.constexpr,
    E: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    BK: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0) * B + tl.arange(0, B)
    column = tl.arange(0, BK)
    ids = tl.load(
        Ids + token[:, None] * K + column[None, :],
        (token[:, None] < T) & (column[None, :] < K),
        other=-1,
    ).to(tl.int32)
    selected = (column[None, :] < K) & (ids >= 0)
    invalid_id = (column[None, :] < K) & ((ids < -1) | (ids >= E))
    for j in tl.static_range(K):
        other = tl.load(Ids + token * K + j, token < T, other=-1)
        invalid_id |= selected & (column[None, :] > j) & (ids == other[:, None])
    count = tl.sum(selected.to(tl.int32), 1)
    invalid = (token < T) & (
        ((count != 0) & (count != K)) | (tl.sum(invalid_id.to(tl.int32), 1) != 0)
    )
    safe_ids = tl.minimum(tl.maximum(ids, 0), E - 1)
    target = (token[:, None] % (R // V)) * V + (safe_ids // (E // R)) % V
    physical = tl.load(Lookup + safe_ids * R + target, token[:, None] < T, other=-1)
    valid = (physical >= 0) & (physical < W)
    invalid |= tl.sum((selected & ~valid).to(tl.int32), 1) != 0
    if tl.sum(invalid.to(tl.int32), 0):
        tl.atomic_or(Error, 1)
    prob = tl.load(
        Probs + token[:, None] * K + column[None, :],
        (token[:, None] < T) & (column[None, :] < K),
        other=0,
    )
    store = selected & valid & (ids < E) & (token[:, None] < T)
    safe = tl.maximum(physical, 0)
    tl.store(Physical + token[:, None] * W + safe, True, store)
    tl.store(Weights + token[:, None] * W + safe, prob, store)


def map_virtual_ep_routes(probs, routes, lookup, *, virtual_ep_size, topk, physical_width):
    if torch.is_grad_enabled() or probs.requires_grad:
        raise RuntimeError("Virtual-EP routing supports frozen no-grad forward only.")
    if (
        not probs.is_cuda
        or not routes.is_cuda
        or not lookup.is_cuda
        or probs.device != routes.device
        or lookup.device != routes.device
        or probs.ndim != 2
        or probs.shape != routes.shape
        or lookup.ndim != 2
        or lookup.dtype != torch.int64
        or not lookup.is_contiguous()
        or not probs.is_contiguous()
        or not routes.is_contiguous()
    ):
        raise ValueError(
            "Virtual-EP mapping needs same-device contiguous routes/probabilities and lookup."
        )
    experts, ranks = lookup.shape
    if (
        not 0 < experts <= 512
        or not 1 < ranks <= 64
        or experts % ranks
        or isinstance(virtual_ep_size, bool)
        or not isinstance(virtual_ep_size, int)
        or not 0 < virtual_ep_size < ranks
        or ranks % virtual_ep_size
        or not 0 < topk <= min(16, experts)
        or physical_width != ranks * (experts // virtual_ep_size)
        or not 0 < physical_width <= 4096
    ):
        raise ValueError("Unsupported virtual-EP routing shape/topology.")
    if probs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Virtual-EP probabilities require a supported floating dtype.")
    dense = routes.dtype == torch.bool
    if dense:
        if routes.size(1) != experts:
            raise ValueError("Dense logical routes need one column per expert.")
    elif routes.dtype not in (torch.int16, torch.int32, torch.int64) or routes.size(1) != topk:
        raise ValueError("Compact logical routes need topk integer IDs.")
    physical = torch.zeros((routes.size(0), physical_width), dtype=torch.bool, device=routes.device)
    weights = probs.new_zeros(physical.shape)
    error = torch.zeros((), dtype=torch.int32, device=routes.device)
    if routes.size(0):
        arguments = (
            routes,
            probs,
            lookup,
            physical,
            weights,
            error,
            routes.size(0),
            experts,
            ranks,
            virtual_ep_size,
            topk,
            physical_width,
        )
        if dense:
            _dense[(triton.cdiv(routes.size(0), 8),)](
                *arguments, triton.next_power_of_2(experts), 8, num_warps=4
            )
        else:
            _compact[(triton.cdiv(routes.size(0), 64),)](
                *arguments, triton.next_power_of_2(topk), 64, num_warps=4
            )
    torch._assert_async(
        error == 0, "Invalid virtual-EP real routes, duplicate IDs or unavailable expert."
    )
    return physical, weights
