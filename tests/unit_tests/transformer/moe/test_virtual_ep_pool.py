# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Host checks for single-slot frozen VEP ownership."""

from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.moe.virtual_ep_allgather_transport import FrozenVepPool


def test_layers_share_until_last_close(monkeypatch):
    event = Mock()
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    pool = FrozenVepPool()
    a, b = object(), object()
    device = torch.device("cpu")
    pool.attach(a, (4, device))
    buf = pool.buffer("weights", (32,), torch.uint8, device)
    pool.attach(b, (4, device))
    assert pool.buffer("weights", (32,), torch.uint8, device) is buf
    stream = Mock()
    pool.acquire(a, stream)
    stream.wait_event.assert_not_called()
    with pytest.raises(RuntimeError):
        pool.acquire(b, stream)
    with pytest.raises(RuntimeError):
        pool.release(b, stream)
    with pytest.raises(RuntimeError):
        pool.detach(b)
    pool.release(a, stream)
    event.record.assert_called_once_with(stream)
    pool.acquire(b, stream)
    stream.wait_event.assert_called_once_with(event)
    pool.release(b, stream)
    pool.detach(b)
    assert pool.buffers["weights"] is buf
    pool.acquire(a, stream)
    pool.release(a, stream)
    pool.detach(a)
    assert not pool.buffers and not pool.users and pool.last_read is None
    with pytest.raises(RuntimeError):
        pool.acquire(a, stream)


def test_pool_refuses_mixed_layouts():
    pool = FrozenVepPool()
    device = torch.device("cpu")
    key = object()
    pool.attach(key, (4, device))
    with pytest.raises(ValueError):
        pool.attach(object(), (8, device))
    with pytest.raises(RuntimeError):
        pool.attach(key, (4, device))
    pool.buffer("mid", (32, 4), torch.uint8, device)
    for shape, dtype in [((16, 4), torch.uint8), ((32, 4), torch.float32)]:
        with pytest.raises(ValueError):
            pool.buffer("mid", shape, dtype, device)
    pool.detach(key)
    pool.attach(object(), (8, device))
