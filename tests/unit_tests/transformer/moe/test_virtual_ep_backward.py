# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import os

import pytest
import torch

from tools.virtual_ep import vep_backward as v


@pytest.mark.parametrize("size", [4, 8, 16])
def test_layout(size):
    ids = torch.tensor(
        [[0, 7, 31, 42, 68, 255], [9, 10, 11, 12, 13, 14], [42, 0, 30, 31, 32, 33]],
        dtype=torch.long,
    )
    hits = torch.zeros_like(ids)
    for j in range(size):
        edges, inv, counts = v.order(ids, size, j)
        valid = inv >= 0
        hits += valid.view_as(hits)
        assert (edges[inv[valid]] == torch.arange(ids.numel())[valid]).all()
        assert (counts % 256 == 0).all()
        packed = torch.repeat_interleave(torch.arange(256 // size), counts)
        assert (
            packed[inv[valid]] == ids.flatten()[valid] // (4 * size) * 4 + ids.flatten()[valid] % 4
        ).all()
    assert (hits == 1).all()


def kernel_device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("Requires a GPU or the Triton interpreter")


def test_adjoint():
    with torch.device(kernel_device()):
        edges = torch.tensor([1, -1, 6, 9, 0, 11])
        inv = torch.full((12,), -1)
        ix = edges >= 0
        inv[edges[ix]] = torch.arange(len(edges))[ix]
        x = torch.arange(8192).view(2, 4096).float() % 13
        z = torch.arange(24576).view(6, 4096).float() % 17
        assert torch.equal((v.expand(x, edges) * z).sum(), (x * v.reduce(z, inv)).sum())


@pytest.mark.parametrize('size', [4, 8, 16])
def test_home_gradient_sum(size):
    # Compare the VEP team mapping with a dense FP64 oracle, including
    # zero probability, uneven counts, and experts with no assigned tokens.
    torch.manual_seed(18)
    groups = 64 // size
    x = torch.randn((groups, 5, 3), dtype=torch.double, requires_grad=True)
    p = torch.rand((groups, 5, 6), dtype=torch.double, requires_grad=True)
    p.data[1, 1, 3] = 0
    w = torch.randn((256, 3, 2), dtype=torch.double, requires_grad=True)
    e = torch.rand((groups, 5, 256)).topk(6).indices
    e[:, :, 0] = 0
    e[e == 255] = 243

    def loss(x, p, w, e):
        return (torch.einsum('...i,...kio->...ko', x, w[e]) * p[..., None]).sum()

    ref = torch.autograd.grad(loss(x, p, w, e), (x, p, w))
    dx = torch.zeros_like(x)
    dp = torch.zeros_like(p)
    dw = torch.zeros_like(w)
    for j in range(size):
        partial = []
        for g in range(groups):
            a = x[g].detach().requires_grad_()
            b = p[g].detach().requires_grad_()
            c = (
                w.detach()
                .reshape(groups, size, 4, 3, 2)[:, j]
                .contiguous()
                .view(-1, 3, 2)
                .requires_grad_()
            )
            edges, inv, splits = v.order(e[g], size, j)
            valid = edges >= 0
            flat = edges[valid]
            slots = torch.repeat_interleave(torch.arange(len(splits)), splits)
            y = (
                torch.einsum('ni,nio->no', a[flat // 6], c[slots[valid[: slots.numel()]]])
                * b.flatten()[flat, None]
            ).sum()
            ga, gb, gc = torch.autograd.grad(y, (a, b, c))
            dx[g] += ga
            dp[g] += gb
            partial.append(gc)
        dw.view(groups, size, 4, 3, 2)[:, j] = torch.stack(partial).sum(0).reshape(groups, 4, 3, 2)
    for a, b in zip((dx, dp, dw), ref):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["s0", "s1", "s2", "s3"])
def test_reverse_order(monkeypatch, mode):
    from types import SimpleNamespace

    events = []
    done = object()
    stream = SimpleNamespace(wait_event=lambda ev: events.append(("wait", ev)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    layer = v.Layer.__new__(v.Layer)
    layer.i = 1
    layer.launched = set()

    def reduce_grad(proj):
        assert proj not in layer.launched
        layer.launched.add(proj)
        events.append(("reduce", proj))

    def gather(direction, after):
        events.append(("gather", direction, after))

    layer.release = lambda direction: events.append(("release", direction))
    layer.engine = SimpleNamespace(
        mode=mode, done=done, slots=[SimpleNamespace(gather=gather), layer]
    )
    layer.reduce_grad = reduce_grad
    layer.start_fc2_grad_reduce()
    layer.start_fc1()
    expected = [("reduce", 1), ("release", 1)]
    if mode == "s0":
        expected.reverse()
    expected.append(("reduce", 0))
    if mode in ("s0", "s1"):
        expected.append(("wait", done))
    if mode == "s3":
        expected.append(("gather", 1, done))
    assert events == expected


def test_no_overwrite_of_busy_slot():
    engine = v.Engine.__new__(v.Engine)
    engine.busy = True
    with pytest.raises(RuntimeError, match="unfinished"):
        engine.begin(None)
    engine.busy = False
    engine.active = (1, 1)
    with pytest.raises(RuntimeError, match="unfinished"):
        engine.begin(None)


def test_excess_capacity_raises():
    ids = torch.zeros(49153, dtype=torch.long)
    with pytest.raises(RuntimeError, match="row budget"):
        v.order(ids, 8, 0)


@pytest.mark.parametrize("size", [8, 16])
def test_sorted_edges_and_inverse(size):
    ids = torch.randint(0, 256, (511, 6), generator=torch.Generator().manual_seed(8))
    for j in range(size):
        edges, inv, splits = v.order(ids, size, j)
        expected = []
        for slot, n in enumerate(splits.tolist()):
            expert = (slot // 4 * size + j) * 4 + slot % 4
            idx = torch.where(ids.flatten() == expert)[0].tolist()
            expected.extend(idx + [-1] * (n - len(idx)))
        assert edges[: len(expected)].tolist() == expected
        assert (edges[len(expected) :] == -1).all()
        assert torch.equal((inv >= 0), ids.flatten() // 4 % size == j)


def test_unique_placement_kernel():
    with torch.device(kernel_device()):
        # Include a gap, an empty expert, final partial tile and nonlocal edges.
        slots = torch.tensor([0, 0, 2, 2, 3, 3])
        indices = torch.tensor([4, 2, 0, 3, 1, 5])
        starts = torch.tensor([0, 2, 2, 4])
        offsets = torch.tensor([0, 4, 4])
        edges = torch.full((8,), -1)
        inv = torch.empty_like(indices)
        v._place[(1,)](slots, indices, starts, offsets, edges, inv, len(indices), 3, 8, 8)
        assert inv.tolist() == [4, -1, 1, 5, 0, -1]
        assert edges.tolist() == [4, 2, -1, -1, 0, 3, -1, -1]


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("match_sum", [False, True])
def test_weighted_return_vjp(monkeypatch, empty, match_sum):
    from types import SimpleNamespace

    # Exercise the autograd boundary with identity collectives, including a
    # zero-probability edge whose probability gradient must not vanish.
    with torch.device(kernel_device()):
        torch.manual_seed(77)
        edges = torch.tensor([6, 2, -1, 0, 7, 5, -1])
        if empty:
            edges.fill_(-1)
        inv = torch.full((12,), -1)
        valid = edges >= 0
        inv[edges[valid]] = torch.arange(len(edges))[valid]
        raw = torch.randn((7, 4096)).bfloat16().requires_grad_()
        prob = torch.tensor([0.0, 0.5, 0.25, 1.0, 0.125, 0.75, 0.5], requires_grad=True)
        dy = torch.randn((2, 4096)).bfloat16()
        eng = SimpleNamespace(
            match_sum=match_sum, exchange=torch.empty_like(dy), stamp=lambda k: None
        )
        layer = SimpleNamespace(i=0, engine=eng, queued=True, wait=lambda direction: None)
        monkeypatch.setattr(v, "scatter", lambda x, e: x)
        monkeypatch.setattr(v, "combine", lambda x, e: x)
        actual = v.Return.apply(raw, edges, inv, layer, prob)
        weighted = (raw.float() * prob[:, None]).bfloat16()
        ref = torch.zeros((2, 4096), dtype=torch.float32)
        for j in range(6):
            r = inv[j::6]
            ref += torch.where((r >= 0)[:, None], weighted[r.clamp_min(0)].float(), 0.0)
        expected = ref.bfloat16()
        g = torch.autograd.grad(actual, (raw, prob), dy)
        want = torch.autograd.grad(expected, (raw, prob), dy)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(g[0], want[0], rtol=0, atol=0)
        if match_sum:
            torch.testing.assert_close(g[1], want[1], rtol=0, atol=0)
        else:
            torch.testing.assert_close(g[1], want[1], rtol=2e-5, atol=1e-4)
        if not empty:
            assert g[1][0] != 0


@pytest.mark.parametrize("vsize", [8, 16])
def test_seed_layout(vsize):
    with torch.device(kernel_device()):
        x = (torch.arange(4096) % 199).bfloat16().view(-1, 1)
        out = torch.empty_like(x)
        v.pack_seed_bf16[(4,)](x, out, 4096, 1, 64, vsize, 1024)
        expected = x.view(64, vsize, 64 // vsize, 1).permute(2, 1, 0, 3).reshape_as(out)
        assert torch.equal(out, expected)


@pytest.mark.parametrize("packed", [False, True])
def test_overlap_dispatch(monkeypatch, packed):
    from types import SimpleNamespace

    with torch.device(kernel_device()):
        x = (
            torch.tensor([1.0, -2.0])
            .bfloat16()[:, None]
            .expand(-1, 4096)
            .contiguous()
            .requires_grad_()
        )
        wire = x.detach()
        if packed:
            wire = torch.empty((2, 4224), dtype=torch.uint8)
            v.quantize_rows[(1, 32)](x.detach(), wire, 2, 4096, 1, 1, False, 2, 128)
        p = torch.arange(12, dtype=torch.float32).view(2, 6).requires_grad_()
        ids = p.detach().long()
        edges = torch.tensor([1, -1, 6, 11, 0])
        inv = torch.full((12,), -1)
        valid = edges >= 0
        inv[edges[valid]] = torch.arange(5)[valid]
        waits = []
        eng = SimpleNamespace(
            overlap=True,
            packed=packed,
            fast=True,
            v=8,
            rank=0,
            tx="activation",
            headers="header",
            forward_input=wire,
            exchange=torch.empty_like(x),
            header_output=torch.cat([p.detach(), ids.float()], 1),
            stamp=lambda name: None,
        )
        layer = SimpleNamespace(engine=eng, i=0, start_fc1=lambda: None)

        def ordered(logical, *args, **kwargs):
            assert waits == ["header"] and torch.equal(logical, ids)
            return edges, inv, torch.tensor([5])

        monkeypatch.setattr(v, "order", ordered)
        monkeypatch.setattr(v, "combine", lambda value, e: value)
        with monkeypatch.context() as m:
            m.setattr(
                torch.cuda,
                "current_stream",
                lambda *a, **k: SimpleNamespace(wait_stream=waits.append),
            )
            act, prob, *_ = v.Dispatch.apply(x, p, ids, layer)
        assert waits == ["header", "activation"]
        assert torch.equal(act, x[(edges // 6).clamp_min(0)] * valid[:, None])
        assert torch.equal(prob, p.flatten()[edges.clamp_min(0)] * valid)
        dx, dp = torch.autograd.grad(
            (act, prob), (x, p), (torch.ones_like(act), torch.ones_like(prob))
        )
        assert torch.equal(dx, torch.full_like(x, 2))
        assert torch.equal(dp, (inv >= 0).view_as(p).float())


@pytest.mark.parametrize("size,alignment", [(8, 256), (8, 128), (16, 256)])
def test_stable_histogram(size, alignment):
    with torch.device(kernel_device()):
        torch.manual_seed(17)
        ids = torch.randint(0, 256, (128, 6))
        ids[::5] = 0
        p = torch.randn(ids.shape)
        header = torch.cat((p, ids.float()), 1)
        for rank in (0, size - 1):
            edges, inv, splits = v.order(ids, size, rank, alignment, compact=True)
            out, back, counts, prob = v.stable_order(header, size, rank, alignment, edges.numel())
            assert torch.equal(out, edges)
            assert torch.equal(back, inv)
            assert torch.equal(counts, splits)
            assert torch.equal(prob, p.flatten()[edges.clamp_min(0)].masked_fill(edges < 0, 0))


@pytest.mark.parametrize("valid", [0, 3, 6])
def test_zero_tail(valid):
    with torch.device(kernel_device()):
        a = torch.ones((6, 4096), dtype=torch.bfloat16)
        v._zero_tail[(6,)](a, torch.tensor([0, valid]), 1, 4096)
        assert (a[:valid] == 1).all() and (a[valid:] == 0).all()


def test_inline_permute():
    with torch.device(kernel_device()):
        source = torch.tensor([1.0, -2.0]).bfloat16().reshape(2, 1).expand(2, 4096).contiguous()
        edges = torch.full((128,), -1)
        edges[:3] = torch.tensor([6, 2, 9])
        x = source.new_empty((128, 4096))
        data = x.new_empty(x.shape, dtype=torch.uint8)
        scales = data.new_empty((128, 128))
        v._pack_rows_bf16[(128, 4)](source, edges, x, data, scales, 4096, 1024)
        expected = source[edges.clamp_min(0) // 6] * (edges[:, None] >= 0)
        assert torch.equal(expected, x)
        unpack = scales.view(32, 32, 4, 4).permute(2, 1, 0, 3).reshape(128, 128)
        actual = data.view(torch.float8_e4m3fn).float() * torch.exp2(
            unpack.float() - 127
        ).repeat_interleave(32, 1)
        assert torch.equal(actual, expected)


def test_direct_expert_vjp(monkeypatch):
    """Use dense projections to isolate adjoint wiring and early FC2 publication."""
    from types import SimpleNamespace

    torch.manual_seed(224)
    x = torch.randn(7, 4, dtype=torch.double, requires_grad=True)
    w1 = torch.randn(6, 4, dtype=x.dtype, requires_grad=True)
    w2 = torch.randn(4, 3, dtype=x.dtype, requires_grad=True)
    dy = torch.randn_like(x)
    events = []

    def forward(z):
        a, b = z.chunk(2, dim=1)
        return torch.nn.functional.silu(a) * b

    def backward(g, z):
        with torch.enable_grad():
            a = z.detach().requires_grad_()
            return torch.autograd.grad(forward(a), a, g)[0]

    def project(w, act, splits, offsets, rows, **kw):
        assert offsets.tolist() == [0, 7] and rows == 7
        return act @ w.t()

    def vjp(w, act, g, *args):
        events.append('fc2' if w is w2 else 'fc1')
        w.main_grad = g.t() @ act
        return g @ w

    monkeypatch.setattr(v, "_quantized", lambda a, s: a)
    monkeypatch.setattr(v, "_project", project)
    monkeypatch.setattr(v, "_projection_vjp", vjp)
    layer = SimpleNamespace(
        engine=SimpleNamespace(inline=False, fused_mid=False, stamp=lambda k: None),
        gate=SimpleNamespace(_glu_forward=forward, _glu_backward=backward),
        i=0,
        pre_buffer=None,
        out_buffer=None,
        fc1=w1,
        fc2=w2,
        start_fc2_grad_reduce=lambda: events.append("reduce2"),
    )
    out = v.DirectExperts.apply(x, torch.tensor([7]), layer)
    want = forward(x @ w1.t()) @ w2.t()
    dx = torch.autograd.grad(out, x, dy)[0]
    grads = torch.autograd.grad(want, (x, w1, w2), dy)
    torch.testing.assert_close(out, want)
    torch.testing.assert_close((dx, w1.main_grad, w2.main_grad), grads)
    assert events == ["fc2", "reduce2", "fc1"]


@pytest.mark.parametrize("size", [8, 16])
def test_reuse_seed_buffers(size):
    with torch.device(kernel_device()):
        values = (torch.arange(4096) % 139).bfloat16().view(4096, 1)
        send = torch.empty_like(values)
        v.pack_seed_bf16[(4,)](values, send, 4096, 1, 64, size, 1024)
        output = torch.empty_like(send)
        v.unpack_seed_bf16[(4,)](send, output, 4096, 1, 64, size, 1024)
        assert torch.equal(values, output)


@pytest.mark.parametrize("peers", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("blocks", [0, 2])
def test_grad_exchange_owner_sum(peers, dtype, blocks):
    # Uneven tile tail and more than one tile per persistent program.
    with torch.device(kernel_device()):
        shards = torch.randn(peers, peers, 4, 823).to(dtype)
        for owner in [0, peers - 1]:
            receive = shards[:, owner].contiguous()
            out = torch.empty(4, 823)
            v.sum_shards(receive, out, blocks)
            torch.testing.assert_close(out, shards[:, owner].float().sum(0), rtol=1e-5, atol=1e-6)


def test_grad_exchange_invalid_shape():
    with pytest.raises(ValueError):
        v.sum_shards(torch.empty(29), torch.empty(7))
