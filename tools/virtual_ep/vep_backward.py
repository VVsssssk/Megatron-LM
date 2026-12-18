# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed DSv4 EP64 VJP benchmark. Uses single-stream autograd and explicit gradient flush."""

import copy

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from megatron.core.fp8_utils import get_fp8_context
from megatron.core.transformer.moe.experts import (
    GroupedMLPSubmodules,
    TEGroupedMLP,
    _VirtualExpertFC2WgradStore,
)
from megatron.core.transformer.moe.ops.virtual_ep_group_kernels import (
    pack_seed_bf16,
    quantize_rows,
    unpack_seed_bf16,
)
from megatron.core.transformer.moe.virtual_ep_te import (
    _permute_mxfp8,
    _quantize_block,
    _round_bf16,
    _scale_index,
    _valid_swiglu_mxfp8,
    _weighted_reduce,
)


@triton.jit
def _reduce(X, Inv, Out, H: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    y = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(6):
        r = tl.load(Inv + t * 6 + j)
        y += tl.load(X + tl.maximum(0, r) * H + col, r >= 0, other=0).to(tl.float32)
    tl.store(Out + t * H + col, y)


@triton.jit
def _expand(X, Edges, Out, H: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    t = tl.load(Edges + r)
    y = tl.load(X + (tl.maximum(0, t) // 6) * H + col, t >= 0, other=0)
    tl.store(Out + r * H + col, y)


def expand(x, edges):
    y = x.new_empty((edges.numel(), 4096))
    _expand[(edges.numel(), 4)](x.contiguous(), edges, y, 4096, 1024)
    return y


def reduce(x, inv, y=None):
    if y is None:
        y = x.new_empty((inv.numel() // 6, 4096))
    _reduce[(y.shape[0], 4)](x.contiguous(), inv, y, 4096, 1024)
    return y


@triton.jit
def _place(
    Slots,
    Index,
    Prefix,
    Offset,
    Edges,
    Inv,
    Size,
    Count: tl.constexpr,
    Capacity: tl.constexpr,
    B: tl.constexpr,
):
    j = tl.program_id(0) * B + tl.arange(0, B)
    slot = tl.load(Slots + j, j < Size, other=Count)
    idx = tl.load(Index + j, j < Size, other=0)
    base = tl.load(Prefix + slot, slot < Count, other=0)
    dst = tl.load(Offset + slot, slot < Count, other=0) + j - base
    valid = (slot < Count) & (dst < Capacity)
    tl.store(Inv + idx, tl.where(valid, dst, -1), j < Size)
    tl.store(Edges + dst, idx, valid)


def order(ids, v, rank, alignment=256, compact=False):
    """Build padded row and inverse maps in weight-team order with stable top-k edges."""
    # Stable edge order, with non-local tokens at the end.
    e = ids.flatten().long()
    n = 256 // v
    local = e // 4 % v == rank % v
    slot = torch.where(local, e // (4 * v) * 4 + e % 4, n)
    sorted_slots, idx = slot.sort(stable=True)
    ends = torch.searchsorted(sorted_slots, torch.arange(n + 1, device=e.device))
    counts = ends[1:] - ends[:-1]
    splits = (counts + alignment - 1) // alignment * alignment
    offsets = splits.cumsum(0) - splits
    cap = 65536 if v == 16 else (43008 if compact else 49152)
    torch._assert_async(splits.sum() <= cap, 'VEP training replay exceeded row budget')
    if compact and e.is_cuda:
        # Stable sorted positions map bijectively to local rows. No atomics.
        inv = e.new_empty(e.shape)
        edges = e.new_full((cap,), -1)
        _place[(triton.cdiv(e.numel(), 512),)](
            sorted_slots, idx, ends, offsets, edges, inv, e.numel(), n, cap, 512
        )
        return edges, inv, splits
    base = (offsets - ends[:-1]).clamp_min(0)
    row = torch.arange(e.numel(), device=e.device) + base[sorted_slots.clamp_max(n - 1)]
    ok = (sorted_slots < n) & (row < cap)
    row = torch.where(ok, row, -1)
    inv = e.new_empty(e.shape)
    inv.scatter_(0, idx, row)
    # Map each output row to a sorted edge. Avoid having every non-local
    # edge issue a write to a shared sentinel under deterministic indexing.
    positions = torch.arange(cap, device=e.device)
    group = torch.searchsorted(offsets + splits, positions, right=True)
    g = group.clamp_max(n - 1)
    within = positions - offsets[g]
    valid = (group < n) & (within < counts[g])
    src = (ends[g] + within).clamp(min=0, max=e.numel() - 1)
    edges = torch.where(valid, idx[src], -1)
    return edges, inv, splits


def scatter(x, engine):
    """Stripe source tokens across groups, then broadcast seeds within each group."""
    h = x.shape[-1]
    x = x.view(64, engine.v, 64 // engine.v, h).permute(2, 1, 0, 3).contiguous().view(4096, h)
    seed = torch.empty_like(x)
    dist.all_to_all_single(seed, x, group=engine.world)
    y = engine.exchange if engine.fast and h == 4096 else x.new_empty((4096 * engine.v, h))
    assert x.dtype == y.dtype
    dist.all_gather_into_tensor(y, seed, group=engine.execution)
    return y


def combine(x, engine):
    """Sum execution-rank contributions and undo the source token stripe."""
    h = x.shape[-1]
    seed = x.new_empty((4096, h))
    dist.reduce_scatter_tensor(seed, x.contiguous(), group=engine.execution)
    y = torch.empty_like(seed)
    dist.all_to_all_single(y, seed, group=engine.world)
    return y.view(64 // engine.v, engine.v, 64, h).permute(2, 1, 0, 3).contiguous().view(4096, h)


@triton.jit
def _local_histogram(Header, Counts, R, V: tl.constexpr, B: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    j = tile * B + tl.arange(0, B)
    logical = tl.load(Header + j // 6 * 12 + 6 + j % 6).to(tl.int32)
    slot = logical // (4 * V) * 4 + logical % 4
    bins = tl.arange(0, N)
    hits = (logical // 4 % V == R)[:, None] & (slot[:, None] == bins[None, :])
    tl.store(Counts + bins * tl.num_programs(0) + tile, tl.sum(hits.to(tl.int32), 0))


@triton.jit
def _local_scatter(
    Header,
    Prior,
    Starts,
    Edges,
    Inv,
    Prob,
    R,
    V: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    CAP: tl.constexpr,
):
    tile = tl.program_id(0)
    j = tile * B + tl.arange(0, B)
    p = j // 6 * 12 + j % 6
    logical = tl.load(Header + p + 6).to(tl.int32)
    slot = logical // (4 * V) * 4 + logical % 4
    hit = logical // 4 % V == R
    bins = tl.arange(0, N)
    hits = hit[:, None] & (slot[:, None] == bins[None, :])
    # A fixed edge order keeps columnwise quantization and weight gradients deterministic.
    ordinal = tl.sum(tl.where(hits, tl.cumsum(hits.to(tl.int32), 0), 0), 1)
    dst = tl.load(Starts + slot) + tl.load(Prior + slot * tl.num_programs(0) + tile) + ordinal - 1
    valid = hit & (dst < CAP)
    tl.store(Inv + j, tl.where(valid, dst, -1))
    tl.store(Edges + dst, j, valid)
    tl.store(Prob + dst, tl.load(Header + p, hit, other=0.0), valid)


def stable_order(header, v, rank, alignment, cap):
    """Histogram tiles in source order and assign distinct stable rows without sorting."""
    size = header.shape[0] * 6
    n = 256 // v
    block = 128
    if size % block or header.shape[1] != 12 or not header.is_contiguous():
        raise ValueError("Expected whole contiguous route tiles")
    tiles = size // block
    counts = header.new_empty((n, tiles), dtype=torch.int32)
    _local_histogram[(tiles,)](header, counts, rank % v, v, block, n)
    ends = counts.cumsum(1, dtype=torch.int32)
    splits = ((ends[:, -1] + alignment - 1) // alignment * alignment).long()
    offsets = splits.cumsum(0) - splits
    torch._assert_async(splits.sum() <= cap, "VEP training replay exceeded row budget")
    edges = header.new_full((cap,), -1, dtype=torch.long)
    inv = edges.new_empty(size)
    prob = header.new_zeros(cap)
    _local_scatter[(tiles,)](
        header, ends - counts, offsets, edges, inv, prob, rank % v, v, block, n, cap
    )
    return edges, inv, splits, prob


@triton.jit
def _pack_rows_bf16(Source, Edges, Packed, Data, Scales, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    edge = tl.load(Edges + row)
    col = tl.program_id(1) * B + tl.arange(0, B)
    value = tl.load(Source + (tl.maximum(edge, 0) // 6) * H + col, edge >= 0, other=0.0)
    # Keep BF16 operands for Wgrad. Never construct the column layout from rounded row data.
    tl.store(Packed + row * H + col, value)
    data, scale = _quantize_block(value.to(tl.float32).reshape(1, B), 1, B)
    tl.store(Data + row * H + col, data.reshape(B))
    sc = tl.program_id(1) * (B // 32) + tl.arange(0, B // 32)
    tl.store(Scales + _scale_index(row, sc, H), scale.reshape(B // 32))


def _wrap_rows(data, scales, splits, offsets):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor import GroupedTensorStorage, MXFP8Quantizer

    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    q.optimize_for_gemm = True
    q.internal = True
    return GroupedTensorStorage(
        shape=tuple(data.shape),
        dtype=torch.bfloat16,
        num_tensors=splits.numel(),
        quantizer=q,
        data=data.flatten(),
        scale_inv=scales.flatten(),
        first_dims=splits,
        tensor_offsets=offsets * data.shape[1],
        with_gemm_swizzled_scales=True,
    )


class Dispatch(torch.autograd.Function):
    """Autograd boundary for token exchange and differentiable router probabilities."""

    @staticmethod
    def forward(ctx, x, p, ids, layer):
        engine = layer.engine
        ctx.layer = layer
        if engine.overlap:
            torch.cuda.current_stream().wait_stream(engine.headers)
            header = engine.header_output
        elif engine.fast:
            torch.cuda.current_stream().wait_stream(engine.tx)
            full = engine.exchange
        else:
            full = scatter(x, engine)
        if not engine.overlap:
            header = scatter(torch.cat([p.float(), ids.float()], -1), engine)
        if getattr(engine, "stable", False):
            edges, inv, splits, prob = stable_order(
                header, engine.v, engine.rank, engine.alignment, 43008 if engine.v == 8 else 65536
            )
        else:
            edges, inv, splits = order(
                header[:, 6:].int(),
                engine.v,
                engine.rank,
                alignment=getattr(engine, "alignment", 256),
                compact=engine.fast,
            )
            prob = header[:, :6].reshape(-1)[edges.clamp_min(0)].masked_fill(edges < 0, 0)
        ctx.save_for_backward(edges, inv)
        ctx.dtype = p.dtype
        ctx.mark_non_differentiable(splits, edges, inv)
        if engine.overlap:
            torch.cuda.current_stream().wait_stream(engine.tx)
            full = engine.forward_input
        if getattr(engine, "inline", False):
            if engine.static:
                act = layer.act_buffer.detach()
                data, scales = engine.row_data, engine.row_scales
            else:
                act = x.new_empty((edges.numel(), 4096))
                data = act.new_empty(act.shape, dtype=torch.uint8)
                scales = data.new_empty((edges.numel(), 128))
            _pack_rows_bf16[(edges.numel(), 4)](
                full, edges, act, data, scales, 4096, 1024, num_warps=4
            )
            layer.packed_input = (data, scales)
        elif engine.packed:
            # Dequantize selected rows for TE to construct its training layouts.
            # This opt-in wire format changes the operands available for Wgrad.
            act = x.new_empty((edges.numel(), 4096))
            _permute_mxfp8[(edges.numel(), 4)](full, edges // 6, act, 4096, 1024, num_warps=4)
        else:
            act = expand(full, edges)
        return act, prob.to(p.dtype), splits, edges, inv

    @staticmethod
    def backward(ctx, dx, dp, *args):
        l = ctx.layer
        l.start_fc1()
        edges, inv = ctx.saved_tensors
        full = reduce(dx, inv, l.engine.exchange)
        prob = dp.float()[inv.clamp_min(0)].masked_fill(inv < 0, 0).view(-1, 6)
        x = combine(full, l.engine)
        p = combine(prob, l.engine)
        l.engine.stamp(f'{l.i}.dx')
        return x, p.to(ctx.dtype), None, None


class DeferredProbabilityMLP(TEGroupedMLP):
    """The caller must feed the raw FC2 output to the differentiable weighted return."""

    @staticmethod
    def _apply_post_probs(output, post_probs):
        if output.dtype != torch.bfloat16 or post_probs.dtype != torch.float32:
            raise TypeError("Expected BF16 experts and FP32 probabilities")
        return output


@triton.jit
def _edge_grad(
    DY,
    X,
    P,
    Edges,
    DX,
    DP,
    H: tl.constexpr,
    SOFTWARE: tl.constexpr,
    MATCH_SUM: tl.constexpr = False,
):
    row = tl.program_id(0)
    edge = tl.load(Edges + row)
    col = tl.arange(0, H)
    active = edge >= 0
    dst = row * H + col
    dy = tl.load(DY + (tl.maximum(edge, 0) // 6) * H + col, active, other=0).to(tl.float32)
    raw = tl.load(X + dst, active, other=0).to(tl.float32)
    scale = tl.load(P + row, active, other=0).to(tl.float32)
    tl.store(DX + dst, _round_bf16(dy * scale, SOFTWARE))
    # A row owns its entire dot product, including when p == 0.
    if MATCH_SUM:
        tl.store(DP + dst, raw * dy)
    else:
        tl.store(DP + row, tl.sum(raw * dy, 0))


def weighted_forward(raw, prob, inv, out):
    """Use the frozen kernel's per-edge BF16 rounding before FP32 accumulation."""
    if raw.dtype != torch.bfloat16 or prob.dtype != torch.float32 or out.dtype != raw.dtype:
        raise TypeError("Expected BF16 data and FP32 probabilities")
    if (
        raw.shape != (prob.numel(), 4096)
        or out.shape != (inv.numel() // 6, 4096)
        or inv.numel() % 6
    ):
        raise ValueError("Invalid packed expert or inverse map shape")
    if not all(t.is_contiguous() for t in (raw, prob, inv, out)):
        raise ValueError("Weighted return requires contiguous tensors")
    _weighted_reduce[(out.shape[0], 4)](
        raw, inv, prob, out, 4096, 6, 1024, SOFTWARE=not raw.is_cuda, num_warps=4
    )
    return out


def weighted_backward(dy, raw, prob, edges, match_sum=True):
    """Differentiate the local reduction using the unscaled, saved FC2 output."""
    dx = torch.empty_like(raw)
    dp = prob.new_empty(raw.shape) if match_sum else torch.empty_like(prob)
    _edge_grad[(edges.numel(),)](
        dy.contiguous(), raw, prob, edges, dx, dp, 4096, not raw.is_cuda, match_sum, num_warps=4
    )
    return dx, dp.sum(dim=1) if match_sum else dp


class Return(torch.autograd.Function):
    """Return expert outputs and launch on-demand reverse fetch before dY exchange."""

    @staticmethod
    def forward(ctx, y, edges, inv, layer, prob):
        ctx.layer = layer
        ctx.weighted = prob is not None
        if ctx.weighted:
            ctx.save_for_backward(edges, y, prob)
            local = weighted_forward(y, prob, inv, layer.engine.exchange)
        else:
            ctx.save_for_backward(edges)
            local = reduce(y, inv, layer.engine.exchange)
        e = layer.engine
        if getattr(e, "pooled", False):
            # The joined input transfers are complete. Reuse their staging buffers
            # for the inverse collectives. Only the returned activation escapes.
            dist.reduce_scatter_tensor(e.seed, local, group=e.execution)
            dist.all_to_all_single(e.send, e.seed, group=e.world)
            out = layer.return_buffer.detach()
            unpack_seed_bf16[(16384,)](e.send, out, 4096, 4096, 64, e.v, 1024)
            return out
        return combine(local, e)

    @staticmethod
    def backward(ctx, dy):
        l = ctx.layer
        e = l.engine
        e.stamp(f'{l.i}.dy')
        if not l.queued:
            if e.mode == "s2":
                e.ce.wait_event(e.done)
            l.gather(1)
        if getattr(e, "reverse", False):
            e.columns.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(e.columns):
                if e.trim:
                    # Forward SwiGLU and both GEMMs read aligned rows only.
                    # Initialize the rest just before TE reads the full input.
                    _zero_tail[(len(l.pre_buffer),)](
                        l.pre_buffer, l.splits.cumsum(0), l.splits.numel() - 1, 4096
                    )
                l.wgrad_inputs = (
                    _quantized(l.act_buffer, l.splits, False),
                    _quantized(l.gate._glu_forward(l.pre_buffer), l.splits, False),
                )
        gathered = scatter(dy, e)
        dp = None
        if ctx.weighted:
            edges, raw, prob = ctx.saved_tensors
            dy, dp = weighted_backward(gathered, raw, prob, edges, e.match_sum)
        else:
            dy = expand(gathered, ctx.saved_tensors[0])
        e.stamp(f'{l.i}.need')
        l.wait(1)
        e.stamp(f'{l.i}.consumed')
        return dy, None, None, None, dp


@triton.jit
def _zero_tail(Y, Ends, N: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    if row >= tl.load(Ends + N):
        tl.store(Y + row * H + tl.arange(0, H), 0.0)


def _quantized(x, splits, rowwise=True):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor import MXFP8Quantizer

    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=True)
    q.optimize_for_gemm = True
    q.internal = True
    return tex.group_quantize(x, q, splits.numel(), splits)


def _project(weights, x, splits, offsets, rows, backward=False, clear_tail=False, buffer=None):
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm_for_grouped_tensor
    from transformer_engine.pytorch.module.base import _2X_ACC_DGRAD, _2X_ACC_FPROP
    from transformer_engine.pytorch.tensor import GroupedTensorStorage

    width = weights[0].shape[int(backward)]
    out = (
        torch.empty((rows, width), dtype=torch.bfloat16, device=splits.device)
        if buffer is None
        else buffer.detach()
    )
    dst = GroupedTensorStorage(
        shape=tuple(out.shape),
        dtype=out.dtype,
        num_tensors=len(weights),
        quantizer=None,
        data=out.flatten(),
        first_dims=splits,
        tensor_offsets=offsets * width,
    )
    general_grouped_gemm_for_grouped_tensor(
        weights,
        x,
        dst,
        layout="NN" if backward else "TN",
        use_split_accumulator=_2X_ACC_DGRAD if backward else _2X_ACC_FPROP,
    )
    if clear_tail:
        _zero_tail[(rows,)](out, offsets, len(weights), width)
    return out


def _projection_vjp(weights, x, dy, splits, offsets, clear_tail):
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm_for_grouped_tensor
    from transformer_engine.pytorch.module.base import _2X_ACC_WGRAD

    gy = _quantized(dy, splits)
    dx = _project(weights, gy, splits, offsets, dy.shape[0], True, clear_tail)
    general_grouped_gemm_for_grouped_tensor(
        x,
        gy,
        [w.main_grad for w in weights],
        layout="NT",
        accumulate=False,
        use_split_accumulator=_2X_ACC_WGRAD,
    )
    return dx


class DirectExperts(torch.autograd.Function):
    """DSv4 replay only. Write replica Wgrads directly into the stage-owned buffers."""

    @staticmethod
    def forward(ctx, x, splits, layer):
        e = layer.engine
        n = splits.numel()
        offsets = torch.nn.functional.pad(splits.cumsum(0), (1, 0))
        ctx.layer = layer
        if e.inline:
            operand = _wrap_rows(*layer.packed_input, splits, offsets)
            layer.packed_input = None
            if not e.late:
                e.columns.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(e.columns):
                    ctx.x = _quantized(x, splits, False)
        else:
            operand = ctx.x = _quantized(x, splits)
        pre = _project(
            layer.fc1,
            operand,
            splits,
            offsets,
            len(x),
            clear_tail=not getattr(e, "trim", False),
            buffer=layer.pre_buffer,
        )
        e.stamp(f"{layer.i}.fc1end")
        if e.fused_mid:
            if e.static:
                data = e.row_data.view(-1, 2048)[: len(x)]
                scales = e.row_scales.view(-1, 64)[: len(x)]
            else:
                data = x.new_empty((len(x), 2048), dtype=torch.uint8)
                scales = x.new_empty((len(x), 64), dtype=torch.uint8)
            _valid_swiglu_mxfp8[(len(x), 2)](
                pre, offsets, data, scales, layer.clamp, 1024, n, num_warps=4
            )
            mid = _wrap_rows(data, scales, splits, offsets)
            if e.inline and not e.late:
                e.columns.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(e.columns):
                    ctx.mid = _quantized(layer.gate._glu_forward(pre), splits, False)
        else:
            mid = ctx.mid = _quantized(layer.gate._glu_forward(pre), splits)
        e.stamp(f"{layer.i}.midend")
        ctx.save_for_backward(pre, splits, offsets)
        result = _project(layer.fc2, mid, splits, offsets, len(x), buffer=layer.out_buffer)
        if e.inline and e.late and not e.reverse:
            # Stage both Wgrad operands during return traffic to avoid competing with FC1/FC2.
            e.columns.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(e.columns):
                ctx.x = _quantized(x, splits, False)
                ctx.mid = _quantized(layer.gate._glu_forward(pre), splits, False)
        return result

    @staticmethod
    def backward(ctx, dy):
        layer = ctx.layer
        pre, splits, offsets = ctx.saved_tensors
        if getattr(layer.engine, "reverse", False):
            torch.cuda.current_stream().wait_stream(layer.engine.columns)
            ctx.x, ctx.mid = layer.wgrad_inputs
            layer.wgrad_inputs = None
        mid = (
            _quantized(layer.gate._glu_forward(pre), splits, False)
            if layer.engine.fused_mid and not layer.engine.inline
            else ctx.mid
        )
        dm = _projection_vjp(layer.fc2, mid, dy, splits, offsets, True)
        layer.start_fc2_grad_reduce()
        dp = layer.gate._glu_backward(dm, pre)
        dx = _projection_vjp(layer.fc1, ctx.x, dp, splits, offsets, False)
        return dx, None, None


@triton.jit
def _sum_shards(src, dst, count, peers: tl.constexpr, block: tl.constexpr):
    # A fixed number of persistent programs bounds concurrency, not SM affinity.
    tile = tl.program_id(0)
    while tile < tl.cdiv(count, block):
        offsets = tile * block + tl.arange(0, block)
        acc = tl.full((block,), 0, tl.float32)
        for peer in tl.static_range(peers):
            acc += tl.load(src + peer * count + offsets, offsets < count, 0).to(tl.float32)
        tl.store(dst + offsets, acc, offsets < count)
        tile += tl.num_programs(0)


def sum_shards(received, out, blocks=0):
    if not received.is_contiguous() or not out.is_contiguous() or out.dtype != torch.float32:
        raise ValueError("Expected contiguous shards and FP32 output")
    peers, tail = divmod(received.numel(), out.numel())
    if tail or peers < 2 or blocks < 0:
        raise ValueError("Invalid gradient shard geometry or program count")
    if blocks:
        _sum_shards[(blocks,)](received, out, out.numel(), peers, 1024, num_warps=4)
    else:
        torch.sum(received.view(peers, *out.shape), dim=0, dtype=torch.float32, out=out)


def make_grad_team(ranks, backend):
    if backend != "nvls":
        return dist.new_group(ranks)
    # Single-threaded benchmark setup. Finish communicator initialization here
    # so the request does not alter the token or weight communicators.
    import os
    from unittest.mock import patch

    with patch.dict(
        os.environ,
        {"NCCL_ALGO": "reducescatter:NVLS", "NCCL_PROTO": "Simple", "NCCL_NVLS_ENABLE": "1"},
    ):
        group = dist.new_group(ranks)
        if dist.get_rank() in ranks:
            dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
    return group


class GradientExchange:
    """One workspace per stage. All operations run on the serialized RS stream."""

    def __init__(self, e, backend, blocks, symm):
        self.backend = backend
        self.team = e.team
        self.blocks = blocks
        self.comm = None
        self.extra_bytes = 0
        if backend not in ("rs", "nvls", "egtp", "ce", "ce-bounded", "ce-bf16") or blocks < 1:
            raise ValueError("Invalid gradient backend or block count")
        ce = backend.startswith("ce")
        low = backend == "ce-bf16"
        shape = (e.groups * 4, 4096, 4096)
        n = shape[0] * shape[1] * shape[2]
        dtype = torch.bfloat16 if low else torch.float32
        if ce:
            self.send = symm.empty(n if low else n + n // 2, dtype=dtype, device=e.device)
        if ce and not low:
            e.scratch = [self.send[:n].view(shape), self.send[n:].view(shape[0], 2048, 4096)]
        else:
            e.scratch = [
                torch.empty((e.groups * 4, width, 4096), dtype=torch.float32, device=e.device)
                for width in (4096, 2048)
            ]
        if backend in ("rs", "nvls"):
            return
        self.recv = (symm.empty if ce else torch.empty)(n, dtype=dtype, device=e.device)
        self.extra_bytes = self.recv.nbytes + (self.send.nbytes if low else 0)
        if ce:
            ids = [None] * e.groups
            dist.all_gather_object(
                ids, e.native.unique_id() if e.rank // e.v == 0 else None, group=e.team
            )
            self.comm = e.native.Communicator(
                ids[0],
                e.groups,
                e.rank // e.v,
                True,
                self.send.data_ptr(),
                self.recv.data_ptr(),
                self.send.nbytes,
                self.recv.nbytes,
            )

    def reduce(self, src, out):
        if self.backend in ("rs", "nvls"):
            dist.reduce_scatter_tensor(out, src, group=self.team)
            return
        recv = self.recv[: src.numel()].view_as(src)
        if self.backend == "egtp":
            from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
                reduce_scatter_with_fp32_accumulation,
            )

            reduce_scatter_with_fp32_accumulation(
                out,
                src,
                op=dist.ReduceOp.SUM,
                group=self.team,
                async_op=False,
                all_to_all_output_tensor=recv,
            )
            return
        if self.backend == "ce-bf16":
            src = self.send[: src.numel()].view_as(src).copy_(src)
        self.comm.exchange_grad(
            src.data_ptr(), recv.data_ptr(), src.nbytes, torch.cuda.current_stream().cuda_stream
        )
        sum_shards(recv, out, self.blocks if self.backend == "ce-bounded" else 0)

    def close(self):
        if self.comm is not None:
            self.comm.close()


class Engine:
    """Single EP stage with two outstanding forwards and reverse-order VJPs."""

    @torch.no_grad()
    def __init__(
        self,
        blocks,
        pg,
        mode,
        graph_events=False,
        forward_path="reference",
        match_sum=True,
        grad_backend="rs",
        grad_blocks=16,
    ):
        self.graph_events = graph_events
        self.match_sum = match_sum
        import torch.distributed._symmetric_memory as symm

        from megatron.core.transformer.moe.ops.vep_nccl_allgather import initialize

        self.rank = dist.get_rank()
        assert dist.get_world_size() == 64 and len(blocks) == 2
        self.fast = mode.startswith("fast")
        mode = mode.removeprefix("fast")
        self.v = 16 if mode.endswith("v16") else 8
        self.mode = mode.removesuffix("v16")
        if self.mode not in ("s0", "s1", "s2", "s3"):
            raise ValueError(mode)
        pooled = ("pool", "trim")
        static = ("static", "reverse", *pooled)
        inline = ("inline", "inline128", "late", *static)
        stable = ("stable", *inline)
        fused = ("fused", "compact", *stable)
        direct = ("direct", *fused)
        overlap = ("overlap", "mxfp8", *direct)
        if forward_path not in ("reference", "weighted", *overlap):
            raise ValueError(forward_path)
        self.weighted = forward_path != "reference"
        self.overlap = forward_path in overlap
        self.direct = forward_path in direct
        self.fused_mid = forward_path in fused
        self.alignment = 128 if forward_path in ("compact", "inline128", "late", *static) else 256
        self.stable = forward_path in stable
        self.inline = forward_path in inline
        self.static = forward_path in static
        self.pooled = forward_path in pooled
        self.trim = forward_path == "trim"
        self.reverse = forward_path == "reverse" or self.pooled
        self.late = forward_path == "late" or self.static
        self.columns = torch.cuda.Stream() if self.inline else None
        self.packed = forward_path == "mxfp8"
        if self.weighted and not self.fast:
            raise ValueError("Optimized forwards require the fast workspace")
        self.world = pg.ep
        self.groups = 64 // self.v
        for i in range(self.groups):
            ranks = list(range(i * self.v, (i + 1) * self.v))
            group = dist.new_group(ranks)
            if self.rank in ranks:
                self.execution = group
        for i in range(self.v):
            ranks = list(range(i, 64, self.v))
            group = make_grad_team(ranks, grad_backend)
            if self.rank in ranks:
                self.team = group
        self.device = torch.device('cuda', torch.cuda.current_device())
        # Live only during Expand or Reduce, never saved by autograd.
        self.exchange = (
            torch.empty((4096 * self.v, 4096), device=self.device, dtype=torch.bfloat16)
            if self.fast
            else None
        )
        self.native = initialize()
        self.tx = torch.cuda.Stream() if self.fast else None
        if self.overlap:
            self.headers = torch.cuda.Stream(priority=-1)
            self.header_world = dist.new_group(list(range(64)))
            for group_id in range(self.groups):
                ranks = list(range(group_id * self.v, (group_id + 1) * self.v))
                group = dist.new_group(ranks)
                if self.rank in ranks:
                    self.header_team = group
            self.header_output = torch.empty(
                (4096 * self.v, 12), device=self.device, dtype=torch.float32
            )
            self.header_seed = torch.empty_like(self.header_output[:4096])
            self.forward_input = (
                torch.empty((4096 * self.v, 4224), device=self.device, dtype=torch.uint8)
                if self.packed
                else self.exchange
            )
            self.send = torch.empty_like(self.forward_input[:4096])
            self.seed = torch.empty_like(self.send)
        self.rs = torch.cuda.Stream()
        self.ce = torch.cuda.Stream()
        self.done = torch.cuda.Event()
        self.events = {}

        self.free = torch.cuda.Event()
        self.bytes = 99 * 1024 * 1024
        dist.barrier(device_ids=[self.device.index])
        if symm.get_backend(self.device) != 'NCCL':
            symm.set_backend('NCCL')
        self.arena = symm.empty(self.bytes * self.groups, dtype=torch.uint8, device=self.device)
        self.grad_exchange = GradientExchange(self, grad_backend, grad_blocks, symm)
        if self.static:
            rows = 43008 if self.v == 8 else 65536
            # Temporary row operands are consumed before the next layer. Saved FC1 and
            # FC2 tensors must remain private until the matching backward invocation.
            self.row_data = torch.empty((rows, 4096), dtype=torch.uint8, device=self.device)
            self.row_scales = torch.empty((rows, 128), dtype=torch.uint8, device=self.device)
        self.slots = [Layer(self, b, pg, i, symm) for i, b in enumerate(blocks)]
        self.busy = False
        self.active = None
        dist.barrier()

    def stamp(self, key):
        if key not in self.events:
            self.events[key] = torch.cuda.Event(enable_timing=True, external=self.graph_events)
        self.events[key].record()

    def trace(self):
        return {k: self.clock.elapsed_time(ev) for k, ev in self.events.items()}

    def begin(self, start):
        if self.busy or self.active is not None:
            raise RuntimeError("unfinished prior VJP")
        self.busy = True
        # The previous step drains all consumers. Re-record inside capture.
        self.free.record()
        self.clock = start
        self.seq = []
        for l in self.slots:
            l.launched = set()

    def before_backward(self):
        """Fetch the final block on demand. Later reverse blocks may be prefetched."""
        assert self.seq == ['f0', 'f1']
        self.stamp('backward')
        self.slots[-1].gather(1)

    def finish(self):
        assert self.seq == ['f0', 'f1', 'b1', 'b0'] and self.active is None
        assert all(l.launched == {0, 1} for l in self.slots)
        self.stamp("flush")
        torch.cuda.current_stream().wait_event(self.done)
        self.stamp("finish")
        self.busy = False

    def close(self):
        assert not self.busy
        torch.cuda.synchronize()
        for l in self.slots:
            l.moe.forward = l.original
            l.moe.router.config = l.router_config
            del l.block.schedule
            for c in l.comms:
                c.close()
        if self.overlap:
            dist.destroy_process_group(self.header_team)
            dist.destroy_process_group(self.header_world)
        self.grad_exchange.close()
        dist.destroy_process_group(self.team)
        dist.destroy_process_group(self.execution)


class Layer:
    """Bind temporary TE operands to one stage slot and publish only owner gradients."""

    @torch.no_grad()
    def __init__(self, e, b, pg, i, symm):
        self.i = i
        self.engine = e
        self.pre_buffer = self.out_buffer = None
        if e.static:
            self.act_buffer = torch.empty_like(e.row_data, dtype=torch.bfloat16)
            self.pre_buffer = torch.empty_like(self.act_buffer)
            self.out_buffer = torch.empty_like(self.act_buffer)
            if e.pooled:
                self.return_buffer = torch.empty_like(e.send)
        self.moe = b.moe
        self.ready = torch.cuda.Event()
        self.queued = False
        self.comms = []
        self.sources = []
        self.router_config = self.moe.router.config
        self.moe.router.config = copy.copy(self.moe.router.config)
        self.moe.router.config.moe_virtual_expert_load_balance = True
        native = self.moe.experts
        cfg = copy.copy(self.moe.config)
        cfg.moe_use_grouped_tensor = True
        specs = GroupedMLPSubmodules(type(native.linear_fc1), type(native.linear_fc2))
        with get_fp8_context(cfg, is_init=True):
            if e.weighted and not (cfg.deterministic_mode and cfg.use_transformer_engine_op_fuser):
                raise ValueError("Deferred probabilities require deterministic TE post-scaling")
            cls = DeferredProbabilityMLP if e.weighted else TEGroupedMLP
            self.experts = cls(4 * e.groups, cfg, specs, pg_collection=pg).cuda().train()
        self.home = [
            [lin.get_parameter(f'weight{j}') for j in range(4)]
            for lin in (native.linear_fc1, native.linear_fc2)
        ]
        for direction in ('rowwise', 'columnwise'):
            src = symm.empty(e.bytes, dtype=torch.uint8, device=e.device)
            self.sources.append(src)
            start = 0
            for proj, linear in enumerate([self.experts.linear_fc1, self.experts.linear_fc2]):
                template = self.home[proj][0]
                data, scale = [
                    getattr(template, '_' + direction + s) for s in ('_data', '_scale_inv')
                ]
                n, sn = data.numel(), scale.numel()
                for j in range(4 * e.groups):
                    a, k = divmod(j, 4)
                    p = linear.get_parameter(f'weight{j}')
                    p.main_grad = e.scratch[proj][j].view(p.shape)
                    p.overwrite_main_grad = True
                    p.requires_grad_(True)
                    for suffix, ref, offset in [
                        ('_data', data, start + n * k),
                        ('_scale_inv', scale, start + 4 * n + sn * k),
                    ]:
                        field = '_' + direction + suffix
                        assert ref.dtype == torch.uint8 and ref.is_contiguous()
                        if a == 0:
                            src.narrow(0, offset, ref.numel()).view_as(ref).copy_(
                                getattr(self.home[proj][k], field)
                            )
                        setattr(
                            p,
                            field,
                            e.arena.narrow(0, e.bytes * a + offset, ref.numel()).view_as(ref),
                        )
                start += 4 * (n + sn)
            assert start == e.bytes
            ids = [None] * e.groups
            dist.all_gather_object(
                ids, e.native.unique_id() if e.rank // e.v == 0 else None, group=e.team
            )
            self.comms.append(
                e.native.Communicator(
                    ids[0],
                    e.groups,
                    e.rank // e.v,
                    True,
                    src.data_ptr(),
                    e.arena.data_ptr(),
                    e.bytes,
                )
            )
        self.experts.linear_fc2.wgrad_store = _VirtualExpertFC2WgradStore(self)
        if e.direct:
            if (
                cfg.add_bias_linear
                or cfg.moe_mlp_glu_interleave_size
                or cfg.activation_func_tanh_clamp_scale is not None
                or not cfg.gated_linear_unit
                or cfg.activation_func != torch.nn.functional.silu
                or cfg.fp8 != "e4m3"
                or cfg.fp8_recipe != "mxfp8"
            ):
                raise ValueError(
                    "Direct experts require bias-free non-interleaved DSv4 MXFP8 SwiGLU"
                )
            self.clamp = float(cfg.activation_func_clamp_value or 0)
            self.gate = self.experts._make_fused_ops()[1]
            self.fc1, self.fc2 = (
                [lin.get_parameter(f"weight{j}") for j in range(4 * e.groups)]
                for lin in (self.experts.linear_fc1, self.experts.linear_fc2)
            )
        self.block = b
        self.original = b.moe.forward
        self.moe.forward = self.forward
        b.schedule = self
        if e.fast:
            # This arm measures one microbatch with zero initial gradients.
            # Preserve a distinct contiguous destination for each block.
            self.home_tmp = [torch.empty_like(t[:4]) for t in e.scratch]
            for projection, buffer in zip(self.home, self.home_tmp):
                for param, dst in zip(projection, buffer):
                    param.main_grad = dst.view_as(param.main_grad)
        else:
            if i == 0:
                e.home_tmp = [torch.empty_like(t[:4]) for t in e.scratch]
            self.home_tmp = e.home_tmp

    def forward_start(self):
        self.gather(0)

    def gather(self, direction, after=None):
        """Queue rowwise (0) or columnwise (1) bytes after all slot dependencies."""
        e = self.engine
        assert e.busy and not self.queued and e.active is None
        e.active = (self.i, direction)
        self.queued = True
        if after is None:
            e.ce.wait_stream(torch.cuda.current_stream())
        else:
            e.ce.wait_event(after)
        e.ce.wait_event(e.free)
        with torch.cuda.stream(e.ce):
            key = f'{self.i}.ag{direction}'
            e.stamp(key)
            self.comms[direction].enqueue(
                self.sources[direction].data_ptr(), e.arena.data_ptr(), e.bytes, e.ce.cuda_stream
            )
            e.stamp(key + 'end')
            self.ready.record()

    def wait(self, direction):
        e = self.engine
        assert self.queued and e.active == (self.i, direction)
        torch.cuda.current_stream().wait_event(self.ready)
        self.queued = False
        e.seq.append(('b' if direction else 'f') + str(self.i))

    def release(self, direction):
        e = self.engine
        assert e.active == (self.i, direction) and not self.queued
        e.free.record()
        e.active = None

    def start_fc2_grad_reduce(self):
        if self.engine.mode != 's0':
            self.reduce_grad(1)

    def reduce_grad(self, proj):
        """Order a team sum after the producing GEMM without blocking compute."""
        e = self.engine
        key = f'{self.i}.rs{proj+1}'
        assert proj not in self.launched
        self.launched.add(proj)
        e.rs.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(e.rs):
            e.stamp(key)
            e.grad_exchange.reduce(e.scratch[proj], self.home_tmp[proj])
            e.stamp(key + 'end')
            if not e.fast:
                torch._foreach_add_(
                    [p.main_grad for p in self.home[proj]],
                    [x.view_as(p.main_grad) for x, p in zip(self.home_tmp[proj], self.home[proj])],
                )
            if proj == 0:
                e.done.record()

    def start_fc1(self):
        """Release old weights, enqueue FC1 summation and arm the next reverse fetch."""
        e = self.engine
        self.release(1)
        if e.mode == 's0':
            self.reduce_grad(1)
        assert self.launched == {1}, 'TE FC2 Wgrad callback missing'
        self.reduce_grad(0)
        if e.mode in ('s0', 's1'):
            torch.cuda.current_stream().wait_event(e.done)
        if self.i and e.mode == 's3':
            e.slots[self.i - 1].gather(1, e.done)

    def forward(
        self,
        hidden_states,
        intermediate_tensors=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
        replay_topk_idx=None,
        **kw,
    ):
        assert intermediate_tensors is None and replay_topk_idx is None and not kw
        if self.engine.fast:
            # Activation placement is independent of the selected experts.
            self.engine.tx.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(self.engine.tx):
                e = self.engine
                x = hidden_states.reshape(4096, 4096)
                if e.overlap:
                    if not x.is_contiguous() or x.dtype != torch.bfloat16:
                        raise ValueError("Expected contiguous BF16 activation")
                    if e.packed:
                        quantize_rows[(1024, 32)](
                            x, e.send, 4096, 4096, 64, e.v, True, 4, 128, num_warps=4
                        )
                    else:
                        pack_seed_bf16[(16384,)](x, e.send, 4096, 4096, 64, e.v, 1024)
                    dist.all_to_all_single(e.seed, e.send, group=e.world)
                    dist.all_gather_into_tensor(e.forward_input, e.seed, group=e.execution)
                else:
                    scatter(x, e)
        p, ids = self.moe.route(
            hidden_states, padding_mask, input_ids, packed_seq_params=packed_seq_params
        )
        if padding_mask is not None:
            torch._assert_async(~padding_mask.bool().any(), 'requires all tokens valid')
        assert p.shape == ids.shape == (4096, 6)
        torch._assert_async(((ids >= 0) & (ids < 256)).all(), "invalid logical expert")
        self.engine.stamp(f'{self.i}.router')
        if self.engine.overlap:
            e = self.engine
            # Producer and previous header consumer both precede the next send.
            e.headers.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(e.headers):
                payload = torch.cat((p.float(), ids.float()), -1)
                wire = (
                    payload.view(64, e.v, e.groups, 12)
                    .permute(2, 1, 0, 3)
                    .contiguous()
                    .view(4096, 12)
                )
                dist.all_to_all_single(e.header_seed, wire, group=e.header_world)
                dist.all_gather_into_tensor(e.header_output, e.header_seed, group=e.header_team)
            shared = self.moe.shared_experts_compute(hidden_states)
        act, prob, splits, edges, inv = Dispatch.apply(
            hidden_states.reshape(4096, 4096), p, ids, self
        )
        self.splits = splits
        self.engine.stamp(f"{self.i}.dispatch")
        if not self.engine.overlap:
            shared = self.moe.shared_experts_compute(hidden_states)
        self.wait(0)
        self.engine.stamp(f"{self.i}.gemm")
        if self.engine.direct:
            out = DirectExperts.apply(act, splits, self)
        else:
            out, bias = self.experts(act, splits, prob)
            assert bias is None
        self.engine.stamp(f"{self.i}.return")
        self.release(0)
        y = Return.apply(out, edges, inv, self, prob if self.engine.weighted else None).view_as(
            hidden_states
        )
        if self.engine.inline and not self.engine.reverse:
            # Join before releasing the packed BF16 input and reading saved columns on backward.
            torch.cuda.current_stream().wait_stream(self.engine.columns)
        return (y + shared if shared is not None else y), None
