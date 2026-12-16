# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed-group packing, compact expert indices and native SM100 MXFP8 GEMMs.

The GEMMs consume raw E4M3 values and E8M0 scales with tl.dot_scaled; they do
not dequantize the weights into BF16 GEMM operands. All row counts stay on GPU.
"""

import triton
import triton.language as tl


@triton.jit
def _quantize_block(value, ROWS: tl.constexpr, COLS: tl.constexpr):
    blocks = value.reshape(ROWS, COLS // 32, 32)
    amax = tl.max(tl.abs(blocks), 2)
    exponent = tl.ceil(tl.log2(tl.maximum(amax, 1.0e-30) / 448.0))
    exponent = tl.where(amax == 0, 0, tl.minimum(127.0, tl.maximum(-127.0, exponent)))
    scale = tl.exp2(exponent)
    normalized = blocks / scale[:, :, None]
    normalized = tl.minimum(448.0, tl.maximum(-448.0, normalized))
    data = normalized.reshape(ROWS, COLS).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    scales = (exponent + 127.0).to(tl.uint8)
    return data, scales


@triton.jit
def pack_seed_bf16(
    Source,
    Destination,
    T: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    row, col = index // H, index % H
    split: tl.constexpr = T // R
    seed, repeat = row // split, row % split
    original = repeat * R + (seed % V) * (R // V) + seed // V
    value = tl.load(Source + original * H + col, row < T, other=0)
    tl.store(Destination + index, value, row < T)


@triton.jit
def unpack_seed_bf16(
    Source,
    Destination,
    T: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    row, col = index // H, index % H
    seed = (row % (R // V)) * V + (row // (R // V)) % V
    incoming = seed * (T // R) + row // R
    value = tl.load(Source + incoming * H + col, row < T, other=0)
    tl.store(Destination + index, value, row < T)


@triton.jit
def quantize_rows(
    Source,
    Destination,
    T: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    PACK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    if PACK:
        seed, repeat = row // (T // R), row % (T // R)
        source_row = repeat * R + (seed % V) * (R // V) + seed // V
    else:
        source_row = row
    value = tl.load(
        Source + source_row[:, None] * H + col[None, :],
        (row[:, None] < T) & (col[None, :] < H),
        other=0,
    ).to(tl.float32)
    data, scales = _quantize_block(value, BM, BN)
    stride: tl.constexpr = H + H // 32
    tl.store(
        Destination + row[:, None] * stride + col[None, :],
        data,
        (row[:, None] < T) & (col[None, :] < H),
    )
    sc = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        Destination + row[:, None] * stride + H + sc[None, :],
        scales,
        (row[:, None] < T) & (sc[None, :] < H // 32),
    )


@triton.jit
def pack_route_headers(
    Probs,
    Routes,
    Headers,
    Error,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    BM: tl.constexpr,
    BE: tl.constexpr,
):
    token = tl.program_id(0) * BM + tl.arange(0, BM)
    expert = tl.arange(0, BE)
    mask = (token[:, None] < T) & (expert[None, :] < E)
    chosen = tl.load(Routes + token[:, None] * RS0 + expert[None, :] * RS1, mask, other=False)
    prob = tl.load(Probs + token[:, None] * PS0 + expert[None, :] * PS1, mask, other=0).to(
        tl.float32
    )
    count = tl.sum(chosen.to(tl.int32), 1)
    invalid = (token < T) & (count != 0) & (count != K)
    if tl.sum(invalid.to(tl.int32), 0):
        tl.atomic_or(Error, 1)
    seed = (token % (R // V)) * V + (token // (R // V)) % V
    out_row = seed * (T // R) + token // R
    for column in tl.static_range(K):
        selected = tl.min(tl.where(chosen, expert[None, :], E), 1)
        selected_prob = tl.sum(tl.where(expert[None, :] == selected[:, None], prob, 0), 1)
        selected_prob = tl.where(selected < E, selected_prob, 0.0)
        expert_id = tl.where(selected < E, selected, -1).to(tl.uint32).to(tl.uint64)
        bits = selected_prob.to(tl.uint32, bitcast=True).to(tl.uint64)
        header = (bits << 32) | expert_id
        tl.store(Headers + out_row * K + column, header.to(tl.int64), token < T)
        chosen = chosen & (expert[None, :] != selected[:, None])


@triton.jit
def pack_sparse_route_headers(
    Probs,
    Routes,
    Headers,
    Error,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    token = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.arange(0, BK)
    mask = (token[:, None] < T) & (column[None, :] < K)
    expert = tl.load(Routes + token[:, None] * RS0 + column[None, :] * RS1, mask, other=-1).to(
        tl.int32
    )
    prob = tl.load(Probs + token[:, None] * PS0 + column[None, :] * PS1, mask, other=0).to(
        tl.float32
    )
    valid = (expert >= 0) & (expert < E) & mask
    count = tl.sum(valid.to(tl.int32), 1)
    duplicate = tl.full((BM,), False, tl.int1)
    for k in tl.static_range(K):
        selected = tl.sum(tl.where(column[None, :] == k, expert, 0), 1)
        duplicates = tl.sum(((expert == selected[:, None]) & valid).to(tl.int32), 1) > 1
        duplicate = duplicate | duplicates
    bad = (token < T) & (
        ((count != 0) & (count != K))
        | duplicate
        | tl.sum(((expert >= E) & mask).to(tl.int32), 1).to(tl.int1)
    )
    if tl.sum(bad.to(tl.int32), 0):
        tl.atomic_or(Error, 1)
    seed = (token % (R // V)) * V + (token // (R // V)) % V
    out_row = seed * (T // R) + token // R
    bits = tl.where(valid, prob, 0.0).to(tl.uint32, bitcast=True).to(tl.uint64)
    expert_id = tl.where(valid, expert, -1).to(tl.uint32).to(tl.uint64)
    header = (bits << 32) | expert_id
    tl.store(Headers + out_row[:, None] * K + column[None, :], header.to(tl.int64), mask)


@triton.jit
def select_group_headers(
    Global,
    Local,
    C: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    row, column = index // K, index % K
    local_seed, remainder = row // C, row % C
    source, repeat = remainder // (C // R), remainder % (C // R)
    packed_row = (GROUP * V + local_seed) * (C // R) + repeat
    original = (source * C + packed_row) * K + column
    value = tl.load(Global + original, index < V * C * K, other=0)
    tl.store(Local + index, value, index < V * C * K)


@triton.jit
def count_local_routes(Headers, Lookup, Counts, N: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    header = tl.load(Headers + index, index < N, other=4294967295)
    expert = (header & 4294967295).to(tl.int32)
    slot = tl.load(
        Lookup + tl.maximum(expert, 0), (index < N) & (expert >= 0) & (expert < E), other=-1
    )
    tl.atomic_add(Counts + tl.maximum(slot, 0), 1, (index < N) & (slot >= 0), sem="relaxed")


@triton.jit
def prefix_local_routes(
    Counts,
    Offsets,
    Cursors,
    Error,
    L: tl.constexpr,
    ALIGN: tl.constexpr,
    CAPACITY: tl.constexpr,
    BL: tl.constexpr,
):
    slot = tl.arange(0, BL)
    count = tl.load(Counts + slot, slot < L, other=0)
    padded = tl.cdiv(count, ALIGN) * ALIGN
    inclusive = tl.cumsum(padded, 0)
    total = tl.sum(padded, 0)
    tl.store(Offsets + slot, inclusive - padded, slot < L)
    tl.store(Offsets + L, total)
    tl.store(Cursors + slot, 0, slot < L)
    tl.store(Error, (total > CAPACITY).to(tl.int32))


@triton.jit
def prefix_split_routes(
    Counts0,
    Counts1,
    Counts,
    Offsets,
    Work0,
    Work1,
    Starts0,
    Starts1,
    Cursor0,
    Cursor1,
    Error,
    L: tl.constexpr,
    ALIGN: tl.constexpr,
    CAPACITY: tl.constexpr,
    BL: tl.constexpr,
):
    slot = tl.arange(0, BL)
    c0 = tl.load(Counts0 + slot, slot < L, other=0)
    c1 = tl.load(Counts1 + slot, slot < L, other=0)
    total = c0 + c1
    padded = tl.cdiv(total, ALIGN) * ALIGN
    full0 = (c0 // ALIGN) * ALIGN
    tail1 = tl.cdiv(total - full0, ALIGN) * ALIGN
    prefix = tl.cumsum(padded, 0)
    tl.store(Offsets + slot, prefix - padded, slot < L)
    tl.store(Offsets + L, tl.sum(padded, 0))
    prefix0 = tl.cumsum(full0, 0)
    tl.store(Work0 + slot, prefix0 - full0, slot < L)
    tl.store(Work0 + L, tl.sum(full0, 0))
    prefix1 = tl.cumsum(tail1, 0)
    tl.store(Work1 + slot, prefix1 - tail1, slot < L)
    tl.store(Work1 + L, tl.sum(tail1, 0))
    tl.store(Counts + slot, total, slot < L)
    tl.store(Starts0 + slot, 0, slot < L)
    tl.store(Starts1 + slot, full0, slot < L)
    tl.store(Cursor0 + slot, 0, slot < L)
    tl.store(Cursor1 + slot, 0, slot < L)
    error = (tl.sum(padded, 0) > CAPACITY) | (tl.sum(full0 + tail1, 0) != tl.sum(padded, 0))
    tl.store(Error, error.to(tl.int32))


@triton.jit
def scatter_local_routes(
    Headers,
    Lookup,
    Counts,
    Offsets,
    Cursors,
    RowIndices,
    RowProbs,
    Inverse,
    Error,
    N: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
    B: tl.constexpr,
    BeforeCounts=None,
    ROW_BASE: tl.constexpr = 0,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    header = tl.load(Headers + index, index < N, other=4294967295)
    expert = (header & 4294967295).to(tl.int32)
    prob = (header.to(tl.uint64) >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    slot = tl.load(
        Lookup + tl.maximum(expert, 0), (index < N) & (expert >= 0) & (expert < E), other=-1
    )
    local = (index < N) & (slot >= 0)
    position = tl.atomic_add(Cursors + tl.maximum(slot, 0), 1, local, sem="relaxed")
    base = tl.load(Offsets + tl.maximum(slot, 0), local, other=0)
    if BeforeCounts is not None:
        base += tl.load(BeforeCounts + tl.maximum(slot, 0), local, other=0)
    count = tl.load(Counts + tl.maximum(slot, 0), local, other=0)
    packed = base + position
    valid = local & (position < count) & (packed < CAPACITY)
    if tl.sum((local & ~valid).to(tl.int32), 0):
        tl.atomic_or(Error, 1)
    tl.store(RowIndices + packed, index // K + ROW_BASE, valid)
    tl.store(RowProbs + packed, prob, valid)
    tl.store(Inverse + index, tl.where(valid, packed, -1), index < N)


@triton.jit
def indexed_fc1(
    X,
    Rows,
    RowProbs,
    Counts,
    Offsets,
    WPtr,
    SPtr,
    Mid,
    MidScales,
    H: tl.constexpr,
    I: tl.constexpr,
    L: tl.constexpr,
    SW: tl.constexpr,
    GLU: tl.constexpr,
    CLAMP: tl.constexpr,
    LINEAR_OFFSET: tl.constexpr,
    POST_PROBS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BL: tl.constexpr,
    SMS: tl.constexpr,
    XDescriptor=None,
    USE_TMA: tl.constexpr = False,
    WorkOffsets=None,
    RowStarts=None,
    PHASE: tl.constexpr = False,
    ALIGNED_WEIGHTS: tl.constexpr = False,
    WeightDescriptor=None,
    WeightRows=None,
    USE_WEIGHT_TMA: tl.constexpr = False,
):
    slot_ids = tl.arange(0, BL)
    work_offsets = WorkOffsets if PHASE else Offsets
    boundaries = tl.load(work_offsets + slot_ids + 1, slot_ids < L, other=2147483647) // BM
    total_rows = tl.load(work_offsets + L)
    ntiles: tl.constexpr = I // BN
    total_work = (total_rows // BM) * ntiles
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rs = tl.arange(0, BK // 32)
    for work in tl.range(tl.program_id(0), total_work, SMS):
        tile_m, tile_n = work // ntiles, work % ntiles
        slot = tl.sum((tile_m >= boundaries).to(tl.int32), 0)
        base = tl.load(Offsets + slot)
        count = tl.load(Counts + slot)
        if PHASE:
            work_base = tl.load(work_offsets + slot)
            start_row = tl.load(RowStarts + slot)
            within = tile_m * BM - work_base + start_row + rm
        else:
            within = tile_m * BM - base + rm
        packed = base + within
        row = tl.load(Rows + packed, within < count, other=0)
        prob = tl.load(RowProbs + packed, within < count, other=0)
        col = tile_n * BN + rn
        if GLU > 0:
            gate_col = (col // GLU) * (2 * GLU) + col % GLU
            up_col = gate_col + GLU
        else:
            gate_col = col
            up_col = col + I
        if USE_WEIGHT_TMA:
            tl.static_assert(not PHASE and BN == 128 and BK == 128)
            wbase = tl.load(WeightRows + slot)
        weight = tl.load(WPtr + slot).to(tl.pointer_type(tl.uint8))
        scale = tl.load(SPtr + slot).to(tl.pointer_type(tl.uint8))
        if ALIGNED_WEIGHTS:
            # The runtime validates every entry before building the pointer tables.
            weight = tl.multiple_of(weight, 16)
            scale = tl.multiple_of(scale, 4)
        gate = tl.zeros((BM, BN), tl.float32)
        up = tl.zeros((BM, BN), tl.float32)
        for start in tl.range(0, H, BK, num_stages=3, disallow_acc_multi_buffer=True):
            k = start + rk
            sk = start // 32 + rs
            if USE_TMA:
                a = XDescriptor.gather(tl.where(within < count, row, -1), start)
            else:
                a = tl.load(
                    X + row[:, None] * (H + H // 32) + k[None, :], within[:, None] < count, other=0
                )
            sa = tl.load(
                X + row[:, None] * (H + H // 32) + H + sk[None, :],
                within[:, None] < count,
                other=127,
            )
            if USE_WEIGHT_TMA:
                tl.static_assert(GLU == 0)
                bg = WeightDescriptor.load([wbase + tile_n * BN, start])
                bu = WeightDescriptor.load([wbase + tile_n * BN + I, start])
            else:
                bg = tl.load(weight + gate_col[:, None] * H + k[None, :])
                bu = tl.load(weight + up_col[:, None] * H + k[None, :])
            sg = tl.load(scale + gate_col[:, None] * SW + sk[None, :])
            su = tl.load(scale + up_col[:, None] * SW + sk[None, :])
            gate = tl.dot_scaled(a, sa, "e4m3", bg.T, sg, "e4m3", gate)
            up = tl.dot_scaled(a, sa, "e4m3", bu.T, su, "e4m3", up)
        # Preserve native TE's BF16 fc1 output rounding without writing that
        # intermediate matrix to HBM before gated activation/quantization.
        gate = gate.to(tl.bfloat16).to(tl.float32)
        up = up.to(tl.bfloat16).to(tl.float32)
        if CLAMP > 0:
            gate = tl.minimum(gate, CLAMP)
            up = tl.minimum(CLAMP, tl.maximum(-CLAMP, up))
        activation = (gate * tl.sigmoid(gate)) * (up + LINEAR_OFFSET)
        if not POST_PROBS:
            activation = activation * prob[:, None]
        data, scales = _quantize_block(activation, BM, BN)
        tl.store(Mid + packed[:, None] * I + col[None, :], data, within[:, None] < count)
        sc = tile_n * (BN // 32) + tl.arange(0, BN // 32)
        tl.store(
            MidScales + packed[:, None] * (I // 32) + sc[None, :], scales, within[:, None] < count
        )


@triton.jit
def indexed_fc2(
    Mid,
    MidScales,
    RowProbs,
    Counts,
    Offsets,
    WPtr,
    SPtr,
    Output,
    H: tl.constexpr,
    I: tl.constexpr,
    L: tl.constexpr,
    SW: tl.constexpr,
    POST_PROBS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BL: tl.constexpr,
    SMS: tl.constexpr,
    WorkOffsets=None,
    RowStarts=None,
    PHASE: tl.constexpr = False,
    ALIGNED_WEIGHTS: tl.constexpr = False,
    WeightDescriptor=None,
    WeightRows=None,
    MidDescriptor=None,
    USE_WEIGHT_TMA: tl.constexpr = False,
):
    slot_ids = tl.arange(0, BL)
    work_offsets = WorkOffsets if PHASE else Offsets
    boundaries = tl.load(work_offsets + slot_ids + 1, slot_ids < L, other=2147483647) // BM
    total_rows = tl.load(work_offsets + L)
    ntiles: tl.constexpr = H // BN
    total_work = (total_rows // BM) * ntiles
    rm, rn, rk = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    rs = tl.arange(0, BK // 32)
    for work in tl.range(tl.program_id(0), total_work, SMS):
        tile_m, tile_n = work // ntiles, work % ntiles
        slot = tl.sum((tile_m >= boundaries).to(tl.int32), 0)
        base = tl.load(Offsets + slot)
        count = tl.load(Counts + slot)
        if PHASE:
            work_base = tl.load(work_offsets + slot)
            start_row = tl.load(RowStarts + slot)
            within = tile_m * BM - work_base + start_row + rm
        else:
            within = tile_m * BM - base + rm
        row = base + within
        col = tile_n * BN + rn
        if USE_WEIGHT_TMA:
            tl.static_assert(not PHASE and BN == 128 and BK == 128)
            wbase = tl.load(WeightRows + slot)
        weight = tl.load(WPtr + slot).to(tl.pointer_type(tl.uint8))
        scale = tl.load(SPtr + slot).to(tl.pointer_type(tl.uint8))
        if ALIGNED_WEIGHTS:
            # The runtime validates every entry before building the pointer tables.
            weight = tl.multiple_of(weight, 16)
            scale = tl.multiple_of(scale, 4)
        accumulator = tl.zeros((BM, BN), tl.float32)
        for start in tl.range(0, I, BK, num_stages=3, disallow_acc_multi_buffer=True):
            k = start + rk
            sk = start // 32 + rs
            if USE_WEIGHT_TMA:
                a = MidDescriptor.load([tile_m * BM, start])
            else:
                a = tl.load(Mid + row[:, None] * I + k[None, :], within[:, None] < count, other=0)
            sa = tl.load(
                MidScales + row[:, None] * (I // 32) + sk[None, :],
                within[:, None] < count,
                other=127,
            )
            if USE_WEIGHT_TMA:
                b = WeightDescriptor.load([wbase + tile_n * BN, start])
            else:
                b = tl.load(weight + col[:, None] * I + k[None, :])
            sb = tl.load(scale + col[:, None] * SW + sk[None, :])
            accumulator = tl.dot_scaled(a, sa, "e4m3", b.T, sb, "e4m3", accumulator)
        result = accumulator.to(tl.bfloat16)
        if POST_PROBS:
            prob = tl.load(RowProbs + row, within < count, other=0)
            result = (result.to(tl.float32) * prob[:, None]).to(tl.bfloat16)
        tl.store(Output + row[:, None] * H + col[None, :], result, within[:, None] < count)


@triton.jit
def reduce_local_outputs(
    Experts, Inverse, Output, T: tl.constexpr, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    row, col = index // H, index % H
    accumulator = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        packed = tl.load(Inverse + row * K + k, row < T, other=-1)
        value = tl.load(
            Experts + tl.maximum(packed, 0) * H + col, (row < T) & (packed >= 0), other=0
        ).to(tl.float32)
        accumulator += value
    tl.store(Output + index, accumulator.to(tl.bfloat16), row < T)


@triton.jit
def _header_timeout(start, polls):
    # Bounded failure even when device assertions are disabled.
    if (polls & 4095) == 0:
        tl.inline_asm_elementwise(
            "{ .reg .pred expired; setp.ge.u64 expired, $1, 30000000000; "
            "@expired trap; mov.u32 $0, 0; }",
            constraints="=r,l",
            args=[tl.extra.cuda.globaltimer() - start],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def push_group_headers(
    Send,
    Peers,
    source,
    C: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    FLAG_OFFSET: tl.constexpr,
    B: tl.constexpr,
):
    """One CTA per destination. Only a single writer owns each source stripe."""
    dest = tl.program_id(0)
    width: tl.constexpr = (C // R) * K
    target = tl.load(Peers + dest).to(tl.pointer_type(tl.int64))
    # Each ready flag gets its own 128-byte line after the final headers.
    ready = target + FLAG_OFFSET + source * 16
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while tl.atomic_add(ready, 0, sem="acquire", scope="sys") != 0:
        polls += 1
        _header_timeout(start, polls)
    tl.debug_barrier()
    for tile in tl.range(0, V * width, B):
        i = tile + tl.arange(0, B)
        offset = ((i // width) * R + source) * width + i % width
        value = tl.load(Send + (dest // V) * V * width + i, i < V * width, other=0)
        tl.store(target + offset, value, i < V * width)
    # Publish all warps' peer writes before the receiving rank can read them.
    tl.debug_barrier()
    tl.atomic_xchg(ready, 1, sem="release", scope="sys")


@triton.jit
def wait_group_headers(Flags, R: tl.constexpr):
    """One small CTA, launched after all sends; no resident cross-CTA barrier."""
    ptr = Flags + tl.arange(0, R) * 16
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while tl.min(tl.atomic_add(ptr, 0, sem="acquire", scope="sys"), 0) != 1:
        polls += 1
        _header_timeout(start, polls)


@triton.jit
def release_group_headers(Flags, R: tl.constexpr):
    # Called by the consumer stream only after the header readers finish.
    tl.atomic_xchg(Flags + tl.arange(0, R) * 16, 0, sem="release", scope="sys")


@triton.jit
def delay_header_sender(Delay: tl.constexpr):
    """Diagnostic only: delay a single producer by a known number of ns."""
    start = tl.extra.cuda.globaltimer()
    while tl.extra.cuda.globaltimer() - start < Delay:
        tl.inline_asm_elementwise(
            "mov.u32 $0, 0;", constraints="=r", args=[], dtype=tl.int32, is_pure=False, pack=1
        )
