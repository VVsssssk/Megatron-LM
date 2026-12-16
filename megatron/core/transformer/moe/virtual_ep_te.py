# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Experimental frozen VEP4 permute and TE grouped expert path."""

import copy

import torch
import triton
import triton.language as tl

from megatron.core.fp8_utils import get_fp8_context
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.moe.ops.virtual_ep_group_kernels import _quantize_block
from megatron.core.transformer.moe.virtual_ep_graph import FrozenGraphSegment


@triton.jit
def _permute_mxfp8(Input, Rows, Output, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * B + tl.arange(0, B)
    source = tl.load(Rows + row)
    base = tl.maximum(source, 0) * (H + H // 32)
    data = tl.load(Input + base + column, source >= 0, other=0)
    scale = tl.load(Input + base + H + column // 32, source >= 0, other=127)
    value = data.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    tl.store(Output + row * H + column, value * tl.exp2(scale.to(tl.float32) - 127.0))


@triton.jit
def _weighted_reduce(
    Experts, Inverse, Prob, Output, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    token = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        row = tl.load(Inverse + token * K + k)
        slot = tl.maximum(row, 0)
        p = tl.load(Prob + slot, row >= 0, other=0.0)
        x = tl.load(Experts + slot * H + col, row >= 0, other=0)
        # Match the original BF16 rounding boundary before the FP32 local sum.
        scaled = (x.to(tl.float32) * p).to(tl.bfloat16)
        acc += scaled.to(tl.float32)
    tl.store(Output + token * H + col, acc.to(tl.bfloat16))


class _DeferredScaleMLP(TEGroupedMLP):
    """Only consumed by the frozen weighted inverse permutation."""

    @staticmethod
    def _apply_post_probs(output, post_probs):
        if (
            torch.is_grad_enabled()
            or output.dtype != torch.bfloat16
            or post_probs.dtype != torch.float32
        ):
            raise RuntimeError("Expected a frozen BF16 output and FP32 routing weights")
        return output


@triton.jit
def _scale_index(row, col, WIDTH: tl.constexpr):
    # SM100 packs each 128 x 4 E8M0 tile as [32, 4, 4].
    tile = row // 128 * (WIDTH // 128) + col // 4
    return tile * 512 + row % 32 * 16 + row // 32 % 4 * 4 + col % 4


@triton.jit
def _direct_permute(Input, Rows, Ends, Data, Scales, VALID: tl.constexpr):
    row = tl.program_id(0)
    if VALID:
        if row >= tl.load(Ends + 64):
            return
    source = tl.load(Rows + row)
    base = tl.maximum(source, 0) * 4224
    col = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    data = tl.load(Input + base + col, source >= 0, other=0)
    tl.store(Data + row * 4096 + col, data)
    sc = tl.program_id(1) * 32 + tl.arange(0, 32)
    scales = tl.load(Input + base + 4096 + sc, source >= 0, other=127)
    tl.store(Scales + _scale_index(row, sc, 4096), scales)


@triton.jit
def _valid_swiglu_mxfp8(FC1, Ends, Data, Scales, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
    # No reads or writes beyond the sum of device-side aligned expert splits.
    row = tl.program_id(0)
    if row >= tl.load(Ends + 64):
        return
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(FC1 + row * 4096 + col).to(tl.float32)
    up = tl.load(FC1 + row * 4096 + col + 2048).to(tl.float32)
    if CLAMP > 0:
        gate = tl.minimum(gate, CLAMP)
        up = tl.minimum(CLAMP, tl.maximum(-CLAMP, up))
    intermediate = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    data, scales = _quantize_block(intermediate.reshape(1, BLOCK), 1, BLOCK)
    tl.store(Data + row * 2048 + col, data.reshape(BLOCK))
    sc = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(Scales + _scale_index(row, sc, 2048), scales.reshape(BLOCK // 32))


class _DirectInputs:
    """Static storage with device-resident row counts for the frozen TE forward."""

    def __init__(self, workspace, valid_rows):
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor import MXFP8Quantizer

        self.valid_rows = valid_rows
        self.capacity = workspace.capacity
        self.w = workspace.index
        device = self.w.input.device
        self.quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
        self.quantizer.optimize_for_gemm = True
        self.quantizer.internal = True
        self.data = torch.empty((self.capacity, 4096), dtype=torch.uint8, device=device)
        self.scales = torch.empty((self.capacity, 128), dtype=torch.uint8, device=device)
        self.fc1_out = torch.zeros((self.capacity, 4096), dtype=torch.bfloat16, device=device)
        self.fc1 = [workspace.experts.linear_fc1.get_parameter(f"weight{i}") for i in range(64)]
        if valid_rows:
            if (
                self.w.weights.glu_interleave
                or workspace.experts.config.activation_func_tanh_clamp_scale is not None
            ):
                raise ValueError("Valid-row FC2 requires non-interleaved SwiGLU without tanh clamp")
            self.fc2 = [workspace.experts.linear_fc2.get_parameter(f"weight{i}") for i in range(64)]
            self.mid = self.w.mid[: self.capacity]
            self.mid_scales = self.w.mid_scales[: self.capacity]
            self.fc2_out = self.w.expert_output[: self.capacity]
        else:
            self.units = torch.ones(self.capacity, device=device, dtype=torch.float32)
        self.tail = None

    def permute(self):
        w = self.w
        _direct_permute[(self.capacity, 4)](
            w.input, w.rows, w.offsets, self.data, self.scales, self.valid_rows, num_warps=4
        )

    def gemm(self, weights, data, scales, out, splits, offsets):
        from transformer_engine.pytorch.cpp_extensions import (
            general_grouped_gemm_for_grouped_tensor,
        )
        from transformer_engine.pytorch.module.base import _2X_ACC_FPROP
        from transformer_engine.pytorch.tensor import GroupedTensorStorage

        x = GroupedTensorStorage(
            shape=tuple(data.shape),
            dtype=torch.bfloat16,
            num_tensors=64,
            quantizer=self.quantizer,
            data=data.flatten(),
            scale_inv=scales.flatten(),
            first_dims=splits,
            tensor_offsets=offsets * data.shape[1],
            with_gemm_swizzled_scales=True,
        )
        y = GroupedTensorStorage(
            shape=tuple(out.shape),
            dtype=out.dtype,
            num_tensors=64,
            quantizer=None,
            data=out.flatten(),
            first_dims=splits,
            tensor_offsets=offsets * out.shape[1],
        )
        general_grouped_gemm_for_grouped_tensor(
            weights, x, y, layout="TN", use_split_accumulator=_2X_ACC_FPROP
        )

    def compute(self, workspace):
        if not self.valid_rows and self.tail is None:
            self.tail = workspace.experts._make_fused_ops()[1:].eval()
        offsets = self.w.offsets.long()
        self.gemm(self.fc1, self.data, self.scales, self.fc1_out, workspace.splits, offsets)
        if not self.valid_rows:
            return self.tail(self.fc1_out, self.units, workspace.splits)
        _valid_swiglu_mxfp8[(self.capacity, 2)](
            self.fc1_out,
            self.w.offsets,
            self.mid,
            self.mid_scales,
            self.w.weights.clamp,
            1024,
            num_warps=4,
        )
        self.gemm(self.fc2, self.mid, self.mid_scales, self.fc2_out, workspace.splits, offsets)
        return self.fc2_out


class PermutedTEWorkspace:
    """Reuse the compact header, source MXFP8 exchange and inverse map."""

    def __init__(self, owner, pg, capacity, fuse_scale, direct_mxfp8, valid_rows):
        self.index = w = owner.workspace
        if owner.size != 4 or w.weights.local_experts != 64 or w.carry_pipeline:
            raise ValueError("Expected the one-chunk VEP4 layout")
        if not 0 < capacity <= w.capacity or capacity % 256:
            raise ValueError("TE row budget must be 256-aligned and fit the index buffer")
        self.capacity = capacity
        w.block_m = 256
        w.capacity = capacity
        self.packed = (
            None
            if direct_mxfp8
            else torch.empty((capacity, 4096), device=w.input.device, dtype=torch.bfloat16)
        )
        native = owner.moe.experts
        config = copy.copy(owner.moe.config)
        config.moe_use_grouped_tensor = True
        self.fuse_scale = fuse_scale
        if fuse_scale and not config.deterministic_mode:
            raise ValueError("Fused reduction requires post-FC2 probability scaling")
        cls = _DeferredScaleMLP if fuse_scale else TEGroupedMLP
        specs = GroupedMLPSubmodules(type(native.linear_fc1), type(native.linear_fc2))
        with get_fp8_context(config, is_init=True):
            self.experts = cls(64, config, specs, pg_collection=pg).cuda().eval()
        for projection, weights in [
            (self.experts.linear_fc1, w.weights.fc1),
            (self.experts.linear_fc2, w.weights.fc2),
        ]:
            for i, src in enumerate(weights):
                dst = projection.get_parameter(f"weight{i}")
                dst.requires_grad_(False)
                for name in ("_rowwise_data", "_rowwise_scale_inv"):
                    data = getattr(src, name)
                    if (
                        data.shape != getattr(dst, name).shape
                        or data.dtype != getattr(dst, name).dtype
                    ):
                        raise ValueError("Incompatible MXFP8 rowwise layout")
                    setattr(dst, name, data)
                dst._columnwise_data = None
                dst._columnwise_scale_inv = None
                dst.main_grad = torch.zeros(dst.shape, device=dst.device, dtype=torch.float32)
                dst.grad_added_to_main_grad = False
                dst.overwrite_main_grad = False

        if (direct_mxfp8 and not fuse_scale) or (valid_rows and not direct_mxfp8):
            raise ValueError(
                "Direct MXFP8 requires fused scaling and valid rows require direct MXFP8"
            )
        self.direct = _DirectInputs(self, valid_rows) if direct_mxfp8 else None

    def prepare_indices(self):
        w = self.index
        w.rows[: self.capacity].fill_(-1)
        w.probs[: self.capacity].zero_()
        w.prepare_indices()
        self.splits = (w.offsets[1:] - w.offsets[:-1]).long()

    def permute(self):
        if self.direct is not None:
            return self.direct.permute()
        _permute_mxfp8[(self.capacity, 4)](
            self.index.input, self.index.rows, self.packed, 4096, 1024, num_warps=4
        )

    def compute_phase(self):
        w = self.index
        if self.direct is not None:
            w.expert_output = self.direct.compute(self)
            if (
                w.expert_output.shape != (self.capacity, 4096)
                or w.expert_output.dtype != torch.bfloat16
            ):
                raise RuntimeError("Unexpected direct TE output")
            return
        w.expert_output, bias = self.experts(self.packed, self.splits, w.probs[: self.capacity])
        if bias is not None or w.expert_output.shape != self.packed.shape:
            raise RuntimeError("Unexpected grouped output")

    def execute(self):
        self.prepare_indices()
        self.permute()
        self.compute_phase()
        if self.fuse_scale:
            w = self.index
            if not w.expert_output.is_contiguous():
                raise RuntimeError("Expected packed TE output")
            _weighted_reduce[(w.geometry.group_tokens, 4)](
                w.expert_output, w.inverse, w.probs, w.partial, 4096, 6, 1024, num_warps=4
            )
            return w.partial
        return self.index.reduce()

    def validate_compiled(self):
        if not self.experts._use_grouped_tensor or not self.experts._with_fused_impl:
            raise RuntimeError("Expected native TE grouped-tensor op fuser")
        if self.splits.sum().item() > self.capacity or self.index.error.item():
            raise RuntimeError("TE row budget exceeded")
        for linear, weights in [
            (self.experts.linear_fc1, self.index.weights.fc1),
            (self.experts.linear_fc2, self.index.weights.fc2),
        ]:
            for slot, weight in enumerate(weights):
                param = linear.get_parameter(f"weight{slot}")
                for name in ("_rowwise_data", "_rowwise_scale_inv"):
                    if getattr(param, name).data_ptr() != getattr(weight, name).data_ptr():
                        raise RuntimeError("TE lost the live CE weight binding")

    def diagnostics(self):
        self.validate_compiled()
        counts = self.index.counts.cpu().tolist()
        splits = self.splits.cpu().tolist()
        if splits != [((n + 255) // 256) * 256 for n in counts]:
            raise RuntimeError("TE splits differ from the dispatched counts")
        return dict(
            te_grouped=True,
            direct_mxfp8=self.direct is not None,
            valid_rows=self.direct is not None and self.direct.valid_rows,
            fused_scale=self.fuse_scale,
            aligned_weights=True,
            real_rows=sum(counts),
            aligned_rows=sum(splits),
            row_capacity=self.capacity,
            real_counts=counts,
        )


def install_te(
    owner, pg, capacity=40960, *, fuse_scale=False, direct_mxfp8=False, valid_rows=False
):
    """Replace the expert graph before warmup. Caller must update its graph registry."""
    if owner.compute.graph is not None or owner.state != 'idle' or torch.is_grad_enabled():
        raise RuntimeError("Install only once before frozen graph capture")
    owner.workspace = PermutedTEWorkspace(owner, pg, capacity, fuse_scale, direct_mxfp8, valid_rows)
    owner.compute = FrozenGraphSegment(owner.workspace.execute)
