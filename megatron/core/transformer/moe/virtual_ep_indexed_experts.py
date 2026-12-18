# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Frozen indexed MXFP8 expert execution over current replica weight views."""

import torch
import triton

from megatron.core.transformer.moe.ops import virtual_ep_group_kernels as kernels


class IndexedMxfp8Weights:
    """Borrow raw current weight views without stacking/materializing payloads."""

    def __init__(self, fc1, fc2, *, glu_interleave=0, clamp=0.0, post_probs=False):
        self.fc1, self.fc2 = tuple(fc1), tuple(fc2)
        if not self.fc1 or len(self.fc1) != len(self.fc2):
            raise ValueError("Indexed experts require matching nonempty projection lists.")
        self.local_experts = len(self.fc1)
        self.hidden, self.intermediate = map(int, self.fc2[0].shape)
        if self.hidden % 128 or self.intermediate % 128:
            raise ValueError("Indexed MXFP8 feature dimensions must be multiples of128.")
        self.glu_interleave = glu_interleave or 0
        if self.glu_interleave and self.intermediate % self.glu_interleave:
            raise ValueError("GLU interleaving does not divide the expert width.")
        self.clamp = float(clamp or 0)
        self.post_probs = bool(post_probs)
        self.device = self.fc1[0].device
        if torch.cuda.get_device_capability(self.device)[0] != 10:
            raise ValueError("Native block-scaled indexed experts currently require SM100.")
        first = [self._view(p, (2 * self.intermediate, self.hidden)) for p in self.fc1]
        second = [self._view(p, (self.hidden, self.intermediate)) for p in self.fc2]
        self.fc1_scale_stride = first[0][1].stride(0)
        self.fc2_scale_stride = second[0][1].stride(0)
        if any(s.stride(0) != self.fc1_scale_stride for _, s in first) or any(
            s.stride(0) != self.fc2_scale_stride for _, s in second
        ):
            raise ValueError("Expert scale strides must match within a projection.")
        self.views = first + second
        self.signature = self._signature()
        self.fc1_data_ptrs = self._pointers([d for d, _ in first])
        self.fc1_scale_ptrs = self._pointers([s for _, s in first])
        self.fc2_data_ptrs = self._pointers([d for d, _ in second])
        self.fc2_scale_ptrs = self._pointers([s for _, s in second])

    def _pointers(self, tensors):
        return torch.tensor([t.data_ptr() for t in tensors], device=self.device, dtype=torch.int64)

    def _view(self, parameter, shape):
        data = getattr(parameter, "_rowwise_data", None)
        scale = getattr(parameter, "_rowwise_scale_inv", None)
        if (
            parameter.device != self.device
            or tuple(parameter.shape) != shape
            or data is None
            or scale is None
            or not data.is_cuda
            or not scale.is_cuda
            or data.element_size() != 1
            or scale.element_size() != 1
            or data.numel() != shape[0] * shape[1]
            or not data.is_contiguous()
            or scale.ndim != 2
            or scale.shape[0] < shape[0]
            or scale.shape[1] < shape[1] // 32
            or scale.stride(1) != 1
        ):
            raise ValueError("Unsupported native current-weight MXFP8 data/scale layout.")
        if bool(getattr(parameter, "_is_scale_inv_swizzled", False)) or bool(
            getattr(parameter, "_with_gemm_swizzled_scales", False)
        ):
            raise ValueError("Indexed raw scales require an explicit swizzled-scale adapter.")
        return data, scale

    def _signature(self):
        return tuple(
            (d.data_ptr(), d.shape, d.stride(), d.dtype, s.data_ptr(), s.shape, s.stride(), s.dtype)
            for d, s in [
                *(self._view(p, (2 * self.intermediate, self.hidden)) for p in self.fc1),
                *(self._view(p, (self.hidden, self.intermediate)) for p in self.fc2),
            ]
        )

    def validate(self):
        if torch.is_grad_enabled() or self._signature() != self.signature:
            raise RuntimeError(
                "Frozen indexed weights changed binding; rebuild after a validated rebind."
            )


class IndexedMxfp8Workspace:
    """Device-counted ragged experts; only row indices materialize before fc1."""

    def __init__(
        self,
        weights,
        geometry,
        activation,
        headers,
        local_slot_lookup,
        *,
        activation_dtype,
        block_m=128,
        num_sms=None,
        cta_waves=1,
        input_load='global',
        fc1_block_n=128,
        carry_pipeline=False,
        aligned_weights=False,
        tune_indexed=False,
        pool=None,
        row_capacity=None,
    ):
        if torch.is_grad_enabled() or block_m != 128:
            raise ValueError(
                "Native SM100 block-scaled execution requires a frozen128-row expert tile."
            )
        if weights.local_experts != geometry.local_experts:
            raise ValueError("Indexed weight slots differ from the VEP geometry.")
        if (
            local_slot_lookup.shape != (geometry.experts,)
            or local_slot_lookup.dtype != torch.int32
            or local_slot_lookup.device != weights.device
        ):
            raise ValueError("Expected owned logical-expert to local-slot lookup.")
        self.aligned_weights = aligned_weights
        if aligned_weights and any(
            d.data_ptr() % 16 or s.data_ptr() % 4 or s.stride(0) % 4 for d, s in weights.views
        ):
            raise ValueError("Vector loads require aligned MXFP8 weight and scale rows.")
        self.weights, self.geometry = weights, geometry
        self.activation, self.headers = activation, headers
        self.lookup = local_slot_lookup
        self.activation_dtype = activation_dtype
        self.block_m = block_m
        self.sms = num_sms or torch.cuda.get_device_properties(weights.device).multi_processor_count
        if (
            cta_waves not in (1, 2)
            or input_load not in ('global', 'tma_gather')
            or fc1_block_n not in (64, 128)
        ):
            raise ValueError("Unsupported indexed launch wave or operand load.")
        self.launch_ctas = self.sms * cta_waves
        if tune_indexed and (
            geometry.virtual_ep_size not in (4, 8)
            or not aligned_weights
            or input_load != 'tma_gather'
            or carry_pipeline
            or fc1_block_n != 128
            or cta_waves != 2
        ):
            raise ValueError("VEP4/8 tuning requires the fixed two-wave aligned gather path.")
        self.tune_indexed = tune_indexed
        self.input_load = input_load
        self.fc1_block_n = fc1_block_n
        if carry_pipeline and activation_dtype != 'mxfp8':
            raise ValueError("The carry prototype requires source-quantized FP8 activation.")
        self.carry_pipeline = bool(carry_pipeline)
        if self.carry_pipeline and geometry.source_chunk_tokens % (2 * geometry.ranks):
            raise ValueError("Carry chunks must preserve equal source-to-seed splits.")
        self.phase_compiled = {}
        n, h, i, l, k = (
            geometry.group_tokens,
            weights.hidden,
            weights.intermediate,
            weights.local_experts,
            geometry.topk,
        )
        self.pool = pool
        self.capacity = geometry.expert_row_capacity(block_m)
        if row_capacity is not None:
            if not 0 < row_capacity <= self.capacity or row_capacity % block_m or carry_pipeline:
                raise ValueError("Invalid bounded frozen expert capacity")
            self.capacity = row_capacity
        device = weights.device
        self.input = (
            activation
            if activation_dtype == 'mxfp8'
            else torch.empty((n, h + h // 32), device=device, dtype=torch.uint8)
        )
        self.input_descriptor = None
        if input_load == 'tma_gather':
            from triton.tools.tensor_descriptor import TensorDescriptor

            self.input_descriptor = TensorDescriptor.from_tensor(self.input, [1, 128])
        self.counts = torch.zeros(l, device=device, dtype=torch.int32)
        self.offsets = torch.empty(l + 1, device=device, dtype=torch.int32)
        self.cursors = torch.empty_like(self.counts)
        self.error = torch.zeros((), device=device, dtype=torch.int32)
        self.rows = torch.empty(self.capacity, device=device, dtype=torch.int32)
        self.probs = torch.empty(self.capacity, device=device, dtype=torch.float32)
        self.inverse = torch.empty((n, k), device=device, dtype=torch.int32)
        self.mid = self.scratch("mid", (self.capacity, i), torch.uint8)
        self.mid_scales = self.scratch("mid_scales", (self.capacity, i // 32), torch.uint8)
        self.expert_output = self.scratch("expert_output", (self.capacity, h), torch.bfloat16)
        self.partial = torch.empty((n, h), device=device, dtype=torch.bfloat16)
        if self.carry_pipeline:
            self.split_counts = torch.zeros((2, l), device=device, dtype=torch.int32)
            self.split_cursors = torch.empty_like(self.split_counts)
            self.phase_offsets = torch.empty((2, l + 1), device=device, dtype=torch.int32)
            self.phase_starts = torch.empty((2, l), device=device, dtype=torch.int32)

        self.weight_descriptors = None

    def scratch(self, name, shape, dtype, factory=torch.empty):
        if self.pool is None:
            return factory(shape, dtype=dtype, device=self.input.device)
        return self.pool.buffer(name, shape, dtype, self.input.device, factory)

    def bind_weight_descriptors(self, transport):
        """Bind before graph capture. FC2 reads complete, physically padded FC1 tiles."""
        from triton.tools.tensor_descriptor import TensorDescriptor

        if (
            not self.tune_indexed
            or transport.weights is not self.weights
            or self.weights.glu_interleave
        ):
            raise ValueError("Weight descriptors require aligned, noninterleaved VEP4/8.")
        self.weight_descriptors = tuple(transport.weight_descriptor(j) for j in (0, 1))
        self.mid_descriptor = TensorDescriptor.from_tensor(self.mid, [128, 128])

    def execute(self):
        self.prepare_indices()
        self.compute_phase()
        return self.reduce()

    def prepare_indices(self):
        g, w = self.geometry, self.weights
        n, h, l, k = g.group_tokens, w.hidden, w.local_experts, g.topk
        if self.activation_dtype == 'bf16':
            kernels.quantize_rows[(triton.cdiv(n, 4), triton.cdiv(h, 128))](
                self.activation,
                self.input,
                n,
                h,
                g.ranks,
                g.virtual_ep_size,
                False,
                4,
                128,
                num_warps=4,
            )
        if self.carry_pipeline:
            half = n // 2
            self.split_counts.zero_()
            for chunk in range(2):
                kernels.count_local_routes[(triton.cdiv(half * k, 256),)](
                    self.headers[chunk * half : (chunk + 1) * half],
                    self.lookup,
                    self.split_counts[chunk],
                    half * k,
                    g.experts,
                    256,
                    num_warps=4,
                )
            kernels.prefix_split_routes[(1,)](
                self.split_counts[0],
                self.split_counts[1],
                self.counts,
                self.offsets,
                self.phase_offsets[0],
                self.phase_offsets[1],
                self.phase_starts[0],
                self.phase_starts[1],
                self.split_cursors[0],
                self.split_cursors[1],
                self.error,
                l,
                self.block_m,
                self.capacity,
                triton.next_power_of_2(l),
                num_warps=4,
            )
            for chunk in range(2):
                kernels.scatter_local_routes[(triton.cdiv(half * k, 256),)](
                    self.headers[chunk * half : (chunk + 1) * half],
                    self.lookup,
                    self.split_counts[chunk],
                    self.offsets,
                    self.split_cursors[chunk],
                    self.rows,
                    self.probs,
                    self.inverse[chunk * half : (chunk + 1) * half],
                    self.error,
                    half * k,
                    g.experts,
                    k,
                    self.capacity,
                    256,
                    BeforeCounts=self.split_counts[0] if chunk else None,
                    ROW_BASE=chunk * half,
                    num_warps=4,
                )
        else:
            self.counts.zero_()
            kernels.count_local_routes[(triton.cdiv(n * k, 256),)](
                self.headers, self.lookup, self.counts, n * k, g.experts, 256, num_warps=4
            )
            kernels.prefix_local_routes[(1,)](
                self.counts,
                self.offsets,
                self.cursors,
                self.error,
                l,
                self.block_m,
                self.capacity,
                triton.next_power_of_2(l),
                num_warps=4,
            )
            kernels.scatter_local_routes[(triton.cdiv(n * k, 256),)](
                self.headers,
                self.lookup,
                self.counts,
                self.offsets,
                self.cursors,
                self.rows,
                self.probs,
                self.inverse,
                self.error,
                n * k,
                g.experts,
                k,
                self.capacity,
                256,
                num_warps=4,
            )
        torch._assert_async(self.error == 0, "Indexed VEP dropless row-capacity contract exceeded.")

    def compute_phase(self, phase=None):
        w = self.weights
        h, i, l = w.hidden, w.intermediate, w.local_experts
        kwargs = {}
        if phase is not None:
            if not self.carry_pipeline or phase not in (0, 1):
                raise ValueError("Invalid indexed carry compute phase.")
            kwargs = dict(
                WorkOffsets=self.phase_offsets[phase],
                RowStarts=self.phase_starts[phase],
                PHASE=True,
            )
        kwargs["ALIGNED_WEIGHTS"] = self.aligned_weights
        # FC1 uses two accumulators and a fused epilogue. One persistent CTA
        # per SM avoids a second tail wave. FC2 benefits from two concurrent CTAs.
        fc1_grid = self.sms if self.tune_indexed else self.launch_ctas
        warps = 4 if self.tune_indexed else 8
        first, second = {}, {}
        if self.weight_descriptors is not None:
            (fc1, rows1), (fc2, rows2) = self.weight_descriptors
            first = dict(WeightDescriptor=fc1, WeightRows=rows1, USE_WEIGHT_TMA=True)
            second = dict(
                WeightDescriptor=fc2,
                WeightRows=rows2,
                MidDescriptor=self.mid_descriptor,
                USE_WEIGHT_TMA=True,
            )
        self.fc1_kernel = kernels.indexed_fc1[(fc1_grid,)](
            self.input,
            self.rows,
            self.probs,
            self.counts,
            self.offsets,
            w.fc1_data_ptrs,
            w.fc1_scale_ptrs,
            self.mid,
            self.mid_scales,
            h,
            i,
            l,
            w.fc1_scale_stride,
            w.glu_interleave,
            w.clamp,
            0.0,
            w.post_probs,
            self.block_m,
            self.fc1_block_n,
            128,
            triton.next_power_of_2(l),
            fc1_grid,
            XDescriptor=self.input_descriptor,
            USE_TMA=self.input_descriptor is not None,
            num_warps=warps,
            **first,
            **kwargs,
        )
        self.fc2_kernel = kernels.indexed_fc2[(self.launch_ctas,)](
            self.mid,
            self.mid_scales,
            self.probs,
            self.counts,
            self.offsets,
            w.fc2_data_ptrs,
            w.fc2_scale_ptrs,
            self.expert_output,
            h,
            i,
            l,
            w.fc2_scale_stride,
            w.post_probs,
            self.block_m,
            128,
            128,
            triton.next_power_of_2(l),
            self.launch_ctas,
            num_warps=warps,
            **second,
            **kwargs,
        )
        if phase is not None:
            self.phase_compiled[phase] = (self.fc1_kernel, self.fc2_kernel)

    def reduce(self):
        g, w = self.geometry, self.weights
        n, h, k = g.group_tokens, w.hidden, g.topk
        kernels.reduce_local_outputs[(triton.cdiv(n * h, 1024),)](
            self.expert_output, self.inverse, self.partial, n, h, k, 1024, num_warps=4
        )
        return self.partial

    def diagnostics(self):
        self.validate_compiled()
        counts = self.counts.cpu().tolist()
        aligned = [((n + self.block_m - 1) // self.block_m) * self.block_m for n in counts]
        phase_rows = None
        if self.carry_pipeline:
            phase_rows = self.phase_offsets[:, -1].cpu().tolist()
            if sum(phase_rows) != sum(aligned):
                raise RuntimeError("Carry phase work amplified expert padding.")
        return dict(
            aligned_weights=self.aligned_weights,
            real_counts=counts,
            aligned_counts=aligned,
            real_rows=sum(counts),
            carry_pipeline=self.carry_pipeline,
            phase_aligned_rows=phase_rows,
            input_load=self.input_load,
            launch_ctas=self.launch_ctas,
            fc1_ctas=self.sms if self.tune_indexed else self.launch_ctas,
            fc2_ctas=self.launch_ctas,
            weight_tma=self.weight_descriptors is not None,
            gemm_warps=4 if self.tune_indexed else 8,
            fc1_block_n=self.fc1_block_n,
            fc1_registers=max(p[0].n_regs for p in self._compiled_pairs()),
            fc2_registers=max(p[1].n_regs for p in self._compiled_pairs()),
            tma_gather4='gather4' in self.fc1_kernel.asm['ptx'],
            aligned_rows=sum(aligned),
            row_capacity=self.capacity,
            alignment=self.block_m,
            source_activation_dtype=self.activation_dtype,
            native_fc1_mma='tcgen05.mma' in self.fc1_kernel.asm['ptx']
            and 'block_scale' in self.fc1_kernel.asm['ptx'],
            native_fc2_mma='tcgen05.mma' in self.fc2_kernel.asm['ptx']
            and 'block_scale' in self.fc2_kernel.asm['ptx'],
        )

    def validate_compiled(self):
        for pair in self._compiled_pairs():
            for kernel in pair:
                ptx = kernel.asm['ptx']
                if 'tcgen05.mma' not in ptx or 'block_scale' not in ptx:
                    raise RuntimeError("Indexed MXFP8 must execute native SM100 block-scaled MMA.")
            if self.input_load == 'tma_gather' and 'gather4' not in pair[0].asm['ptx']:
                raise RuntimeError(
                    "The requested indexed TMA load did not lower to hardware gather4."
                )

    def _compiled_pairs(self):
        return (
            self.phase_compiled.values()
            if self.carry_pipeline
            else [(self.fc1_kernel, self.fc2_kernel)]
        )
