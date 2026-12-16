# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-layer rowwise MXFP8 transport for fixed, frozen VEP."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist

from megatron.core.transformer.moe.virtual_ep_indexed_experts import IndexedMxfp8Weights
from megatron.core.transformer.moe.virtual_ep_policy import fixed_virtual_ep_layout


class VirtualEpAllGatherTransport:
    """Own both registered arenas and serialize reuse after the last consumer."""

    def __init__(self, group, size, experts, config):
        fc1, fc2 = [
            [linear.get_parameter(f"weight{i}") for i in range(4)]
            for linear in (experts.linear_fc1, experts.linear_fc2)
        ]
        self.options = dict(
            glu_interleave=config.moe_mlp_glu_interleave_size,
            clamp=config.activation_func_clamp_value,
            post_probs=config.deterministic_mode,
        )
        self.home = IndexedMxfp8Weights(fc1, fc2, **self.options)
        if size not in (4, 8, 16) or dist.get_world_size(group) != 64:
            raise ValueError("Expected EP64 and VEP4, VEP8 or VEP16")
        self.device = self.home.device
        self.rank = dist.get_rank(group)
        self.homes = 4
        self.groups = 64 // size
        self.virtual_ep_size = size
        self.group_rank = self.rank // size
        self.member_numels = (fc1[0].numel(), fc2[0].numel())
        self.closed = False
        self.pending = False
        self.pushes = 0
        self.stream = torch.cuda.current_stream(self.device)
        self.weight_stream = torch.cuda.Stream(device=self.device)
        self.done = torch.cuda.Event()
        self.scale_numels = tuple(n // 32 for n in self.member_numels)
        self.offsets = [0, 4 * (self.member_numels[0] + self.scale_numels[0])]
        self.home_bytes = 4 * sum(self.member_numels + self.scale_numels)
        import torch.distributed._symmetric_memory as symm_mem

        from megatron.core.transformer.moe.ops.vep_nccl_allgather import initialize

        self.native = initialize()
        if self.native.version() < 22800:
            raise RuntimeError("NCCL >=2.28 required")
        self.spans = []
        for i, (data, scale) in enumerate(self.home.views):
            p, local = divmod(i, 4)
            n, sn = self.member_numels[p], self.scale_numels[p]
            for tensor, count, offset in [(data, n, local * n), (scale, sn, 4 * n + local * sn)]:
                if (
                    tensor.device != self.device
                    or tensor.dtype != torch.uint8
                    or tensor.numel() != count
                    or not tensor.is_contiguous()
                ):
                    raise ValueError("Expected contiguous native rowwise MXFP8 data and scales")
                self.spans.append((self.offsets[p] + offset, tensor, count))
        # Initialize the actual CUDA process-group backend before NCCL allocations.
        dist.barrier(group=group, device_ids=[self.device.index])
        if symm_mem.get_backend(self.device) != 'NCCL':
            symm_mem.set_backend('NCCL')
        self.source_arena = symm_mem.empty(self.home_bytes, dtype=torch.uint8, device=self.device)
        self.weight_arena = symm_mem.empty(
            self.groups * self.home_bytes, dtype=torch.uint8, device=self.device
        )
        ep_members = dist.get_process_group_ranks(group)
        position = self.rank % self.virtual_ep_size
        members = [ep_members[g * self.virtual_ep_size + position] for g in range(self.groups)]
        # Teams are disjoint; local synchronization avoids involving unrelated EP teams.
        self.team = dist.new_group(
            ranks=members,
            backend='nccl',
            timeout=timedelta(minutes=15),
            use_local_synchronization=True,
        )
        message = [self.native.unique_id() if self.group_rank == 0 else None]
        dist.broadcast_object_list(message, src=members[0], group=self.team, device=self.device)
        self.comm = self.native.Communicator(
            message[0],
            self.groups,
            self.group_rank,
            True,
            self.source_arena.data_ptr(),
            self.weight_arena.data_ptr(),
            self.home_bytes,
        )

        self.weight_arena.zero_()
        self.layout = fixed_virtual_ep_layout(256, 64, size)[self.rank]
        self.spans = [
            (
                self.source_arena.data_ptr() + offset,
                t.data_ptr(),
                count,
                self.source_arena.data_ptr(),
                self.home_bytes,
                t.untyped_storage().data_ptr(),
                t.untyped_storage().nbytes(),
            )
            for offset, t, count in self.spans
        ]
        for p, params in enumerate((fc1, fc2)):
            n, sn = self.member_numels[p], self.scale_numels[p]
            example = params[0]
            for expert in self.layout[4:]:
                owner, local = divmod(expert, 4)
                base = (owner // size) * self.home_bytes + self.offsets[p]
                data = self.weight_arena.narrow(0, base + local * n, n).view(example.shape)
                scale = self.weight_arena.narrow(0, base + 4 * n + local * sn, sn).view(
                    example._rowwise_scale_inv.shape
                )
                params.append(
                    SimpleNamespace(
                        device=self.device,
                        shape=example.shape,
                        _rowwise_data=data,
                        _rowwise_scale_inv=scale,
                    )
                )
        self.weights = IndexedMxfp8Weights(fc1, fc2, **self.options)
        dist.barrier(group=group, device_ids=[self.device.index])

    def weight_descriptor(self, projection):
        """Reference the current CE result, including the local owner's own slice."""
        from triton.tools.tensor_descriptor import TensorDescriptor

        from megatron.core.transformer.moe.virtual_ep_policy import gathered_weight_rows

        width = (self.weights.hidden, self.weights.intermediate)[projection]
        rows = gathered_weight_rows(
            self.layout,
            self.virtual_ep_size,
            self.homes,
            self.home_bytes,
            self.offsets[projection],
            self.member_numels[projection],
            width,
        )
        descriptor = TensorDescriptor.from_tensor(self.weight_arena.view(-1, width), [128, 128])
        return descriptor, torch.tensor(rows, device=self.device, dtype=torch.int32)

    def prefetch(self, ready):
        if (
            self.closed
            or self.pending
            or torch.is_grad_enabled()
            or torch.cuda.current_stream(self.device) != self.stream
        ):
            raise RuntimeError("VEP requires a single frozen producer and consumer stream")
        self.weights.validate()
        self.weight_stream.wait_event(ready)
        with torch.cuda.stream(self.weight_stream):
            self.native.pack(self.spans, self.weight_stream.cuda_stream)
            self.comm.enqueue(
                self.source_arena.data_ptr(),
                self.weight_arena.data_ptr(),
                self.home_bytes,
                self.weight_stream.cuda_stream,
            )
            self.done.record()
        self.pending = True
        self.pushes += 1

    def wait(self):
        if not self.pending or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Missing matching frozen VEP prefetch")
        self.stream.wait_event(self.done)
        self.pending = False

    def close(self):
        if not self.closed:
            torch.cuda.synchronize(self.device)
            self.comm.close()
            dist.destroy_process_group(self.team)
            self.closed = True
