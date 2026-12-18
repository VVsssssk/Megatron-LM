# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-layer rowwise MXFP8 transport for fixed, frozen VEP."""

from types import SimpleNamespace

import torch
import torch.distributed as dist

from megatron.core.transformer.moe.virtual_ep_indexed_experts import IndexedMxfp8Weights
from megatron.core.transformer.moe.virtual_ep_policy import fixed_virtual_ep_layout


class FrozenVepPool:
    """One stage-owned CE receive window and scratch set for serial frozen layers."""

    def __init__(self):
        self.layout = None
        self.buffers = {}
        self.owner = None
        self.users = set()
        self.last_read = None

    def attach(self, key, layout):
        if self.owner is not None or key in self.users:
            raise RuntimeError("Cannot attach a layer to an active or duplicate slot")
        if self.layout is not None and self.layout != layout:
            raise ValueError("Incompatible frozen VEP pool layout")
        self.layout = layout
        self.users.add(key)

    def buffer(self, name, shape, dtype, device, factory=torch.empty):
        if not self.users or self.owner is not None:
            raise RuntimeError("Allocate frozen VEP storage only during setup")
        if name not in self.buffers:
            self.buffers[name] = factory(shape, dtype=dtype, device=device)
        tensor = self.buffers[name]
        if tensor.shape != torch.Size(shape) or tensor.dtype != dtype or tensor.device != device:
            raise ValueError(f"Incompatible shared VEP buffer: {name}")
        return tensor

    def acquire(self, key, stream):
        if key not in self.users or self.owner is not None:
            raise RuntimeError("The frozen VEP slot is busy or detached")
        if self.last_read is not None:
            stream.wait_event(self.last_read)
        self.owner = key

    def release(self, key, stream):
        if self.owner is not key or key not in self.users:
            raise RuntimeError("Only the active layer can release the frozen VEP slot")
        if self.last_read is None:
            self.last_read = torch.cuda.Event()
        self.last_read.record(stream)
        self.owner = None

    def detach(self, key):
        if self.owner is not None or key not in self.users:
            raise RuntimeError("Cannot detach an active or unknown VEP layer")
        self.users.remove(key)
        if not self.users:
            self.buffers.clear()
            self.layout = self.last_read = None


class VirtualEpAllGatherTransport:
    """Own both registered arenas and serialize reuse after the last consumer."""

    def __init__(self, group, size, experts, config, *, source_mode="pack", pool=None):
        if source_mode not in ("pack", "static", "arena", "resident"):
            raise ValueError("Unknown CE weight source mode")
        if pool is not None and source_mode == "resident":
            raise ValueError("Resident weights cannot share a CE receive window")
        self.pool = pool
        self.key = object()
        self.source_mode = source_mode
        self.original_bindings = []
        self.pack_count = 0
        self.gather_count = 0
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
        shape = (self.groups * self.home_bytes,)
        if pool is None:
            self.weight_arena = symm_mem.empty(shape, dtype=torch.uint8, device=self.device)
        else:
            pool.attach(self.key, (group, size, self.device, self.stream, self.member_numels))
            self.weight_arena = pool.buffer(
                "weights", shape, torch.uint8, self.device, symm_mem.empty
            )
        # Bootstrap disjoint CE teams once on the existing EP group. A locally
        # synchronized temporary group can reuse a stale store key on reopen.
        ids = [None] * dist.get_world_size(group)
        dist.all_gather_object(
            ids, self.native.unique_id() if self.group_rank == 0 else None, group=group
        )
        if any((value is not None) != (i < size) for i, value in enumerate(ids)):
            raise RuntimeError("Unexpected CE team bootstrap participants")
        self.comm = self.native.Communicator(
            ids[self.rank % size],
            self.groups,
            self.group_rank,
            True,
            self.source_arena.data_ptr(),
            self.weight_arena.data_ptr(),
            self.home_bytes,
        )

        self.weight_arena.zero_()
        self.layout = fixed_virtual_ep_layout(256, 64, size)[self.rank]
        if source_mode != "pack":
            # Initialize once before the first producer event. In arena mode the
            # registered source also becomes the frozen model's live row storage.
            for index, (offset, tensor, count) in enumerate(self.spans):
                dst = self.source_arena.narrow(0, offset, count).view_as(tensor)
                dst.copy_(tensor)
                if source_mode == "arena":
                    param = (fc1 + fc2)[index // 2]
                    field = ("_rowwise_data", "_rowwise_scale_inv")[index % 2]
                    original = getattr(param, field)
                    self.original_bindings.append((param, field, original))
                    setattr(param, field, dst)
            if source_mode == "arena":
                self.home = IndexedMxfp8Weights(fc1, fc2, **self.options)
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
        if self.pool is not None:
            self.pool.acquire(self.key, self.weight_stream)
        self.weight_stream.wait_event(ready)
        with torch.cuda.stream(self.weight_stream):
            if self.source_mode == "pack":
                self.pack_source()
                self.pack_count += 1
            if self.source_mode != "resident" or self.gather_count == 0:
                self.gather_weights()
                self.gather_count += 1
            self.done.record()
        self.pending = True
        self.pushes += 1

    def pack_source(self):
        self.native.pack(self.spans, self.weight_stream.cuda_stream)

    def gather_weights(self):
        self.comm.enqueue(
            self.source_arena.data_ptr(),
            self.weight_arena.data_ptr(),
            self.home_bytes,
            self.weight_stream.cuda_stream,
        )

    def wait(self):
        if not self.pending or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Missing matching frozen VEP prefetch")
        self.stream.wait_event(self.done)
        self.pending = False

    def release(self):
        if self.pool is not None:
            if self.pending or torch.cuda.current_stream(self.device) != self.stream:
                raise RuntimeError("Release only after the owner stream consumes the weights")
            self.pool.release(self.key, self.stream)

    def close(self):
        if not self.closed:
            if self.pool is not None and self.pool.owner is not None:
                raise RuntimeError("Finish the active VEP layer before closing")
            torch.cuda.synchronize(self.device)
            for param, field, original in self.original_bindings:
                setattr(param, field, original)
            self.original_bindings.clear()
            self.comm.close()
            if self.pool is not None:
                self.pool.detach(self.key)
            self.closed = True
