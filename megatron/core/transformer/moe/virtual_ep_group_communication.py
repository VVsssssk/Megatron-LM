# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Route-independent activation exchange with separate metadata/return lanes."""

from datetime import timedelta

import torch
import torch.distributed as dist
import triton

from megatron.core.transformer.moe.ops import virtual_ep_group_kernels as kernels
from megatron.core.transformer.moe.virtual_ep_group_policy import VirtualEpGroupGeometry


class VirtualEpGroupExchange:
    """Owned persistent buffers for fixed seed exchange and subgroup collectives.

    The consumer must wait each payload/header event, submit every partial
    output, and join all returned chunks before starting another invocation.
    Separate communicators prevent large activation operations from queueing
    the much smaller real-route metadata behind a later activation chunk.
    """

    def __init__(
        self,
        ep_group,
        virtual_ep_size,
        *,
        source_tokens,
        hidden_size,
        chunks=1,
        activation_dtype="mxfp8",
        topk=6,
        experts=256,
        header_backend='seed',
        return_parts=1,
    ):
        if not dist.is_initialized() or ep_group is None:
            raise ValueError("Group activation exchange requires an explicit initialized EP group.")
        if torch.is_grad_enabled():
            raise RuntimeError("Group activation prototype is frozen forward only.")
        if chunks not in (1, 2) or source_tokens % chunks:
            raise ValueError("Select one or two equal source chunks.")
        if activation_dtype not in ("bf16", "mxfp8") or hidden_size % 128:
            raise ValueError("Unsupported activation precision or feature alignment.")
        if header_backend not in ('seed', 'global_ce_allgather', 'direct'):
            raise ValueError("Unknown compact-header transport.")
        self.header_backend = header_backend
        self.ep_group = ep_group
        self.ranks, self.rank = dist.get_world_size(ep_group), dist.get_rank(ep_group)
        if dist.get_world_size() != self.ranks:
            raise ValueError("This frozen prototype requires EP to span the full process world.")
        self.geometry = VirtualEpGroupGeometry(
            self.ranks, virtual_ep_size, source_tokens // chunks, experts, topk
        )
        if return_parts not in (1, 2, 4) or self.geometry.tokens_per_split % return_parts:
            raise ValueError("Return slicing must preserve equal per-source seed splits")
        if return_parts > 1 and chunks != 1:
            raise ValueError("Split returns need a single activation chunk")
        self.return_parts = return_parts
        self.source_tokens, self.hidden_size = source_tokens, hidden_size
        self.chunks, self.activation_dtype = chunks, activation_dtype
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.group_id = self.rank // virtual_ep_size
        members = dist.get_process_group_ranks(ep_group)
        self.owned_groups = []

        def new_group(ranks, high_priority=False):
            options = dist.ProcessGroupNCCL.Options()
            options.is_high_priority_stream = high_priority
            group = dist.new_group(
                ranks=ranks, backend="nccl", pg_options=options, timeout=timedelta(minutes=20)
            )
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                self.owned_groups.append(group)
            return group

        self.activation_world = new_group(members)
        self.header_world = None if header_backend == "direct" else new_group(members, True)
        self.return_world = new_group(members)
        execution = {}
        for lane in ("activation", "header", "return"):
            if lane == 'header' and header_backend != 'seed':
                continue
            for group_id in range(self.geometry.groups):
                subgroup = new_group(
                    members[group_id * virtual_ep_size : (group_id + 1) * virtual_ep_size],
                    lane == "header",
                )
                if group_id == self.group_id:
                    execution[lane] = subgroup
        self.execution = execution
        self.activation_stream = torch.cuda.Stream()
        self.header_stream = torch.cuda.Stream(priority=-1)
        self.return_stream = torch.cuda.Stream()
        self.rs_stream = torch.cuda.Stream() if return_parts > 1 else self.return_stream
        self.rs_ready = [torch.cuda.Event() for _ in range(chunks * return_parts)]
        self.input_ready, self.router_ready, self.done = [torch.cuda.Event() for _ in range(3)]
        self.payload_ready = [torch.cuda.Event() for _ in range(chunks)]
        self.header_ready = [torch.cuda.Event() for _ in range(chunks)]
        self.compute_ready = [torch.cuda.Event() for _ in range(chunks * return_parts)]
        self.output_ready = [torch.cuda.Event() for _ in range(chunks * return_parts)]
        self.buffers = []
        c, n, h, k = (
            self.geometry.source_chunk_tokens,
            self.geometry.group_tokens,
            hidden_size,
            topk,
        )
        wire_h = h + h // 32 if activation_dtype == "mxfp8" else h
        wire_dtype = torch.uint8 if activation_dtype == "mxfp8" else torch.bfloat16
        # Chunk views share the final token-order arena. Indexed grouping sees
        # all rows without concatenating/moving activations or padding experts
        # independently for each communication chunk.
        self.activation = torch.empty((chunks * n, wire_h), device=self.device, dtype=wire_dtype)
        self.header_probe = None
        self.header_handle = self.header_window = self.header_peers = None
        if header_backend == "direct":
            import torch.distributed._symmetric_memory as symm

            if self.ranks > 64 or self.ranks != triton.next_power_of_2(self.ranks):
                raise ValueError("Direct header exchange requires a power-of-two world up to 64.")
            if symm.get_backend(self.device) != "NCCL":
                raise ValueError("Direct headers require NCCL symmetric memory.")
            dist.all_reduce(torch.zeros(1, device=self.device), group=ep_group)
            # One symmetric allocation: final header rows plus padded ownership flags.
            total = chunks * n * k
            self.header_window = symm.empty(
                total + chunks * self.ranks * 16, device=self.device, dtype=torch.int64
            )
            self.header_handle = symm.rendezvous(self.header_window, ep_group)
            self.headers = self.header_window[:total].view(chunks * n, k)
            self.flags = self.header_window[total:].view(chunks, self.ranks * 16)
            self.flags.zero_()
            self.peer_views = tuple(
                self.header_handle.get_buffer(peer, (self.header_window.numel(),), torch.int64)
                for peer in range(self.ranks)
            )
            self.header_peers = torch.tensor(
                [view.data_ptr() for view in self.peer_views], dtype=torch.int64, device=self.device
            )
            if not bool(torch.all(self.header_peers != 0)):
                raise RuntimeError("Every EP rank must be peer-addressable.")
            torch.cuda.synchronize(self.device)
            dist.barrier(group=ep_group, device_ids=[self.device.index])
        else:
            self.headers = torch.empty((chunks * n, k), device=self.device, dtype=torch.int64)
        self.header_comms = []
        header_native = header_symm = None
        if header_backend == 'global_ce_allgather':
            import torch.distributed._symmetric_memory as header_symm

            from megatron.core.transformer.moe.ops.vep_nccl_allgather import initialize

            dist.barrier(group=self.ep_group, device_ids=[self.device.index])
            if header_symm.get_backend(self.device) != 'NCCL':
                raise ValueError(
                    "CE headers require the existing NCCL symmetric-memory allocation backend."
                )
            header_native = initialize()
        for index in range(chunks):
            self.buffers.append(
                dict(
                    send=torch.empty((c, wire_h), device=self.device, dtype=wire_dtype),
                    seed=torch.empty((c, wire_h), device=self.device, dtype=wire_dtype),
                    activation=self.activation[index * n : (index + 1) * n],
                    header_send=torch.empty((c, k), device=self.device, dtype=torch.int64),
                    header_seed=torch.empty((c, k), device=self.device, dtype=torch.int64),
                    headers=self.headers[index * n : (index + 1) * n],
                    header_error=torch.zeros((), device=self.device, dtype=torch.int32),
                    reduced=torch.empty((c, h), device=self.device, dtype=torch.bfloat16),
                    returned=torch.empty((c, h), device=self.device, dtype=torch.bfloat16),
                )
            )
            if header_backend == "direct":
                self.buffers[-1]["flags"] = self.flags[index]
                self.buffers[-1]["peers"] = self.header_peers + index * n * k * 8
            if header_native is not None:
                buffers = self.buffers[-1]
                buffers['header_send'] = header_symm.empty(
                    (c, k), device=self.device, dtype=torch.int64
                )
                buffers['global_headers'] = header_symm.empty(
                    (self.ranks * c, k), device=self.device, dtype=torch.int64
                )
                message = [header_native.unique_id() if self.rank == 0 else None]
                dist.broadcast_object_list(
                    message, src=members[0], group=self.header_world, device=self.device
                )
                comm = header_native.Communicator(
                    message[0],
                    self.ranks,
                    self.rank,
                    True,
                    buffers['header_send'].data_ptr(),
                    buffers['global_headers'].data_ptr(),
                    c * k * 8,
                )
                self.header_comms.append(comm)
        self.output = torch.empty((source_tokens, h), device=self.device, dtype=torch.bfloat16)
        self.active = self.metadata_started = self.used = self.output_pending = False
        self.closed = False
        self.invocations = 0
        self.comm_graphs = {}
        self.comm_replays = {}
        self.graph_partial = None

    def capture_communication(self, partial, *, header_only=False):
        """Capture only persistent-buffer collectives between complete forwards.

        All ranks enter once in identical order after the eager audit. Packing,
        header validation and cross-stream producer/consumer events stay live.
        The return graph borrows the workspace's persistent partial tensor.
        """
        if (
            self.closed
            or self.active
            or self.output_pending
            or not self.used
            or self.comm_graphs
            or torch.is_grad_enabled()
        ):
            raise RuntimeError("Capture once after a completed eager exchange.")
        if self.return_parts != 1 and not header_only:
            raise ValueError("Split returns require per-slice events outside the return graph")
        if self.header_backend not in ("seed", "direct") or self.chunks != 1:
            raise ValueError("Communication capture requires a single seed or direct exchange.")
        if (
            partial.shape != (self.geometry.group_tokens, self.hidden_size)
            or partial.device != self.device
            or partial.dtype != torch.bfloat16
            or not partial.is_contiguous()
        ):
            raise ValueError("Capture requires the persistent BF16 partial buffer.")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.ep_group)
        graphs = {}
        for lane in (("header",) if header_only else ("activation", "header", "return")):
            stream = getattr(self, lane + "_stream")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                getattr(self, "_" + lane + "_ops")(0, self.buffers[0], partial)
            graphs[lane] = graph
        self.graph_partial = partial
        self.comm_graphs = graphs
        self.comm_replays = dict.fromkeys(graphs, 0)

    def _submit(self, lane, index, buffers, partial=None):
        if lane not in self.comm_graphs:
            return getattr(self, "_" + lane + "_ops")(index, buffers, partial)
        if partial is not None and partial.data_ptr() != self.graph_partial.data_ptr():
            raise RuntimeError("Captured VEP return buffer changed address.")
        with torch.profiler.record_function("vep_" + lane + "_collective_graph"):
            self.comm_graphs[lane].replay()
        self.comm_replays[lane] += 1

    def _activation_ops(self, index, buffers, partial=None):
        with torch.profiler.record_function("vep_activation_seed_alltoall"):
            dist.all_to_all_single(buffers["seed"], buffers["send"], group=self.activation_world)
        with torch.profiler.record_function("vep_activation_group_allgather"):
            dist.all_gather_into_tensor(
                buffers["activation"], buffers["seed"], group=self.execution["activation"]
            )

    def _header_ops(self, index, buffers, partial=None):
        if self.header_backend == "direct":
            g = self.geometry
            with torch.profiler.record_function("vep_header_direct_write"):
                kernels.push_group_headers[(self.ranks,)](
                    buffers["header_send"],
                    buffers["peers"],
                    self.rank,
                    g.source_chunk_tokens,
                    self.ranks,
                    g.virtual_ep_size,
                    g.topk,
                    self.chunks * g.group_tokens * g.topk
                    + index * (self.ranks * 16 - g.group_tokens * g.topk),
                    512,
                    num_warps=4,
                )
            if self.header_probe is not None:
                self.header_probe[1].record()
            with torch.profiler.record_function("vep_header_device_wait"):
                kernels.wait_group_headers[(1,)](buffers["flags"], self.ranks, num_warps=2)
            return
        with torch.profiler.record_function("vep_header_seed_alltoall"):
            dist.all_to_all_single(
                buffers["header_seed"], buffers["header_send"], group=self.header_world
            )
        if self.header_probe is not None:
            self.header_probe[1].record()
        with torch.profiler.record_function("vep_header_group_allgather"):
            dist.all_gather_into_tensor(
                buffers["headers"], buffers["header_seed"], group=self.execution["header"]
            )

    def _return_ops(self, index, buffers, partial=None):
        self.reduce_output(buffers["reduced"], partial)
        self.return_output(index, buffers["returned"], buffers["reduced"])

    def reduce_output(self, reduced, partial):
        with torch.profiler.record_function("vep_group_reduce_scatter"):
            dist.reduce_scatter_tensor(reduced, partial, group=self.execution["return"])

    def return_output(self, index, returned, reduced):
        c, h = self.geometry.source_chunk_tokens // self.return_parts, self.hidden_size
        with torch.profiler.record_function("vep_return_seed_alltoall"):
            dist.all_to_all_single(returned, reduced, group=self.return_world)
        kernels.unpack_seed_bf16[(triton.cdiv(c * h, 1024),)](
            returned,
            self.output[index * c : (index + 1) * c],
            c,
            h,
            self.ranks,
            self.geometry.virtual_ep_size,
            1024,
            num_warps=4,
        )

    def start(self, hidden):
        if self.closed or self.active or self.output_pending or torch.is_grad_enabled():
            raise RuntimeError("Consume the prior frozen group invocation before reuse.")
        if (
            hidden.device != self.device
            or hidden.dtype != torch.bfloat16
            or hidden.numel() != self.source_tokens * self.hidden_size
            or not hidden.is_contiguous()
        ):
            raise ValueError(
                "Group exchange input must be the expected contiguous BF16 activation."
            )
        self.active, self.metadata_started = True, False
        self.return_submitted = [False] * (self.chunks * self.return_parts)
        self.invocations += 1
        self.input_shape = hidden.shape
        hidden.record_stream(self.activation_stream)
        self.input_ready.record()
        c, h = self.geometry.source_chunk_tokens, self.hidden_size
        flat = hidden.view(self.source_tokens, h)
        with torch.cuda.stream(self.activation_stream):
            if self.used:
                self.activation_stream.wait_event(self.done)
            self.activation_stream.wait_event(self.input_ready)
            for index, buffers in enumerate(self.buffers):
                source = flat[index * c : (index + 1) * c]
                with torch.profiler.record_function("vep_activation_pack"):
                    if self.activation_dtype == "mxfp8":
                        kernels.quantize_rows[(triton.cdiv(c, 4), triton.cdiv(h, 128))](
                            source,
                            buffers["send"],
                            c,
                            h,
                            self.ranks,
                            self.geometry.virtual_ep_size,
                            True,
                            4,
                            128,
                            num_warps=4,
                        )
                    else:
                        kernels.pack_seed_bf16[(triton.cdiv(c * h, 1024),)](
                            source,
                            buffers["send"],
                            c,
                            h,
                            self.ranks,
                            self.geometry.virtual_ep_size,
                            1024,
                            num_warps=4,
                        )
                self._submit("activation", index, buffers)
                self.payload_ready[index].record()

    def start_headers(self, probabilities, routes):
        if not self.active or self.metadata_started or torch.is_grad_enabled():
            raise RuntimeError("Headers must follow exactly one current activation invocation.")
        sparse = routes.dtype in (torch.int32, torch.int64)
        expected = (self.source_tokens, self.geometry.topk if sparse else self.geometry.experts)
        if (
            probabilities.shape != expected
            or routes.shape != expected
            or probabilities.dtype not in (torch.float32, torch.bfloat16)
            or (not sparse and routes.dtype != torch.bool)
            or probabilities.device != self.device
            or routes.device != self.device
        ):
            raise ValueError(
                "Unsupported logical router header contract: "
                f"probs={probabilities.shape,probabilities.dtype,probabilities.device,probabilities.stride()}, "
                f"routes={routes.shape,routes.dtype,routes.device,routes.stride()}, expected={expected,self.device}"
            )
        self.metadata_started = True
        probabilities.record_stream(self.header_stream)
        routes.record_stream(self.header_stream)
        self.router_ready.record()
        c = self.geometry.source_chunk_tokens
        with torch.cuda.stream(self.header_stream):
            if self.used:
                self.header_stream.wait_event(self.done)
            self.header_stream.wait_event(self.router_ready)
            for index, buffers in enumerate(self.buffers):
                buffers["header_error"].zero_()
                with torch.profiler.record_function("vep_compact_route_headers"):
                    pack = (
                        kernels.pack_sparse_route_headers if sparse else kernels.pack_route_headers
                    )
                    pack[(triton.cdiv(c, 8),)](
                        probabilities[index * c : (index + 1) * c],
                        routes[index * c : (index + 1) * c],
                        buffers["header_send"],
                        buffers["header_error"],
                        c,
                        self.geometry.experts,
                        self.geometry.topk,
                        self.ranks,
                        self.geometry.virtual_ep_size,
                        *probabilities.stride(),
                        *routes.stride(),
                        8,
                        triton.next_power_of_2(
                            self.geometry.topk if sparse else self.geometry.experts
                        ),
                        num_warps=4,
                    )
                    torch._assert_async(
                        buffers["header_error"] == 0,
                        "Malformed real routes in group header packing.",
                    )
                if self.header_backend == 'global_ce_allgather':
                    with torch.profiler.record_function('vep_header_global_ce_allgather'):
                        self.header_comms[index].enqueue(
                            buffers['header_send'].data_ptr(),
                            buffers['global_headers'].data_ptr(),
                            c * self.geometry.topk * 8,
                            self.header_stream.cuda_stream,
                        )
                    with torch.profiler.record_function('vep_select_group_headers'):
                        kernels.select_group_headers[
                            (triton.cdiv(self.geometry.group_tokens * self.geometry.topk, 256),)
                        ](
                            buffers['global_headers'],
                            buffers['headers'],
                            c,
                            self.ranks,
                            self.geometry.virtual_ep_size,
                            self.group_id,
                            self.geometry.topk,
                            256,
                            num_warps=4,
                        )
                else:
                    if self.header_probe is not None:
                        self.header_probe[0].record()
                    self._submit("header", index, buffers)
                    if self.header_probe is not None:
                        self.header_probe[2].record()
                self.header_ready[index].record()

    def measure_headers(self, forward, rounds=10):
        """Untimed diagnostics on real packed headers; never cache a model result."""
        if (
            self.active
            or self.output_pending
            or not self.used
            or self.chunks != 1
            or self.header_backend not in ("seed", "direct")
            or self.closed
        ):
            raise RuntimeError("Header diagnostics require a completed single-chunk forward.")
        buffers = self.buffers[0]
        g = self.geometry
        torch.cuda.synchronize(self.device)
        # Independent reference for every slot and probability bit, not just local experts.
        gathered = torch.empty(
            (self.ranks, self.source_tokens, g.topk), device=self.device, dtype=torch.int64
        )
        dist.all_gather_into_tensor(
            gathered.flatten(0, 1), buffers["header_send"], group=self.ep_group
        )
        expected = (
            gathered.view(self.ranks, g.groups, g.virtual_ep_size, g.tokens_per_split, g.topk)[
                :, self.group_id
            ]
            .transpose(0, 1)
            .contiguous()
            .view_as(self.headers)
        )
        if not torch.equal(expected, self.headers):
            raise RuntimeError("Real compact headers differ from source order.")
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        sync = torch.zeros(1, device=self.device)
        results = []
        try:
            self.header_probe = events
            for mode in ("in_block", "isolated", "delayed_rank0"):
                for iteration in range(rounds + 1):
                    if mode == "in_block":
                        dist.barrier(group=self.ep_group)
                        forward()
                    else:
                        # The stream-ordered rendezvous and injected delay are
                        # outside the transport window. Only rank 0 starts late.
                        with torch.cuda.stream(self.header_stream):
                            dist.all_reduce(sync, group=self.ep_group)
                            if mode == "delayed_rank0" and self.rank == 0:
                                kernels.delay_header_sender[(1,)](500000, num_warps=1)
                            events[0].record()
                            self._submit("header", 0, buffers)
                            events[2].record()
                            if self.header_backend == "direct":
                                kernels.release_group_headers[(1,)](
                                    buffers["flags"], self.ranks, num_warps=2
                                )
                    torch.cuda.synchronize(self.device)
                    if not torch.equal(expected, self.headers):
                        raise RuntimeError("Header round-trip corruption during " + mode)
                    if iteration:
                        begin, split, end = events
                        row = dict(mode=mode, iteration=iteration, total_ms=begin.elapsed_time(end))
                        if "header" not in self.comm_graphs:
                            row.update(
                                first_ms=begin.elapsed_time(split),
                                second_ms=split.elapsed_time(end),
                            )
                        results.append(row)
        finally:
            self.header_probe = None
        return dict(
            backend=self.header_backend,
            graph="header" in self.comm_graphs,
            delay_ns=500000,
            samples=results,
        )

    def wait_chunk(self, index):
        if not self.active or not self.metadata_started or not 0 <= index < self.chunks:
            raise RuntimeError("A group chunk requires current payload and metadata submissions.")
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.payload_ready[index])
        stream.wait_event(self.header_ready[index])
        return self.buffers[index]

    def wait_headers(self):
        if not self.active or not self.metadata_started:
            raise RuntimeError("Current group metadata has not been submitted.")
        stream = torch.cuda.current_stream(self.device)
        for event in self.header_ready:
            stream.wait_event(event)

    def wait_payload(self, index):
        if not self.active or not 0 <= index < self.chunks:
            raise RuntimeError("Invalid current activation chunk.")
        torch.cuda.current_stream(self.device).wait_event(self.payload_ready[index])

    def submit_output(self, index, partial):
        if (
            not self.active
            or not 0 <= index < len(self.return_submitted)
            or self.return_submitted[index]
        ):
            raise RuntimeError("Each current group chunk must be returned exactly once.")
        if (
            partial.shape != (self.geometry.group_tokens // self.return_parts, self.hidden_size)
            or partial.dtype != torch.bfloat16
            or partial.device != self.device
            or not partial.is_contiguous()
        ):
            raise ValueError("Expected complete token-ordered BF16 local partials.")
        self.return_submitted[index] = True
        self.compute_ready[index].record()
        if self.return_parts > 1:
            n = self.geometry.source_chunk_tokens // self.return_parts
            buffers = self.buffers[0]
            reduced = buffers["reduced"].narrow(0, index * n, n)
            returned = buffers["returned"].narrow(0, index * n, n)
            partial.record_stream(self.rs_stream)
            with torch.cuda.stream(self.rs_stream):
                self.rs_stream.wait_event(self.compute_ready[index])
                self.reduce_output(reduced, partial)
                self.rs_ready[index].record()
            with torch.cuda.stream(self.return_stream):
                self.return_stream.wait_event(self.rs_ready[index])
                self.return_output(index, returned, reduced)
                self.output_ready[index].record()
            return
        buffers = self.buffers[index]
        partial.record_stream(self.return_stream)
        with torch.cuda.stream(self.return_stream):
            self.return_stream.wait_event(self.compute_ready[index])
            self._submit("return", index, buffers, partial)
            self.output_ready[index].record()

    def join(self):
        if not self.active or not all(self.return_submitted):
            raise RuntimeError("Cannot release group buffers before every chunk is returned.")
        stream = torch.cuda.current_stream(self.device)
        for event in self.output_ready:
            stream.wait_event(event)
        self.active, self.output_pending = False, True
        return self.output.view(self.input_shape)

    def release_output(self):
        """Fence output consumers before allowing another buffer producer."""
        if self.active or not self.output_pending:
            raise RuntimeError("Release exactly one fully joined group output.")
        if self.header_backend == "direct":
            for buffers in self.buffers:
                kernels.release_group_headers[(1,)](buffers["flags"], self.ranks, num_warps=2)
        self.done.record()
        self.output_pending, self.used = False, True

    def close(self):
        if self.active or self.output_pending:
            raise RuntimeError("Group buffer consumers are still outstanding.")
        if self.closed:
            return
        for stream in [
            self.activation_stream,
            self.header_stream,
            self.rs_stream,
            self.return_stream,
        ]:
            stream.synchronize()
        if self.header_backend == "direct" and self.used:
            self.done.synchronize()
        self.comm_graphs.clear()
        self.graph_partial = None
        for comm in reversed(self.header_comms):
            comm.close()
        for group in reversed(self.owned_groups):
            dist.destroy_process_group(group)
        self.closed = True
