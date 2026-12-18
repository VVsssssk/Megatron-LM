# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in, single-stream frozen forward for the EP64 DSv4 Flash benchmark."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.enums import Fp8Recipe
from megatron.core.transformer.moe.ops.virtual_ep_routing import map_virtual_ep_routes
from megatron.core.transformer.moe.virtual_ep_allgather_transport import VirtualEpAllGatherTransport
from megatron.core.transformer.moe.virtual_ep_graph import FrozenGraphSegment
from megatron.core.transformer.moe.virtual_ep_group_communication import VirtualEpGroupExchange
from megatron.core.transformer.moe.virtual_ep_hybrid_graph import FrozenHybridGraphSegment
from megatron.core.transformer.moe.virtual_ep_indexed_experts import IndexedMxfp8Workspace
from megatron.core.transformer.moe.virtual_ep_policy import fixed_virtual_ep_layout


class FrozenVirtualEP:
    """Install after native warmup. Call begin before attention, then after_attention.

    Only one forward may own the registered buffers. Keep model parameters and
    the current CUDA stream fixed until close. Outputs alias replay storage.
    """

    def __init__(
        self,
        moe,
        ep_group,
        size,
        *,
        launch='input',
        aligned_weights=True,
        header_backend='seed',
        source_tokens=4096,
        tune_indexed=True,
        source_mode="pack",
        return_parts=1,
        pool=None,
        row_capacity=None,
    ):
        c = moe.config
        if (
            moe.training
            or torch.is_grad_enabled()
            or any(p.requires_grad for p in moe.parameters())
            or not c.fp8
            or c.fp8_recipe not in ('mxfp8', Fp8Recipe.mxfp8)
            or c.moe_latent_size is not None
            or c.moe_shared_expert_overlap
            or c.moe_apply_probs_on_input
            or c.add_bias_linear
            or c.activation_func != F.silu
            or not c.gated_linear_unit
            or c.num_moe_experts != 256
            or c.moe_router_topk != 6
            or c.hidden_size != 4096
            or c.moe_ffn_hidden_size != 2048
            or ep_group is None
            or ep_group is not moe.ep_group
            or dist.get_world_size(ep_group) != 64
            or size not in (4, 8, 16)
            or c.tensor_model_parallel_size != 1
            or c.context_parallel_size != 1
            or launch not in ('input', 'post', 'pre')
            or getattr(moe.router, "_frozen_vep_compact", False)
            or isinstance(moe.forward, FrozenVirtualEP)
        ):
            raise ValueError(
                'Requires frozen DSv4 Flash EP64, native MXFP8 SwiGLU and fixed VEP4/8/16'
            )
        self.moe = moe
        self.original = moe.forward
        self.size = size
        self.launch = launch
        self.state = 'idle'
        self.ready = torch.cuda.Event()
        self.extra_returns = []
        self.transport = VirtualEpAllGatherTransport(
            ep_group, size, moe.experts, c, source_mode=source_mode, pool=pool
        )
        self.exchange = VirtualEpGroupExchange(
            ep_group,
            size,
            source_tokens=source_tokens,
            hidden_size=c.hidden_size,
            header_backend=header_backend,
            return_parts=return_parts,
        )
        layout = torch.tensor(fixed_virtual_ep_layout(256, 64, size), device=self.exchange.device)
        self.layout = layout
        self.lookup = torch.full((256, 64), -1, dtype=torch.long, device=layout.device)
        self.lookup.scatter_(
            0, layout.T, torch.arange(layout.numel(), device=layout.device).view_as(layout).T
        )
        local = torch.full((256,), -1, device=layout.device, dtype=torch.int32)
        local.scatter_(
            0,
            layout[self.transport.rank],
            torch.arange(layout.size(1), device=layout.device, dtype=torch.int32),
        )
        self.workspace = IndexedMxfp8Workspace(
            self.transport.weights,
            self.exchange.geometry,
            self.exchange.activation,
            self.exchange.headers,
            local,
            activation_dtype='mxfp8',
            block_m=128,
            pool=pool,
            row_capacity=row_capacity,
            cta_waves=2,
            input_load='tma_gather',
            fc1_block_n=128,
            aligned_weights=aligned_weights,
            tune_indexed=tune_indexed
            and size in (4, 8)
            and aligned_weights
            and source_tokens == 4096,
        )
        if self.workspace.tune_indexed and not self.transport.weights.glu_interleave:
            self.workspace.bind_weight_descriptors(self.transport)
        self.router = FrozenHybridGraphSegment(self._route)
        self.compute = FrozenGraphSegment(self.workspace.execute)
        self.shared = (
            FrozenGraphSegment(moe.shared_experts_compute, borrowed_inputs=(0,))
            if moe.shared_experts is not None
            else None
        )
        self.final = FrozenGraphSegment(torch.add, borrowed_inputs=(0, 1)) if self.shared else None
        moe.router._frozen_vep_compact = True
        moe.forward = self

    def begin(self):
        if (
            self.state != 'idle'
            or torch.is_grad_enabled()
            or self.moe.training
            or torch.cuda.current_stream(self.transport.device) != self.transport.stream
        ):
            raise RuntimeError('Expected idle frozen VEP on its owner stream')
        self.ready.record()
        self.state = 'attention'
        if self.launch == 'pre':
            self.transport.prefetch(self.ready)

    def after_attention(self):
        if self.state != 'attention':
            raise RuntimeError('No matching VEP attention')
        if self.launch == 'post':
            self.transport.prefetch(self.ready)
        self.state = 'input'

    def _route(self, hidden, padding_mask, input_ids, packed_seq_params):
        probs, routes = self.moe.route(
            hidden, padding_mask, input_ids, packed_seq_params=packed_seq_params
        )
        if routes.dtype != torch.int64 or probs.shape != routes.shape or routes.size(1) != 6:
            raise RuntimeError("VEP requires ordered compact top-k IDs and probabilities")
        if padding_mask is not None:
            mask = padding_mask.transpose(0, 1).reshape(-1, 1).bool()
            probs = probs.masked_fill(mask, 0)
            routes = routes.masked_fill(mask, False if routes.dtype == torch.bool else -1)
        physical, weights = map_virtual_ep_routes(
            probs.contiguous(),
            routes.contiguous(),
            self.lookup,
            virtual_ep_size=self.size,
            topk=6,
            physical_width=self.layout.numel(),
        )
        return probs, routes, physical, weights

    def __call__(
        self,
        hidden_states,
        intermediate_tensors=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
        replay_topk_idx=None,
    ):
        if (
            self.state != 'input'
            or self.moe.training
            or torch.is_grad_enabled()
            or intermediate_tensors is not None
            or replay_topk_idx is not None
        ):
            raise RuntimeError('Expected a complete frozen VEP forward')
        self.state = 'consuming'
        if self.launch == 'input':
            self.transport.prefetch(self.ready)
        self.exchange.start(hidden_states)
        if self.router.graph is None:
            self._route(hidden_states, padding_mask, input_ids, packed_seq_params)
        self.last_routes = self.router(hidden_states, padding_mask, input_ids, packed_seq_params)
        self.exchange.start_headers(*self.last_routes[:2])
        self.transport.wait()
        shared = None
        if self.shared:
            if self.shared.graph is None:
                self.moe.shared_experts_compute(hidden_states)
            shared = self.shared(hidden_states)
        self.exchange.wait_chunk(0)
        if self.compute.graph is None:
            self.workspace.execute()
            self.workspace.validate_compiled()
            torch.cuda.synchronize()
        self.exchange.submit_output(0, self.compute())
        for part, reduce_output in enumerate(self.extra_returns, 1):
            self.exchange.submit_output(part, reduce_output())
        self.transport.release()
        output = self.exchange.join()
        if self.final:
            output = self.final(output, shared)
        self.exchange.release_output()
        self.state = 'idle'
        return output, None

    def close(self):
        if self.transport.pool is not None and self.transport.pool.owner is not None:
            raise RuntimeError("Finish the active pooled forward before closing")
        if self.state != 'idle' or self.moe.forward is not self:
            raise RuntimeError('Cannot release an active or detached VEP owner')
        torch.cuda.synchronize()
        del self.moe.router._frozen_vep_compact
        self.moe.forward = self.original
        self.exchange.close()
        self.transport.close()
        self.state = 'closed'
