# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Checked CUDA graph segments for explicit frozen VEP block replay."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


class FrozenGraphSegment:
    """A fixed-signature graph with fresh input copies on every replay.

    Call after eager warmup on all participating ranks. Outputs alias graph-owned
    buffers and are valid until the next call. Input values may change; layouts,
    devices, dtypes and non-tensor arguments may not.
    """

    def __init__(
        self,
        function,
        *,
        before_capture=None,
        borrowed_inputs=(),
        rng_generators=(),
        execution_context=None,
    ):
        self.function = function
        self.before_capture = before_capture
        # Retain the context owner, not just its stream handle. Kernel node
        # resources are fixed at capture; replaying on a new stream is not an
        # SM limit. The default preserves ordinary primary-context capture.
        self.execution_context = execution_context
        # Explicit read-only graph-to-graph binding. The producer must keep
        # these buffers alive and at fixed addresses until all consumers finish.
        self.borrowed_inputs = frozenset(borrowed_inputs)
        self.rng_generators = tuple(rng_generators)
        if any(
            not isinstance(g, torch.Generator) or g.device.type != 'cuda'
            for g in self.rng_generators
        ):
            raise ValueError('Frozen graph RNG states must be explicit CUDA generators.')
        self.graph = None
        self.captures = 0
        self.replays = 0

    @staticmethod
    def _signature(value):
        if torch.is_tensor(value):
            if not value.is_cuda or value.requires_grad:
                raise ValueError("Frozen graph inputs must be detached CUDA tensors.")
            return ("tensor", value.shape, value.stride(), value.dtype, value.device)
        if value is None or isinstance(value, (int, float, str, bool)):
            return (type(value), value)
        raise TypeError(f"Unsupported frozen graph input: {type(value)}")

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen graph segments require torch.no_grad().")
        flat, spec = tree_flatten((args, kwargs))
        signatures = [self._signature(v) for v in flat]
        if self.graph is None:
            if self.before_capture is not None:
                self.before_capture()
            torch.cuda.synchronize()
            self.spec, self.signatures = spec, signatures
            if any(
                i < 0 or i >= len(flat) or not torch.is_tensor(flat[i])
                for i in self.borrowed_inputs
            ):
                raise ValueError("Borrowed graph inputs must name flattened tensor positions.")
            self.static_flat = [
                (
                    (
                        value.detach()
                        if i in self.borrowed_inputs
                        else value.detach().clone(memory_format=torch.preserve_format)
                    )
                    if torch.is_tensor(value)
                    else value
                )
                for i, value in enumerate(flat)
            ]
            self.static = tree_unflatten(self.static_flat, spec)
            self.borrowed_pointers = {i: flat[i].data_ptr() for i in self.borrowed_inputs}
            self.graph = torch.cuda.CUDAGraph()
            try:
                # External tracker states must be registered before a captured
                # attention RNG fork. The caller retains their live identities;
                # replay advances them normally, without reseeding or skipping RNG.
                for generator in self.rng_generators:
                    if generator.device != torch.device('cuda', torch.cuda.current_device()):
                        raise ValueError('Frozen graph RNG generator belongs to another device.')
                    self.graph.register_generator_state(generator)
                # Capture on this invocation's device, not PyTorch's process-global
                # default capture stream, which may belong to another device.
                capture_stream = (
                    self.execution_context.stream
                    if self.execution_context is not None
                    else torch.cuda.Stream()
                )
                if capture_stream.device != torch.device('cuda', torch.cuda.current_device()):
                    raise ValueError('Frozen graph execution stream belongs to another device.')
                with torch.cuda.graph(self.graph, stream=capture_stream):
                    self.outputs = self.function(*self.static[0], **self.static[1])
            except BaseException:
                self.graph = None
                raise
            self.captures += 1
        elif spec != self.spec or signatures != self.signatures:
            raise ValueError("Frozen graph signature changed; build and warm a new segment.")
        for i, (source, destination) in enumerate(zip(flat, self.static_flat)):
            if i in self.borrowed_inputs:
                if source.data_ptr() != self.borrowed_pointers[i]:
                    raise RuntimeError("Borrowed graph input storage changed; rebuild the segment.")
                continue
            if torch.is_tensor(source):
                destination.copy_(source)
        self.graph.replay()
        self.replays += 1
        return self.outputs

    def stats(self):
        return dict(captures=self.captures, replays=self.replays)
