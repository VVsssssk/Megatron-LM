# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Explicit frozen hybrid graphs with checked immutable packed-sequence metadata.

The generic FrozenGraphSegment contract remains tensor/scalar-only. This adapter
reconstructs dataclasses from tensor leaves and checked immutable constants;
process groups are explicit caller-owned identities, never serialized stand-ins.
"""

import copy
import dataclasses

import torch
import torch.distributed as dist

from megatron.core.transformer.moe.virtual_ep_graph import FrozenGraphSegment


class FrozenHybridGraphSegment:
    """Capture a genuine hybrid callable without hiding dynamic tensor inputs.

    Every dataclass tensor field is a graph input. Constants (including the live
    explicit CP group) must match at replay. No arbitrary objects are accepted.
    Eager warmup must precede construction/capture, including mHC autotuning.
    """

    def __init__(self, function, *, rng_generators=(), borrowed_tensor_tail=0):
        if (
            isinstance(borrowed_tensor_tail, bool)
            or not isinstance(borrowed_tensor_tail, int)
            or borrowed_tensor_tail < 0
        ):
            raise ValueError("Borrowed tensor suffix must be a nonnegative integer.")
        self.borrowed_tensor_tail = borrowed_tensor_tail
        self.function = function
        owner = getattr(function, '__self__', None)
        self.owner = owner if isinstance(owner, torch.nn.Module) else None
        self.template = None
        self.prototypes = []
        self.segment = FrozenGraphSegment(self._run, rng_generators=rng_generators)

    def _encode(self, value, tensors, prototypes):
        if torch.is_tensor(value):
            index = len(tensors)
            tensors.append(value)
            return ('tensor', index)
        if value is None or isinstance(value, (int, float, str, bool)):
            return ('constant', type(value), value)
        if isinstance(value, dist.ProcessGroup):
            return ('group', value, value.size(), value.rank())
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = tuple(
                (f.name, self._encode(getattr(value, f.name), tensors, prototypes))
                for f in dataclasses.fields(value)
            )
            index = len(prototypes)
            prototypes.append(value)
            return ('dataclass', type(value), index, fields)
        if isinstance(value, dict):
            if any(not isinstance(k, str) for k in value):
                raise TypeError('Frozen hybrid keyword/metadata keys must be strings.')
            return (
                'dict',
                tuple((k, self._encode(v, tensors, prototypes)) for k, v in value.items()),
            )
        if isinstance(value, (tuple, list)):
            return (
                'tuple' if isinstance(value, tuple) else 'list',
                tuple(self._encode(v, tensors, prototypes) for v in value),
            )
        raise TypeError(f'Unsupported frozen hybrid metadata: {type(value)}')

    @classmethod
    def _decode(cls, template, tensors, prototypes):
        kind, *rest = template
        if kind == 'tensor':
            return tensors[rest[0]]
        if kind == 'constant':
            return rest[1]
        if kind == 'group':
            return rest[0]
        if kind == 'dataclass':
            # The caller supplied an already initialized, validated dataclass.
            # A graph input snapshot must preserve ALL caller tensor fields,
            # including derived seq_idx, rather than rerun __post_init__ and
            # overwrite them with host allocations or stale derived tensors.
            # Shallow-copy the validated metadata, then bind graph-owned tensor
            # leaves just as pytree unflatten binds a registered container.
            result = copy.copy(prototypes[rest[1]])
            for name, field in rest[2]:
                setattr(result, name, cls._decode(field, tensors, prototypes))
            return result
        if kind == 'dict':
            return {k: cls._decode(v, tensors, prototypes) for k, v in rest[0]}
        values = [cls._decode(v, tensors, prototypes) for v in rest[0]]
        return tuple(values) if kind == 'tuple' else values

    def _run(self, *tensors):
        args, kwargs = self._decode(self.template, tensors, self.prototypes)
        return self.function(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        if self.owner is not None and (
            self.owner.training or any(p.requires_grad for p in self.owner.parameters())
        ):
            raise ValueError('Frozen hybrid graphs require eval and detached parameters.')
        tensors = []
        prototypes = []
        template = self._encode((args, kwargs), tensors, prototypes)
        if self.template is None:
            self.template = template
            self.prototypes = prototypes
        elif template != self.template:
            raise ValueError('Frozen hybrid metadata changed; build a new graph owner.')
        if self.segment.graph is None and self.borrowed_tensor_tail:
            if self.borrowed_tensor_tail > len(tensors):
                raise ValueError("Borrowed tensor suffix exceeds the graph tensor inputs.")
            self.segment.borrowed_inputs = frozenset(
                range(len(tensors) - self.borrowed_tensor_tail, len(tensors))
            )
        return self.segment(*tensors)

    @property
    def graph(self):
        return self.segment.graph

    @property
    def captures(self):
        return self.segment.captures

    @property
    def replays(self):
        return self.segment.replays

    def stats(self):
        return self.segment.stats()

    def close(self):
        torch.cuda.synchronize()
        if self.segment.graph is not None:
            self.segment.graph.reset()
            self.segment.graph = None
        for name in ('outputs', 'static', 'static_flat'):
            if hasattr(self.segment, name):
                delattr(self.segment, name)
