# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pure token-order and dropless-capacity contracts for fixed-group execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VirtualEpGroupGeometry:
    ranks: int
    virtual_ep_size: int
    source_chunk_tokens: int
    experts: int = 256
    topk: int = 6

    def __post_init__(self):
        fields = (
            self.ranks,
            self.virtual_ep_size,
            self.source_chunk_tokens,
            self.experts,
            self.topk,
        )
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in fields):
            raise ValueError("Group geometry values must be positive integers.")
        if (
            self.ranks % self.virtual_ep_size
            or self.virtual_ep_size >= self.ranks
            or self.experts % self.ranks
            or self.source_chunk_tokens % self.ranks
            or self.topk > self.experts
        ):
            raise ValueError("Incompatible VEP topology, equal splits or expert count.")

    @property
    def groups(self):
        return self.ranks // self.virtual_ep_size

    @property
    def tokens_per_split(self):
        return self.source_chunk_tokens // self.ranks

    @property
    def group_tokens(self):
        return self.virtual_ep_size * self.source_chunk_tokens

    @property
    def local_experts(self):
        return self.experts // self.virtual_ep_size

    def seed_for_token(self, token):
        if not 0 <= token < self.source_chunk_tokens:
            raise ValueError("Token lies outside the source chunk.")
        group = token % self.groups
        local = (token // self.groups) % self.virtual_ep_size
        return group * self.virtual_ep_size + local

    def source_send_permutation(self):
        """Destination-major equal-split order for source-to-seed exchange."""
        return tuple(
            repeat * self.ranks + local * self.groups + group
            for group in range(self.groups)
            for local in range(self.virtual_ep_size)
            for repeat in range(self.tokens_per_split)
        )

    def group_row_source(self, group, row):
        """Decode group-AllGather order [seed-local, source-rank, repeat]."""
        if not 0 <= group < self.groups or not 0 <= row < self.group_tokens:
            raise ValueError("Group row lies outside the fixed receive arena.")
        local, remainder = divmod(row, self.source_chunk_tokens)
        source, repeat = divmod(remainder, self.tokens_per_split)
        token = repeat * self.ranks + local * self.groups + group
        return source, token

    def source_return_row(self, token):
        """Row of inverse all-to-all output that restores source token order."""
        return self.seed_for_token(token) * self.tokens_per_split + token // self.ranks

    def expert_row_capacity(self, alignment):
        if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0:
            raise ValueError("Expert row alignment must be a positive integer.")
        # At most topk calls per token, plus at most alignment-1 tail rows per
        # local expert. This is a dropless bound, not a predicted load budget.
        upper = self.topk * self.group_tokens + self.local_experts * (alignment - 1)
        return ((upper + alignment - 1) // alignment) * alignment
