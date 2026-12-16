# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pure fixed-layout reference for virtual expert-parallel token striping."""


def fixed_virtual_ep_layout(experts, ranks, virtual_ep_size):
    for name, value in (
        ("experts", experts),
        ("ranks", ranks),
        ("virtual_ep_size", virtual_ep_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if experts % ranks or ranks % virtual_ep_size or virtual_ep_size >= ranks:
        raise ValueError("Virtual EP must be a proper divisor of physical EP and experts.")
    homes = experts // ranks
    width = experts // virtual_ep_size
    layout = []
    for rank in range(ranks):
        row = list(range(rank * homes, (rank + 1) * homes))
        row.extend(
            e
            for e in range(experts)
            if (e // homes) % virtual_ep_size == rank % virtual_ep_size
            and (e // homes) // virtual_ep_size != rank // virtual_ep_size
        )
        if len(row) != width or len(set(row)) != width:
            raise RuntimeError("Fixed virtual-EP layout has invalid rank capacity.")
        layout.append(tuple(row))
    for group in range(ranks // virtual_ep_size):
        group_rows = layout[group * virtual_ep_size : (group + 1) * virtual_ep_size]
        if sorted(e for row in group_rows for e in row) != list(range(experts)):
            raise RuntimeError("Every virtual group must cover all logical experts once.")
    return tuple(layout)


def virtual_ep_target(token_index, logical_expert, *, experts, ranks, virtual_ep_size):
    """CPU oracle returning the physical rank for one unchanged logical call."""
    if not 0 <= logical_expert < experts or token_index < 0:
        raise ValueError("Invalid logical call.")
    if experts % ranks or ranks % virtual_ep_size:
        raise ValueError("Invalid virtual-EP topology.")
    group = token_index % (ranks // virtual_ep_size)
    return group * virtual_ep_size + (logical_expert // (experts // ranks)) % virtual_ep_size


def gathered_weight_rows(layout, virtual_ep_size, homes, home_bytes, offset, elements, width):
    """Translate local expert slots, including home slots, to AllGather arena rows."""
    if min(virtual_ep_size, homes, home_bytes, elements, width) <= 0:
        raise ValueError("Expected positive arena dimensions.")
    if offset < 0 or offset + homes * elements > home_bytes:
        raise ValueError("Projection exceeds the packed home slice.")
    if any(x % width for x in (home_bytes, offset, elements)):
        raise ValueError("AllGather projection must start and end on row boundaries.")
    if len(layout) % homes or len(set(layout)) != len(layout) or not layout:
        raise ValueError("Invalid team layout.")
    rows = []
    for expert in layout:
        owner, slot = divmod(expert, homes)
        team_index, position = divmod(owner, virtual_ep_size)
        if (
            not 0 <= team_index < len(layout) // homes
            or position != layout[0] // homes % virtual_ep_size
        ):
            raise ValueError("Expert is outside this AllGather team.")
        rows.append((team_index * home_bytes + offset + slot * elements) // width)
    return tuple(rows)
