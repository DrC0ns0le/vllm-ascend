# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Compact CPU SDPA reference for the Muse Glimmer BF16 simulator.

ExecuTorch passes a masked ring to CPU FlashAttention. Preserve the boundaries
of its live tiles and skip fully masked tiles. This is a CPU diagnostic, not a
choice of tiling for Ascend FIA. Inputs contain live keys in chronological
order, before ring wrap, and a boolean mask with True for visible tokens.
"""

import torch
from torch.nn import functional as F

_KV_TILE = 512
_TARGET_ALIGNMENT = 16


def compact_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor,
    draft_width: int = 0,
    window: int = 2048,
    scale: float | None = None,
    enable_gqa: bool = True,
) -> torch.Tensor:
    """Preserve the draft anchor's ring offset and the target's vector tail."""
    if query.device.type != "cpu" or attn_mask.dtype != torch.bool:
        raise ValueError("Expected CPU attention with a boolean mask")
    live = key.size(-2) - draft_width
    if draft_width:
        if draft_width != query.size(-2) or not 0 <= live <= window:
            raise ValueError("Expected live context followed by one draft block")
        # A W-token window with W-token writes has 2W-1 ring slots.
        # Leave a separate tile for the anchor even with a short context.
        offset = (2 * window - 1) % _KV_TILE
        gap = (-live) % _KV_TILE + offset
    else:
        gap = (-live) % _TARGET_ALIGNMENT

    if gap:

        def insert_masked(x: torch.Tensor, dim: int) -> torch.Tensor:
            left, right = x.split((live, draft_width), dim=dim)
            shape = list(x.shape)
            shape[dim] = gap
            return torch.cat((left, x.new_zeros(shape), right), dim=dim)

        key = insert_masked(key, -2)
        value = insert_masked(value, -2)
        attn_mask = insert_masked(attn_mask, -1)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, scale=scale, enable_gqa=enable_gqa)
