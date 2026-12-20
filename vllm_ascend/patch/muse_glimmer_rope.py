# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""FP32 decoder RoPE for Muse Glimmer and its DFlash-2 assistant."""

import torch
from torch import nn


class MuseGlimmerRotaryEmbedding(nn.Module):
    """Rotate half-split checkpoint rows with the precision of ExecuTorch's decoder."""

    def __init__(self, original: nn.Module, head_size: int, theta: float):
        super().__init__()
        self.head_size = head_size
        self.is_neox_style = True
        self.theta = theta
        self.original = original
        self.register_buffer("inv_freq", self._frequencies(), persistent=False)

    def _frequencies(self) -> torch.Tensor:
        exponent = torch.arange(0, self.head_size, 2, dtype=torch.float32) / self.head_size
        return 1.0 / (self.theta**exponent)

    def _apply(self, fn, recurse=True):
        # A model-wide dtype cast must never quantize the frequencies before
        # multiplication by long positions. Rebuild only during model setup.
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = self._frequencies().to(device=self.inv_freq.device)
        return self

    @property
    def cos_sin_cache(self) -> torch.Tensor:
        # v0.35's DFlash buffer builder retains this alias. The Ascend context
        # writer calls forward with key=None, bypassing this low-precision table.
        return self.original.cos_sin_cache

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        left, right = x.unflatten(-1, (-1, self.head_size)).float().chunk(2, dim=-1)
        rotated = torch.cat((left * cos - right * sin, left * sin + right * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        phase = positions.float().reshape(-1, 1, 1) * self.inv_freq
        cos, sin = phase.cos(), phase.sin()
        return self._rotate(query, cos, sin), None if key is None else self._rotate(key, cos, sin)


def install_glimmer_rope(model: nn.Module, config) -> None:
    """Share one frequency vector per decoder, leaving NoPE and vision layers alone."""
    params = config.rope_parameters
    if (
        params.get("rope_type", "default") != "default"
        or params.get("partial_rotary_factor", 1.0) != 1.0
        or not getattr(config, "is_neox_style", True)
    ):
        return
    rope = None
    for layer in model.layers:
        attention = getattr(layer, "self_attn", None)
        original = getattr(attention, "rotary_emb", None)
        if original is None or isinstance(original, MuseGlimmerRotaryEmbedding):
            continue
        if rope is None:
            rope = MuseGlimmerRotaryEmbedding(original, config.head_dim, params["rope_theta"])
        attention.rotary_emb = rope
