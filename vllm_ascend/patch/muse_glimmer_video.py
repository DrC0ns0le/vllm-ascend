# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Host-side sizing for Muse Glimmer video profiling."""

import math
from collections.abc import Callable
from typing import NamedTuple


class VideoLayout(NamedTuple):
    frames: int
    height: int
    width: int


def video_profile_layout(
    *,
    budget: int,
    frame_limit: int,
    temporal_patch_size: int,
    max_frame_tokens: int,
    pixel_stride: int,
    fps: float,
    encode: Callable[..., list[int]],
) -> VideoLayout:
    """Maximize visual tokens while fitting the complete v0.35 video replacement."""
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("Muse Glimmer video fps must be finite and positive")
    if min(frame_limit, temporal_patch_size, max_frame_tokens, pixel_stride) <= 0:
        raise ValueError("Muse Glimmer video dimensions and frame limits must be positive")

    # The first token opens the video. Each temporal group ends with a frame
    # separator or the closing token. The final partial group is padded by HF.
    remaining = budget - 1
    best_tokens = 0
    best = None
    for start in range(0, frame_limit, temporal_patch_size):
        groups = start // temporal_patch_size + 1
        timestamp = f"Time: {start / fps:.1f}s"
        remaining -= len(encode(timestamp, add_special_tokens=False)) + 1
        tokens = min(max_frame_tokens, remaining // groups)
        if tokens < 1 or remaining <= best_tokens:
            break
        if groups * tokens > best_tokens:
            best_tokens = groups * tokens
            best = (min(frame_limit, groups * temporal_patch_size), tokens)

    if best is None:
        raise ValueError(f"Muse Glimmer video cannot fit a temporal group in {budget} tokens")

    frames, tokens = best
    # Use the closest factor pair so non-square budgets retain all patches.
    height = math.isqrt(tokens)
    while tokens % height:
        height -= 1
    return VideoLayout(frames, height * pixel_stride, tokens // height * pixel_stride)
