# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math

import pytest

from vllm_ascend.patch.muse_glimmer_video import VideoLayout, video_profile_layout


def _encode(timestamp, *, add_special_tokens):
    assert not add_special_tokens
    assert timestamp.startswith("Time: ") and timestamp.endswith("s")
    return [0] * 7


def _layout(budget, **overrides):
    defaults = dict(
        frame_limit=600, temporal_patch_size=2, max_frame_tokens=256, pixel_stride=28, fps=2, encode=_encode
    )
    return video_profile_layout(budget=budget, **{**defaults, **overrides})


def test_profile_includes_timestamps_and_delimiters():
    # With the released tokenizer 32 full groups expand to 8449 tokens.
    assert _layout(8192) == VideoLayout(62, 448, 448)


@pytest.mark.parametrize("budget", [10, 128, 264, 265, 500, 513, 2047, 2048, 2049, 8192, 32768, 131072])
def test_maximum_fitting_visual_tokens(budget):
    frames, height, width = _layout(budget)
    groups = frames // 2
    assert frames % 2 == height % 28 == width % 28 == 0
    area = (height // 28) * (width // 28)
    assert 1 <= area <= 256
    assert 1 + groups * (area + 8) <= budget
    assert groups * area == max(n * min(256, (budget - 1) // n - 8) for n in range(1, 301))


def test_variable_timestamp_cost_and_odd_frame_limit():
    timestamps = []

    def encode(text, *, add_special_tokens):
        timestamps.append(text)
        return [0] * len(timestamps)

    layout = _layout(20, frame_limit=3, max_frame_tokens=6, fps=4, encode=encode)
    assert timestamps == ["Time: 0.0s", "Time: 0.5s"]
    assert layout == VideoLayout(3, 56, 84)


@pytest.mark.parametrize("options", [{"fps": 0}, {"fps": math.nan}, {"frame_limit": 0}, {"temporal_patch_size": 0}])
def test_invalid_processor(options):
    with pytest.raises(ValueError):
        _layout(8192, **options)


def test_too_small_for_one_group():
    with pytest.raises(ValueError, match="cannot fit"):
        _layout(9)
