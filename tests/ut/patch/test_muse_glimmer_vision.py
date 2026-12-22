# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_ascend.patch import muse_glimmer_vision as vision


def _shuffle(x):
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 5, 2, 4).reshape(-1, c * 4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_video_matches_pool_before_shuffle(monkeypatch, dtype):
    monkeypatch.setattr(vision, "MAX_PATCHES_PER_CHUNK", 64)
    grids = torch.tensor([[5, 4, 8], [2, 8, 4]])
    pixels = torch.randn(224, 3, generator=torch.Generator().manual_seed(42)).to(dtype)
    calls = []

    def encoder(values, layout):
        calls.append(len(values))
        return _shuffle(values.reshape(*layout[0].tolist(), 3))

    identity = torch.nn.Identity()
    model = SimpleNamespace(
        vision_encoder=encoder, vision_adapter=identity, vision_projection=identity, perception_emb_norm=identity
    )
    output = vision.encode_video(model, pixels, grids)
    assert calls == [64, 64, 32, 64]
    assert len(output) == 2
    for actual, video, grid in zip(output, pixels.split([160, 64]), grids):
        unmerged = video.reshape(*grid.tolist(), 3).permute(0, 3, 1, 2)
        pooled = torch.nn.functional.avg_pool2d(unmerged.float(), kernel_size=2).to(dtype)
        torch.testing.assert_close(actual, _shuffle(pooled.permute(0, 2, 3, 1)))


@pytest.mark.parametrize("channels_first", [False, True])
def test_resize_video_rgb_matches_pillow_lanczos(channels_first):
    frames = np.random.default_rng(15).integers(0, 256, (3, 129, 203, 3), dtype=np.uint8)
    source = torch.from_numpy(frames).permute(0, 3, 1, 2) if channels_first else frames
    actual = vision.resize_video_rgb(source, stride=56, max_tokens=256)
    expected = np.stack(
        [np.asarray(Image.fromarray(frame).resize((168, 112), Image.Resampling.LANCZOS)) for frame in frames]
    )
    np.testing.assert_array_equal(actual, expected)


def test_video_sampling_tracks_original_frame_numbers():
    frames = np.arange(20)
    result, timestamps = vision.prepare_video(
        (frames, {"fps": 10, "do_sample_frames": True}), fps=2, temporal=2, frame_limit=600
    )
    assert result.tolist() == [0, 6, 12, 19]
    assert timestamps == [0.0, 1.2]
    selected, timestamps = vision.prepare_video(
        (frames[:3], {"fps": 10, "frames_indices": [3, 8, 16]}), fps=2, temporal=2, frame_limit=600
    )
    assert len(selected) == 3
    assert timestamps == [0.3, 1.6]

    sampled, _ = vision.prepare_video(
        (np.arange(796), {"fps": 24, "do_sample_frames": True}), fps=2, temporal=2, frame_limit=600
    )
    assert len(sampled) == 66
    assert sampled[39] == 477


def test_video_shape_validation():
    with pytest.raises(ValueError, match="divisible"):
        vision.encode_video(SimpleNamespace(vision_encoder=object()), torch.empty(6, 3), torch.tensor([[1, 2, 3]]))
    with pytest.raises(ValueError, match="compression"):
        vision.video_pool_factor(SimpleNamespace(video_compression_ratio=3))
    assert vision.video_pool_factor(SimpleNamespace()) == 1
    with pytest.raises(ValueError, match="frame rate"):
        vision.prepare_video(np.arange(2), fps=0, temporal=2, frame_limit=600)
