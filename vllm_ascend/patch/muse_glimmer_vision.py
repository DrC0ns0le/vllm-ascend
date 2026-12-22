# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Muse Glimmer 1.5 BF16 vision operations for the vLLM 0.35 encoder."""

import math
from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image
from transformers.models.muse_glimmer.video_processing_muse_glimmer import smart_resize

# One full-resolution 4096-token image at a 2x2 spatial merge.
MAX_PATCHES_PER_CHUNK = 16384


def video_pool_factor(vision_config) -> int:
    ratio = getattr(vision_config, "video_compression_ratio", 1)
    if ratio == 1:
        return 1
    if ratio != 4 or vision_config.merge_size != 2:
        raise ValueError("Muse Glimmer 1.5 requires 4:1 video compression and a 2x2 spatial merge")
    return 2


def prepare_video(item, *, fps: float, temporal: int, frame_limit: int):
    """Preserve source timestamps and sample only when the loader requests it."""
    frames, metadata = item if isinstance(item, tuple) and isinstance(item[1], Mapping) else (item, {})
    count = len(frames)
    if not count or not math.isfinite(fps) or fps <= 0 or temporal <= 0 or frame_limit <= 0:
        raise ValueError("Invalid Muse Glimmer video length, frame rate or temporal patch size")
    source_fps = float(metadata.get("fps") or 0)
    indices = metadata.get("frames_indices")
    if indices is None or len(indices) != count:
        indices = range(count) if metadata.get("do_sample_frames") else None
    if metadata.get("do_sample_frames") and source_fps > 0 and count > temporal:
        n = min(frame_limit, count, int(count * fps / source_fps))
        n = min(count, frame_limit, max(temporal, n // temporal * temporal))
        # Match the float64 interpolation used by the 1.5 vLLM and SGLang
        # processors. NumPy can truncate an integral position one frame early.
        selected = torch.linspace(0, count - 1, n, dtype=torch.float64, device="cpu").long().tolist()
        if isinstance(frames, (np.ndarray, torch.Tensor)):
            frames = frames[selected]
        else:
            frames = [frames[i] for i in selected]
        indices = [indices[i] for i in selected]
    # The HF patchifier repeats the last frame for incomplete groups.
    times = [
        float(indices[i]) / source_fps if indices is not None and source_fps > 0 else i / fps
        for i in range(0, len(frames), temporal)
    ]
    return frames, times


def resize_video_rgb(frames, stride: int, max_tokens: int):
    """Use the merged vLLM 1.5 Pillow Lanczos path for decoded CPU RGB bytes."""
    if isinstance(frames, torch.Tensor):
        if frames.device.type != "cpu" or frames.dtype != torch.uint8:
            return frames
        pixels = frames.numpy()
    elif isinstance(frames, np.ndarray):
        pixels = frames
    elif isinstance(frames, (tuple, list)) and isinstance(frames[0], Image.Image):
        pixels = np.stack([np.asarray(frame) for frame in frames])
    else:
        return frames
    if pixels.ndim != 4 or pixels.dtype != np.uint8:
        return frames
    if pixels.shape[1] == 3 and pixels.shape[-1] not in (1, 3, 4):
        pixels = pixels.transpose(0, 2, 3, 1)
    if pixels.shape[-1] != 3:
        return frames
    height, width = pixels.shape[1:3]
    h, w = smart_resize(height, width, stride, max_tokens)
    if (height, width) == (h, w):
        return frames
    result = np.empty((len(pixels), h, w, 3), dtype=np.uint8)
    for i, frame in enumerate(pixels):
        result[i] = np.asarray(Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS))
    return result


def pool_shuffled_video(features: torch.Tensor, groups: int, height: int, width: int) -> torch.Tensor:
    """Average the 2x2 patch lanes already packed by vLLM, then merge again."""
    # Upstream packs channels before the four patch lanes. Each packed row
    # therefore contains exactly one spatial pooling cell, even across windows.
    channels = features.shape[-1] // 4
    pooled = features.reshape(groups, height // 4, 2, width // 4, 2, channels, 4).float().mean(-1)
    return pooled.to(features.dtype).permute(0, 1, 3, 5, 2, 4).reshape(-1, channels * 4)


def encode_video(model, pixels: torch.Tensor, grid_thw: torch.Tensor) -> list[torch.Tensor]:
    """Bound encoder activations without splitting a temporal group across chunks."""
    if model.vision_encoder is None:
        raise ValueError("This Muse Glimmer checkpoint has no vision tower")
    offset = 0
    results = []
    for groups, height, width in grid_thw.tolist():
        if min(groups, height, width) <= 0 or height % 4 or width % 4:
            raise ValueError("Muse Glimmer 1.5 video grids must be positive with spatial dimensions divisible by 4")
        patches = height * width
        step = max(1, MAX_PATCHES_PER_CHUNK // patches)
        chunks = []
        for start in range(0, groups, step):
            size = min(step, groups - start)
            end = offset + size * patches
            layout = grid_thw.new_tensor([[size, height, width]])
            features = model.vision_encoder(pixels[offset:end], layout)
            pooled = pool_shuffled_video(features, size, height, width)
            projected = model.vision_projection(model.vision_adapter(pooled))
            chunks.append(model.perception_emb_norm(projected))
            offset = end
        results.append(torch.cat(chunks) if len(chunks) > 1 else chunks[0])
    if offset != pixels.shape[0]:
        raise ValueError("Muse Glimmer video grid does not match the number of patches")
    return results
