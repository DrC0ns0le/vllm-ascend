# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.multimodal import VideoDummyOptions
from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerDummyInputsBuilder,
    MuseGlimmerMultiModalProcessor,
    MuseGlimmerProcessingInfo,
)

from vllm_ascend.patch.patch_muse_glimmer import (
    AscendMuseGlimmerDummyInputsBuilder,
    AscendMuseGlimmerForConditionalGeneration,
    AscendMuseGlimmerProcessingInfo,
    AscendMuseGlimmerProcessor,
    _ij_layout,
)


class _Info(AscendMuseGlimmerProcessingInfo):
    def get_hf_config(self):
        return SimpleNamespace(vision_config=SimpleNamespace(video_compression_ratio=4, merge_size=2))

    def get_hf_processor(self, **kwargs):
        return SimpleNamespace(
            image_processor=SimpleNamespace(max_image_tokens=4, patch_size=14, merge_size=2),
            video_processor=SimpleNamespace(
                max_video_frame_tokens=256, temporal_patch_size=2, fps=2, num_frames=600, patch_size=14, merge_size=2
            ),
        )

    def get_tokenizer(self):
        return SimpleNamespace(encode=lambda text, **kwargs: [0] * 7)


@pytest.mark.skipif(hasattr(MuseGlimmerProcessingInfo, "_get_video_groups"), reason="vLLM has native sizing")
def test_mixed_profile_preserves_images_and_splits_budget():
    info = _Info(None)
    builder = AscendMuseGlimmerDummyInputsBuilder(info)
    data = builder.get_dummy_mm_data(1026, {"image": 1, "video": 2}, {"video": VideoDummyOptions(num_frames=3)})
    assert data["image"][0].size == (56, 56)
    assert len(data["video"]) == 2
    frames, height, width, channels = data["video"][0].shape
    assert (frames, channels) == (3, 3)
    assert (height // 56) * (width // 56) == 246
    assert info.get_mm_max_tokens_per_item(510, {"video": 1}) == {"image": 4, "video": 492}


@pytest.mark.parametrize("native,counts", [(False, {"image": 1}), (True, {"video": 1})])
def test_delegate_to_upstream(native, counts):
    info = _Info(None)
    if native:
        info._get_video_groups = lambda: None
    builder = AscendMuseGlimmerDummyInputsBuilder(info)
    with patch.object(MuseGlimmerDummyInputsBuilder, "get_dummy_mm_data") as original:
        assert builder.get_dummy_mm_data(1024, counts, {}) is original.return_value
        original.assert_called_once_with(1024, counts, {})


@pytest.mark.parametrize("loader_frames,expected", [(0, 600), (601, 601), (-1, 1008)])
def test_profile_respects_loader_frames_and_temporal_padding(loader_frames, expected):
    config = SimpleNamespace(media_io_kwargs={"video": {"num_frames": loader_frames}})
    info = _Info(SimpleNamespace(get_mm_config=lambda: config))
    assert info.video_layout(131072).frames == expected
    assert info.video_layout(131072, frame_limit=3).frames == 3


@pytest.mark.parametrize("cap,expected", [(None, 8192), (256, 265), (257, 274), (8191, 8192)])
def test_profile_encoder_cap_includes_timestamp_text(cap, expected):
    assert _Info(None).get_dummy_seq_len(8192, cap) == expected


def test_video_loader_gets_processor_frame_limits():
    info = SimpleNamespace(supported_mm_limits={"video": None}, get_hf_processor=_Info(None).get_hf_processor)
    assert AscendMuseGlimmerProcessingInfo.get_video_frame_limits(info) == {"num_frames": 600, "fps": 2}
    info.supported_mm_limits = {}
    assert AscendMuseGlimmerProcessingInfo.get_video_frame_limits(info) == {}


def test_ij_positions_match_rectangular_bilinear_interpolation():
    encoder = SimpleNamespace(pos_emb_height=4, pos_emb_width=4)
    indices, weights = _ij_layout(encoder, 2, 3)
    positions = torch.arange(16, dtype=torch.float32)
    actual = (positions[indices] * torch.from_numpy(weights)).sum(0).reshape(2, 3)
    expected = torch.nn.functional.interpolate(
        positions.reshape(1, 1, 4, 4), size=(2, 3), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(actual, expected[0, 0])


def test_video_positions_keep_transformers_rounding_before_bf16_cast():
    encoder = SimpleNamespace(pos_emb_height=32, pos_emb_width=32)
    indices, weights = _ij_layout(encoder, 8, 12)
    # The two right taps sum to the fractional horizontal coordinate.
    # Pre-rounding 32 / 12 changes the third column by one FP32 ULP.
    actual = torch.from_numpy(weights[1] + weights[3]).reshape(8, 12)
    source = torch.tensor([(i + 0.5) * 32 / 12 for i in range(12)], dtype=torch.float32) - 0.5
    expected = source.frac()
    assert indices.shape == (4, 96)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)


def test_non_square_position_table_rejected():
    with pytest.raises(ValueError, match="square learned position table"):
        _ij_layout(SimpleNamespace(pos_emb_height=32, pos_emb_width=16), 8, 12)


def test_optional_video_metadata_reaches_frame_sampler():
    info = _Info(None)
    processor = object.__new__(AscendMuseGlimmerProcessor)
    processor.info = info
    frames = torch.zeros(4, 28, 28, 3)
    metadata = {"fps": 30, "frames_indices": [0, 30, 60, 90]}
    inputs = SimpleNamespace(hf_data={"videos": [frames, frames]})
    items = {"video": SimpleNamespace(metadata=[metadata, None])}
    with patch.object(MuseGlimmerMultiModalProcessor, "_get_hf_mm_inputs", return_value=inputs):
        result = processor._get_hf_mm_inputs(items, {})
    first, second = result.hf_data["videos"]
    assert first[0] is frames and first[1] == metadata
    assert second is frames


def test_glimmer_logits_scale_and_softcap_in_fp32():
    model = SimpleNamespace(
        logits_processor=lambda head, h: h,
        lm_head=None,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    raw = torch.tensor([[0.375, 12.5, -118.0]], dtype=torch.bfloat16)
    result = AscendMuseGlimmerForConditionalGeneration.compute_logits(model, raw)
    expected = 20 * torch.tanh(raw.float() * model.output_multiplier / 20)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
