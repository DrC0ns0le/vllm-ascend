# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Backport BF16 vision semantics from vLLM PR 75696 to the 0.35 Ascend plugin."""

import math
from collections.abc import Mapping
from types import MethodType

import torch
from transformers.vision_utils import get_vision_interpolation_indices_and_weights
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerDummyInputsBuilder,
    MuseGlimmerForCausalLM,
    MuseGlimmerMultiModalProcessor,
    MuseGlimmerProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

from vllm_ascend.patch.muse_glimmer_rope import install_glimmer_rope
from vllm_ascend.patch.muse_glimmer_tp import install_full_k_projections
from vllm_ascend.patch.muse_glimmer_video import VideoLayout, video_profile_layout
from vllm_ascend.patch.muse_glimmer_vision import encode_video, prepare_video, resize_video_rgb, video_pool_factor


def _ij_layout(encoder, grid_height, grid_width):
    # v0.35 transposes the grid and precomputes side / size. Even after
    # undoing the transpose, rounding that ratio can change BF16 embeddings.
    if encoder.pos_emb_height != encoder.pos_emb_width:
        raise ValueError("Muse Glimmer 1.5 requires a square learned position table")
    indices, weights = get_vision_interpolation_indices_and_weights(
        torch.tensor([[1, grid_height, grid_width]], device="cpu"),
        num_grid_per_side=encoder.pos_emb_height,
        mode="bilinear",
        align_corners=False,
        padding="zeros",
    )
    # vLLM gathers all patches for each of the four interpolation taps.
    return indices.T.contiguous().numpy(), weights.T.contiguous().numpy()


class AscendMuseGlimmerProcessingInfo(MuseGlimmerProcessingInfo):
    @property
    def pool_factor(self):
        return video_pool_factor(self.get_hf_config().vision_config)

    def get_video_frame_limits(self):
        if "video" not in self.supported_mm_limits:
            return {}
        processor = self.get_hf_processor().video_processor
        return {"num_frames": processor.num_frames, "fps": processor.fps}

    def video_layout(self, budget: int, frame_limit: int | None = None) -> VideoLayout:
        processor = self.get_hf_processor().video_processor
        # The v0.35 loader can return more frames than the processor default.
        # A negative frame count requests every frame. Bound profiling by the
        # prompt budget (at least one visual token per temporal group).
        mm_config = self.ctx.get_mm_config() if self.ctx is not None else None
        media = getattr(mm_config, "media_io_kwargs", {}) or {}
        loader_frames = int(media.get("video", {}).get("num_frames") or 0)
        frames = max(int(processor.num_frames), loader_frames)
        if loader_frames < 0:
            frames = max(1, budget) * int(processor.temporal_patch_size)
        if frame_limit is not None:
            frames = min(frames, frame_limit)
        return video_profile_layout(
            budget=budget,
            frame_limit=frames,
            temporal_patch_size=int(processor.temporal_patch_size),
            max_frame_tokens=int(processor.max_video_frame_tokens),
            pixel_stride=int(processor.patch_size) * int(processor.merge_size) * self.pool_factor,
            fps=float(processor.fps),
            encode=self.get_tokenizer().encode,
        )

    def get_dummy_seq_len(self, seq_len: int, max_encoder_tokens: int | None = None) -> int:
        """Include timestamps and delimiters when profiling a capped encoder batch."""
        if hasattr(self, "_get_video_groups"):
            return super().get_dummy_seq_len(seq_len, max_encoder_tokens)
        if not max_encoder_tokens or max_encoder_tokens >= seq_len:
            return seq_len
        processor = self.get_hf_processor().video_processor
        groups = math.ceil(max_encoder_tokens / int(processor.max_video_frame_tokens))
        temporal = int(processor.temporal_patch_size)
        fps = float(processor.fps)
        encode = self.get_tokenizer().encode
        # Each group contributes a timestamp and one separator or final end token.
        overhead = 1
        for group in range(groups):
            text = f"Time: {group * temporal / fps:.1f}s"
            overhead += len(encode(text, add_special_tokens=False)) + 1
            if max_encoder_tokens + overhead >= seq_len:
                return seq_len
        return max_encoder_tokens + overhead

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        limits = super().get_mm_max_tokens_per_item(seq_len, mm_counts)
        count = mm_counts.get("video", 0)
        if not count or hasattr(self, "_get_video_groups"):
            return limits
        # v0.35 rounds down to whole full-resolution groups. A lower-resolution
        # video can fit more visual tokens, especially for short contexts.
        layout = self.video_layout(seq_len // count)
        processor = self.get_hf_processor().video_processor
        stride = int(processor.patch_size) * int(processor.merge_size) * self.pool_factor
        groups = -(-layout.frames // int(processor.temporal_patch_size))
        tokens = groups * (layout.height // stride) * (layout.width // stride)
        return {**limits, "video": max(limits["video"], tokens)}


class AscendMuseGlimmerDummyInputsBuilder(MuseGlimmerDummyInputsBuilder):
    info: AscendMuseGlimmerProcessingInfo

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: MultiModalDummyOptions
    ) -> MultiModalDataDict:
        count = mm_counts.get("video", 0)
        if not count or hasattr(self.info, "_get_video_groups"):
            return super().get_dummy_mm_data(seq_len, mm_counts, mm_options)

        # Preserve the upstream image path without allocating an oversized video.
        data = super().get_dummy_mm_data(seq_len, {**mm_counts, "video": 0}, mm_options)
        image = self.info.get_hf_processor().image_processor
        stride = int(image.patch_size) * int(image.merge_size)
        # Each image also has an opening and a closing token.
        image_tokens = sum(
            math.ceil(item.width / stride) * math.ceil(item.height / stride) + 2 for item in data["image"]
        )
        options = mm_options.get("video")
        layout = self.info.video_layout((seq_len - image_tokens) // count, options.num_frames if options else None)
        data["video"] = self._get_dummy_videos(
            width=layout.width, height=layout.height, num_frames=layout.frames, num_videos=count, overrides=options
        )
        return data


class AscendMuseGlimmerProcessor(MuseGlimmerMultiModalProcessor):
    def _get_hf_mm_inputs(self, mm_items, hf_kwargs):
        inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        # v0.35 keeps optional loader metadata alongside the decoded frames.
        # Requiring metadata in the parser would reject raw offline videos.
        metadata = getattr(mm_items.get("video"), "metadata", None)
        videos = inputs.hf_data.get("videos")
        if videos and metadata and self.info.pool_factor > 1 and not hasattr(self.info, "get_video_compression_ratio"):
            if isinstance(metadata, Mapping):
                metadata = [metadata]
            inputs.hf_data["videos"] = [
                (frames, meta) if meta and not isinstance(frames, tuple) else frames
                for frames, meta in zip(videos, metadata, strict=True)
            ]
        return inputs

    def _call_hf_processor(self, hf_data, hf_kwargs):
        videos = hf_data.get("videos")
        if not videos or self.info.pool_factor == 1 or hasattr(self.info, "get_video_compression_ratio"):
            return super()._call_hf_processor(hf_data, hf_kwargs)

        processor = self.info.get_hf_processor().video_processor
        options = dict(hf_kwargs.get("videos_kwargs") or {})
        settings = {**hf_kwargs, **options}
        merge = int(settings.get("merge_size", processor.merge_size)) * self.info.pool_factor
        stride = int(settings.get("patch_size", processor.patch_size)) * merge
        limit = int(settings.get("max_video_frame_tokens", processor.max_video_frame_tokens))
        frames, timestamps = [], []
        for video in videos:
            sampled, times = prepare_video(
                video,
                fps=float(settings.get("fps", processor.fps)),
                temporal=int(settings.get("temporal_patch_size", processor.temporal_patch_size)),
                frame_limit=int(settings.get("num_frames", processor.num_frames)),
            )
            if settings.get("do_resize", processor.do_resize):
                sampled = resize_video_rgb(sampled, stride, limit)
            frames.append(sampled)
            timestamps.extend(times)

        # Transformers 5.19 uses merge_size only for video resizing. Use the
        # pooled stride here without changing the image processor or patch size.
        options["merge_size"] = merge
        result = super()._call_hf_processor({**hf_data, "videos": frames}, {**hf_kwargs, "videos_kwargs": options})
        result["video_group_timestamps"] = torch.tensor(timestamps, dtype=torch.float64, device="cpu")
        return result

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "video_group_timestamps" in hf_inputs:
            fields["video_group_timestamps"] = MultiModalFieldConfig.flat_from_sizes(
                "video", hf_inputs["video_grid_thw"][:, 0], keep_on_cpu=True
            )
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        if self.info.pool_factor == 1 or hasattr(self.info, "get_video_compression_ratio"):
            return updates
        config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()
        stride = config.vision_config.merge_size * self.info.pool_factor

        def replacement(index):
            item = out_mm_kwargs["video"][index]
            groups, height, width = item["video_grid_thw"].data.tolist()
            times = item["video_group_timestamps"].data.tolist()
            if height % stride or width % stride or len(times) != groups:
                raise ValueError("Invalid Muse Glimmer video grid or timestamps")
            patches = [config.video_token_id] * ((height // stride) * (width // stride))
            tokens = [vocab["<|vid_start|>"]]
            for i, timestamp in enumerate(times):
                tokens.extend(tokenizer.encode(f"Time: {timestamp:.1f}s", add_special_tokens=False))
                tokens.extend(patches)
                tokens.append(vocab["<|vid_end|>" if i + 1 == groups else "<|vid_frame_separator|>"])
            return PromptUpdateDetails.select_token_id(tokens, config.video_token_id)

        return [
            PromptReplacement(modality="video", target=update.target, replacement=replacement)
            if update.modality == "video"
            else update
            for update in updates
        ]


@MULTIMODAL_REGISTRY.register_processor(
    AscendMuseGlimmerProcessor,
    info=AscendMuseGlimmerProcessingInfo,
    dummy_inputs=AscendMuseGlimmerDummyInputsBuilder,
)
class AscendMuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Keep the native decoder, image projection, draft taps and checkpoint loader."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        install_glimmer_rope(self.model, self.text_config, interleaved=True)
        install_full_k_projections(self)
        encoder = self.vision_encoder
        if encoder is not None and getattr(self.config.vision_config, "use_ij_pos_encoding", False):
            if not hasattr(encoder, "use_ij_pos_encoding"):
                encoder._get_pos_emb_layout = MethodType(_ij_layout, encoder)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Match ExecuTorch's FP32 scaling and soft cap after the LM head."""
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        logits = logits.float() * self.output_multiplier
        cap = self.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def embed_multimodal(self, **kwargs):
        if kwargs.get("pixel_values_videos") is None or hasattr(self.vision_encoder, "video_pool_factor"):
            return super().embed_multimodal(**kwargs)
        if video_pool_factor(self.config.vision_config) == 1:
            return super().embed_multimodal(**kwargs)
        video = self._parse_and_validate_video_input(**kwargs)
        embeddings = []
        for key in kwargs:
            if key == "pixel_values_videos":
                embeddings.extend(encode_video(self, video["pixel_values_videos"], video["video_grid_thw"]))
            elif key == "pixel_values" and kwargs[key] is not None:
                embeddings.extend(
                    super().embed_multimodal(pixel_values=kwargs[key], image_grid_thw=kwargs["image_grid_thw"])
                )
        return embeddings
