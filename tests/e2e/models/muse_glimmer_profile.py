# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Validate the 1.5 BF16 checkpoint index and profile inputs on CPU, without loading weights."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, MuseGlimmerForConditionalGeneration
from vllm.model_executor.models.muse_glimmer import MuseGlimmerDummyInputsBuilder, MuseGlimmerMultiModalProcessor

from vllm_ascend.patch.patch_muse_glimmer import (
    AscendMuseGlimmerDummyInputsBuilder,
    AscendMuseGlimmerProcessingInfo,
    AscendMuseGlimmerProcessor,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--assistant", type=Path, help="Path to the BF16 assistant config.json")
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(config)
    names = set(model.state_dict())
    assert names == set(index["weight_map"]), names.symmetric_difference(index["weight_map"])
    print(f"Matched {len(names)} HF state dict names")

    if args.assistant:
        draft = json.loads(args.assistant.read_text())
        text = config.text_config
        assert draft["architectures"] == ["DFlash2DraftModel"]
        assert draft["max_position_embeddings"] == text.max_position_embeddings == 1_048_576
        assert draft["vocab_size"] == text.vocab_size
        assert draft["hidden_size"] == text.hidden_size
        assert draft["num_target_layers"] == text.num_hidden_layers
        assert draft["dflash_config"]["block_size"] == 16
        assert all(0 <= i < text.num_hidden_layers for i in draft["dflash_config"]["target_layer_ids"])
        print("DFlash-2 assistant and target metadata match")

    class ProfileInfo(AscendMuseGlimmerProcessingInfo):
        def get_hf_processor(self, **kwargs):
            return processor

        def get_tokenizer(self):
            return processor.tokenizer

        def get_hf_config(self):
            return config

        def get_data_parser(self):
            return None

    def call_processor(hf_processor, data, options):
        return hf_processor(**data, **options, return_tensors="pt")

    info = ProfileInfo(
        SimpleNamespace(
            tokenizer=processor.tokenizer,
            call_hf_processor=call_processor,
            get_mm_config=lambda: SimpleNamespace(media_io_kwargs={}),
        )
    )
    # A rectangular image and an odd frame count exercise distinct merge
    # factors while preserving timestamps from an already sampled video.
    adapter = AscendMuseGlimmerProcessor(info, AscendMuseGlimmerDummyInputsBuilder(info))
    frames = np.zeros((5, 224, 336, 3), dtype=np.uint8)
    metadata = {"fps": 24, "frames_indices": [0, 3, 6, 9, 12]}
    mixed = adapter._call_hf_processor(
        {"images": [Image.new("RGB", (336, 224), "red")], "videos": [(frames, metadata)]}, {}
    )
    assert mixed["video_group_timestamps"].tolist() == [0, 0.25, 0.5]
    fields = {
        "image": [{"image_grid_thw": SimpleNamespace(data=mixed["image_grid_thw"][0])}],
        "video": [
            {
                "video_grid_thw": SimpleNamespace(data=mixed["video_grid_thw"][0]),
                "video_group_timestamps": SimpleNamespace(data=mixed["video_group_timestamps"]),
            }
        ],
    }
    updates = adapter._get_prompt_updates({}, {}, fields)
    counts = {
        update.modality: update.replacement(0).full.count(getattr(config, f"{update.modality}_token_id"))
        for update in updates
    }
    assert counts == {"image": 96, "video": 72}, counts
    print(f"Mixed input placeholders: {counts}")

    for budget in (513, 2048, 4096, 8192):
        for builder_cls, processor_cls in (
            (MuseGlimmerDummyInputsBuilder, MuseGlimmerMultiModalProcessor),
            (AscendMuseGlimmerDummyInputsBuilder, AscendMuseGlimmerProcessor),
        ):
            builder = builder_cls(info)
            adapter = processor_cls(info, builder)
            data = builder.get_dummy_mm_data(budget, {"video": 1}, {})
            result = adapter._call_hf_processor({"videos": data["video"]}, {})
            grid = result["video_grid_thw"][0]
            fields = {"video_grid_thw": SimpleNamespace(data=grid)}
            if "video_group_timestamps" in result:
                fields["video_group_timestamps"] = SimpleNamespace(data=result["video_group_timestamps"])
            updates = adapter._get_prompt_updates({}, {}, {"video": [fields]})
            tokens = next(u for u in updates if u.modality == "video").replacement(0).full
            print(f"{builder_cls.__name__} {data['video'][0].shape} expanded to {len(tokens)}/{budget} tokens")
            if processor_cls is AscendMuseGlimmerProcessor:
                assert 0 < len(tokens) <= budget
                visual = tokens.count(config.video_token_id)
                assert visual == int(grid.prod()) // (config.vision_config.merge_size * info.pool_factor) ** 2
                assert 0 < visual <= info.get_mm_max_tokens_per_item(budget, {"video": 1})["video"]


if __name__ == "__main__":
    main()
