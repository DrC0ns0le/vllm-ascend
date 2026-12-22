# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Real-checkpoint TP2 and TP4 regression tests for the vLLM 0.35 Ascend plugin."""

import json

import numpy as np
import regex as re
import requests
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families
from transformers import AutoTokenizer
from vllm.multimodal.utils import encode_image_url, encode_video_url

from tests.e2e.conftest import RemoteOpenAIServer

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
_DRAFT_TOKENS = 15
_WINDOW = 2048
_LENGTHS = (_WINDOW - 1, _WINDOW, _WINDOW + 1, 2 * _WINDOW + 1)


def _boundary_prompts():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    filler = tokenizer.encode(" background", add_special_tokens=False)
    question = tokenizer.encode("\nThe capital of France is", add_special_tokens=False)
    return [(filler * length)[: length - len(question)] + question for length in _LENGTHS]


def _check_chat(client, parts, expected):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": parts}],
        temperature=0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}, "return_token_ids": True},
    )
    choice = response.choices[0]
    assert choice.finish_reason == "stop"
    assert re.search(rf"\b{expected}\b", choice.message.content or "", re.IGNORECASE)
    tokens = choice.model_dump()["token_ids"]
    assert tokens
    return tokens


def _check_tool_call(client):
    tool = {
        "name": "lookup_order",
        "description": "Return the status of an order.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    }
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Call lookup_order for order AB123."}],
        tools=[{"type": "function", "function": tool}],
        tool_choice="auto",
        temperature=0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    calls = response.choices[0].message.tool_calls
    assert calls and len(calls) == 1
    assert calls[0].function.name == tool["name"]
    assert json.loads(calls[0].function.arguments) == {"order_id": "AB123"}


def check_speculation(server):
    response = requests.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    counters = {"vllm:spec_decode_num_drafts_total": 0, "vllm:spec_decode_num_accepted_tokens_total": 0}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in counters:
                counters[sample.name] += sample.value
    assert all(value > 0 for value in counters.values()), counters


def graph_args(speculative, tp_size):
    width = _DRAFT_TOKENS + 1 if speculative else 1
    graph = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [n * width for n in (1, 2, 4)]}
    args = ["--compilation-config", json.dumps(graph)]
    if speculative:
        draft = {
            "method": "dflash",
            "model": MODEL + "-assistant",
            "num_speculative_tokens": _DRAFT_TOKENS,
            "draft_tensor_parallel_size": tp_size,
            "enforce_eager": False,
        }
        args.extend(["--speculative-config", json.dumps(draft)])
    return args


def check_replay(capfd, speculative):
    captured = capfd.readouterr()
    logs = captured.out + captured.err
    assert "ACL graph replay is active for the V2 target model" in logs, logs[-2000:]
    if speculative:
        assert "ACL graph replay is active for the V2 DFlash draft model" in logs, logs[-2000:]


def _run_server(mode_args, prompts, tp_size):
    args = [
        "--tensor-parallel-size",
        str(tp_size),
        "--additional-config",
        '{"enable_full_k_projections":true}',
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "4",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1}',
        "--reasoning-parser",
        "muse_glimmer",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse_glimmer",
        *mode_args,
    ]
    with RemoteOpenAIServer(MODEL, args, max_wait_seconds=1200) as server, server.get_client() as client:
        assert MODEL in {model.id for model in client.models.list().data}
        chats = {"text": _check_chat(client, "What is 13 + 29? Answer with digits only.", "42")}
        _check_tool_call(client)
        image = Image.new("RGB", (336, 224), "red")
        video = np.full((8, 224, 224, 3), (0, 0, 255), dtype=np.uint8)
        for modality, url, color in (
            ("image", encode_image_url(image), "red"),
            ("video", encode_video_url(video), "blue"),
        ):
            key = f"{modality}_url"
            chats[modality] = _check_chat(
                client,
                [
                    {"type": key, key: {"url": url}},
                    {"type": "text", "text": "Name the dominant color in one word."},
                ],
                color,
            )

        # Check temporal order in both directions, following Ascend PR 27237.
        red = np.full_like(video, (255, 0, 0))
        for first, second, frames in (
            ("red", "blue", (red, video)),
            ("blue", "red", (video, red)),
        ):
            chats[f"{first}-{second}"] = _check_chat(
                client,
                [
                    {"type": "video_url", "video_url": {"url": encode_video_url(np.concatenate(frames))}},
                    {
                        "type": "text",
                        "text": "Name the two colors in chronological order. Answer with only the colors.",
                    },
                ],
                rf"{first}[\s\S]*{second}",
            )

        chats["mixed"] = _check_chat(
            client,
            [
                {"type": "image_url", "image_url": {"url": encode_image_url(image)}},
                {"type": "video_url", "video_url": {"url": encode_video_url(video)}},
                {"type": "text", "text": "Name the image color, then the video color, in that order."},
            ],
            r"red[\s\S]*blue",
        )

        # Repeat the batch so cached prefixes and fresh prefills both reach decode.
        results = []
        # Three rows target the padded four-request graph. Repeat the exact
        # batch separately to check cache reuse without changing its shape.
        for repeat, batch in enumerate((prompts, prompts, prompts[:3])):
            response = client.completions.create(
                model=MODEL,
                prompt=batch,
                max_tokens=32,
                temperature=0,
                extra_body={"add_special_tokens": False, "ignore_eos": True, "return_token_ids": True},
            )
            assert response.usage.prompt_tokens == sum(map(len, batch))
            if repeat:
                assert response.usage.prompt_tokens_details.cached_tokens > 0
            answers = [
                choice.model_dump()["token_ids"] for choice in sorted(response.choices, key=lambda choice: choice.index)
            ]
            assert len(answers) == len(batch) and all(len(answer) == 32 for answer in answers)
            results.append(answers)
        assert results[0] == results[1]
        assert results[2] == results[0][:3]
        if "--speculative-config" in mode_args:
            check_speculation(server)
        return chats, results[0]


def check_serve_modes(capfd, tp_size):
    prompts = _boundary_prompts()
    eager = _run_server(["--enforce-eager"], prompts, tp_size)
    capfd.readouterr()
    target = _run_server(graph_args(False, tp_size), prompts, tp_size)
    check_replay(capfd, False)
    speculative = _run_server(graph_args(True, tp_size), prompts, tp_size)
    check_replay(capfd, True)
    assert speculative == target, "DFlash-2 changed greedy token IDs relative to target-only graph decoding"
    assert target == eager, "Graph decoding changed greedy token IDs relative to eager decoding"
