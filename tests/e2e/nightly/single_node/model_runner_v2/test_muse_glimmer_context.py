# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Opt-in full-context check on a host with enough KV cache for 1M tokens."""

import pytest
from transformers import AutoTokenizer

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free
from tests.e2e.pull_request.muse_glimmer_utils import MODEL, check_replay, check_speculation, graph_args

_CONTEXT = 1_048_576
_OUTPUT = 128


@pytest.mark.parametrize("tp_size", [2, 4])
@wait_until_npu_memory_free()
def test_full_context_dflash_prefix_reuse(capfd, tp_size):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    start = tokenizer.encode("The secret code is 47291. Remember it.\n", add_special_tokens=False)
    filler = tokenizer.encode(" This is unrelated background information.", add_special_tokens=False)
    end = tokenizer.encode("\nThe secret code is", add_special_tokens=False)
    length = _CONTEXT - _OUTPUT - len(start) - len(end)
    prompt = start + (filler * (length // len(filler) + 1))[:length] + end
    args = [
        "--tensor-parallel-size",
        str(tp_size),
        "--additional-config",
        '{"enable_full_k_projections":true}',
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(_CONTEXT),
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1}',
        *graph_args(True, tp_size),
    ]
    with RemoteOpenAIServer(MODEL, args, max_wait_seconds=2400) as server, server.get_client(timeout=7200) as client:
        answers = []
        for _ in range(2):
            result = client.completions.create(
                model=MODEL,
                prompt=prompt,
                temperature=0,
                max_tokens=_OUTPUT,
                extra_body={"ignore_eos": True, "add_special_tokens": False, "return_token_ids": True},
            )
            assert result.usage.total_tokens == _CONTEXT
            assert result.usage.completion_tokens == _OUTPUT
            assert "47291" in result.choices[0].text
            answers.append(result.choices[0].model_dump()["token_ids"])
        assert result.usage.prompt_tokens_details.cached_tokens > 0
        assert answers[0] == answers[1]
        check_speculation(server)
    check_replay(capfd, speculative=True)
