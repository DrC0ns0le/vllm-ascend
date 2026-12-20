# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Exercise Muse Glimmer BF16 sharding without allocating full checkpoint weights."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.ops import linear
from vllm_ascend.patch import muse_glimmer_tp as projections


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize(
    "hidden,heads,kv_heads,dim",
    [(6656, 32, 2, 128), (1536, 16, 16, 96), (6656, 32, 8, 128)],
    ids=["target", "vision", "assistant"],
)
def test_muse_glimmer_attention_shards(monkeypatch, tp, hidden, heads, kv_heads, dim):
    monkeypatch.setattr(linear, "get_parallel_op", lambda *args: (None, 0, tp))
    # Only the head partitioning precedes device weight allocation.
    monkeypatch.setattr(linear.AscendColumnParallelLinear, "__init__", lambda *args, **kwargs: None)
    layer = linear.AscendQKVParallelLinear(hidden, dim, heads, kv_heads)
    generator = torch.Generator().manual_seed(35)
    q = torch.randn(1, heads, 7, dim, generator=generator)
    k, v = torch.randn(2, 1, kv_heads, 7, dim, generator=generator)
    attention = torch.nn.functional.scaled_dot_product_attention
    reference = attention(q, k, v, enable_gqa=True)
    outputs = []
    for rank, query in enumerate(q.chunk(tp, dim=1)):
        start = rank // layer.num_kv_head_replicas * layer.num_kv_heads
        local_heads = slice(start, start + layer.num_kv_heads)
        assert query.shape[1] == layer.num_heads
        outputs.append(attention(query, k[:, local_heads], v[:, local_heads], enable_gqa=True))
    torch.testing.assert_close(torch.cat(outputs, dim=1), reference)


@pytest.mark.parametrize("tp", [2, 4])
def test_muse_glimmer_dflash_global_candidates(monkeypatch, tp):
    vocab_size, top_k = 202048, 16
    scores = torch.randn(15, vocab_size, generator=torch.Generator().manual_seed(42))
    shards = []
    for rank, shard in enumerate(scores.chunk(tp, dim=1)):
        values, indices = shard.topk(top_k)
        shards.append(torch.stack((values, (indices + rank * shard.shape[1]).float()), dim=-1))

    def gather(packed, mode, group):
        torch.testing.assert_close(packed, shards[0])
        return torch.cat(shards, dim=1)

    monkeypatch.setattr(dflash2, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(dflash2, "gather_lm_head_outputs", gather)
    head = SimpleNamespace(num_embeddings_padded=vocab_size)
    values, ids = dflash2._gather_lm_head_candidates(shards[0][..., 0], shards[0][..., 1].long(), head, scores.shape[0])
    torch.testing.assert_close((values, ids), tuple(scores.topk(top_k)))


@pytest.mark.parametrize("tp,bias", [(2, True), (4, False)])
def test_full_k_projection_keeps_dense_bf16_rounding(monkeypatch, tp, bias):
    generator = torch.Generator().manual_seed(752)
    x = torch.randn(7, 128, generator=generator).bfloat16()
    weight = torch.randn(64, 128, generator=generator).bfloat16()
    offset = torch.randn(64, generator=generator).bfloat16() if bias else None
    expected = torch.nn.functional.linear(x, weight, offset)
    monkeypatch.setattr(projections, "get_tensor_model_parallel_world_size", lambda: tp)
    for rank in range(tp):
        layer = SimpleNamespace(
            tp_rank=rank,
            tp_size=tp,
            input_size=128,
            output_size=64,
            input_is_parallel=True,
            reduce_results=True,
            skip_bias_add=False,
            weight=weight.chunk(tp, 1)[rank],
            bias=offset,
        )
        module = projections.FullKProjection(layer)
        module.weight.weight_loader(module.weight, weight)
        if bias:
            module.bias.weight_loader(module.bias, offset)
        local = x.chunk(tp, -1)[rank]

        def gather(part, dim, local=local, rank=rank):
            assert dim == -1
            if part.size(-1) == local.size(-1):
                assert torch.equal(part, local)
                return x
            assert torch.equal(part, expected.chunk(tp, -1)[rank])
            return expected

        monkeypatch.setattr(projections, "tensor_model_parallel_all_gather", gather)
        assert torch.equal(module(local)[0], expected)


def test_glimmer_dense_candidate_tie_order(monkeypatch):
    # Dense TopK on the current device is the oracle. A second TopK on a
    # shortlist may choose a different first token for equal selector edges.
    scores = torch.tensor([[1, 1, 0, 0, 1, 1, 0, 5]], dtype=torch.bfloat16)
    head = SimpleNamespace(
        quant_method=dflash2.UnquantizedEmbeddingMethod(),
        shard_indices=SimpleNamespace(num_org_vocab_padding=1, org_vocab_start_index=4),
    )
    model = SimpleNamespace(
        use_dense_glimmer_topk=True,
        config=SimpleNamespace(vocab_size=7),
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=3)),
        lm_head=head,
        lmhead_tp_candidate_capacity=1,
        output_multiplier=1.0,
        final_logit_softcapping=None,
    )
    monkeypatch.setattr(type(head.quant_method), "apply", lambda self, layer, x, bias: scores[:, 4:].clone())
    monkeypatch.setattr(
        dflash2, "gather_lm_head_outputs", lambda local, mode, group: torch.cat([scores[:, :4], local], dim=1)
    )
    ids, values = dflash2.DFlash2Qwen3ForCausalLM.compute_candidates(model, torch.zeros(1, 4))
    expected = scores[:, :7].float().topk(3)
    torch.testing.assert_close(ids, expected.indices)
    torch.testing.assert_close(values, expected.values)
