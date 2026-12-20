# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from vllm_ascend.patch.muse_glimmer_rope import MuseGlimmerRotaryEmbedding, install_glimmer_rope


class TestMuseGlimmerRoPE(unittest.TestCase):
    def test_decoder_and_context_keys(self):
        # Half-split checkpoint rows correspond to adjacent real/imaginary
        # pairs in Meta's target. Use complex arithmetic as an independent oracle.
        positions = torch.tensor([0, 3, 2047, 2048, 65537, 1048575])
        freq = 1.0 / (500000.0 ** (torch.arange(0, 128, 2).float() / 128))
        phase = torch.outer(positions.float(), freq)
        rotation = torch.complex(phase.cos(), phase.sin())[:, None]

        def reference(x):
            left, right = x.float().view(len(positions), -1, 128).chunk(2, dim=-1)
            out = torch.complex(left, right) * rotation
            return torch.cat((out.real, out.imag), dim=-1).reshape_as(x).to(x.dtype)

        rope = MuseGlimmerRotaryEmbedding(nn.Identity(), 128, 500000.0).bfloat16()
        rng = torch.Generator().manual_seed(35)
        for kv_heads in (1, 2):
            with self.subTest(kv_heads=kv_heads):
                packed = torch.randn(len(positions), (8 + kv_heads) * 128, generator=rng, dtype=torch.bfloat16)
                q, k = packed.split([8 * 128, kv_heads * 128], dim=-1)
                actual_q, actual_k = rope(positions, q, k)
                torch.testing.assert_close(actual_q, reference(q), rtol=0, atol=0)
                torch.testing.assert_close(actual_k, reference(k), rtol=0, atol=0)
                keys, unused = rope(positions.repeat(5), k.repeat(5, 1), None)
                self.assertIsNone(unused)
                torch.testing.assert_close(keys, actual_k.repeat(5, 1), rtol=0, atol=0)

    def test_decoder_installation(self):
        original = nn.Module()
        original.register_buffer("cos_sin_cache", torch.zeros(4, 128), persistent=False)
        config = SimpleNamespace(head_dim=128, rope_parameters={"rope_theta": 500000.0})
        layers = [SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=r)) for r in (original, None, original)]
        model = SimpleNamespace(layers=layers)
        install_glimmer_rope(model, config)
        first, nope, last = [layer.self_attn.rotary_emb for layer in layers]
        self.assertIsInstance(first, MuseGlimmerRotaryEmbedding)
        self.assertIs(first, last)
        self.assertIsNone(nope)
        self.assertIs(first.cos_sin_cache, original.cos_sin_cache)
        self.assertEqual(list(first.state_dict()), [])

    def test_target_reorders_before_normalization_even_without_rope(self):
        config = SimpleNamespace(head_dim=4, rope_parameters={"rope_theta": 500000.0})
        layers = [
            SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=rope, qk_norm=nn.Identity()))
            for rope in (nn.Identity(), None)
        ]
        model = SimpleNamespace(layers=layers)
        install_glimmer_rope(model, config, interleaved=True)
        x = torch.tensor([[1, 3, 2, 4]], dtype=torch.bfloat16)
        paired = torch.tensor([[1, 2, 3, 4]], dtype=torch.bfloat16)
        for layer in layers:
            torch.testing.assert_close(layer.self_attn.qk_norm(x), paired)
        self.assertIsNone(layers[1].self_attn.rotary_emb)
        positions = torch.tensor([65537])
        phase = positions.float()[:, None] * (1 / (500000.0 ** torch.tensor([0.0, 0.5])))
        z = torch.view_as_complex(paired.float().reshape(1, 2, 2))
        expected = torch.view_as_real(z * torch.polar(torch.ones_like(phase), phase)).flatten(1).bfloat16()
        q, k = layers[0].self_attn.rotary_emb(positions, paired, paired)
        torch.testing.assert_close(q, expected, rtol=0, atol=0)
        torch.testing.assert_close(k, expected, rtol=0, atol=0)
