# Copyright © 2026 Apple Inc.

"""Qwen4 MoE images through mlx_lm.server's path (multimodal.Qwen4ImageInputs):
the whole prompt is embedded and prefill starts where the prompt cache ends."""

import io
import unittest

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_lm.models import qwen4_exp
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.multimodal import Qwen4ImageInputs

IMG = 999

TEXT = dict(
    hidden_size=64,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=1000,
    rms_norm_eps=1e-6,
    full_attention_interval=4,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=4,
    hc_lowrank=16,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    ple_embed_dim=128,
    ple_layer_ids=[2],
    eos_token_id=1,
    rope_parameters={
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
    },
)
VISION = dict(
    depth=2,
    hidden_size=32,
    intermediate_size=64,
    num_heads=2,
    out_hidden_size=64,
    num_position_embeddings=64,
)
CONFIG = {
    "model_type": "qwen4_moe",
    "image_token_id": IMG,
    "text_config": TEXT,
    "vision_config": VISION,
}


def png(h, w, seed):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


class TestQwen4Vision(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        self.model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(CONFIG))
        self.inputs = Qwen4ImageInputs(
            self.model, CONFIG, {"size": {"shortest_edge": 1024}}
        )

    def test_build_expands_each_image(self):
        prompt = [10, IMG, 11, IMG, 12]
        images = [png(64, 96, 0), png(32, 32, 1)]
        expanded, embeddings, key = self.inputs.build(prompt, images)
        # 64x96 -> 2x3 merged tokens; 32x32 -> 1.
        self.assertEqual(expanded, [10] + [IMG] * 6 + [11, IMG, 12])
        self.assertEqual(embeddings.shape, (len(expanded), 64))
        self.assertEqual(len(key), len(expanded))
        self.assertNotIn(IMG, key)
        with self.assertRaises(ValueError):
            self.inputs.build(prompt, images[:1])
        # The model finds an image as a run of image tokens.
        with self.assertRaises(ValueError):
            self.inputs.build([10, IMG, IMG, 12], images)

    def test_cache_without_the_position_state(self):
        # A prompt cache saved before image input has two caches per attention
        # layer: text still runs on it.
        from mlx_lm.generate import _cache_offset
        from mlx_lm.models.cache import CacheList

        cache = make_prompt_cache(self.model)
        cache = [
            CacheList(*c.caches[:2]) if isinstance(c, CacheList) else c for c in cache
        ]
        self.model(mx.array([[5, 6, 7, 8]]), cache=cache)
        self.assertEqual(_cache_offset(cache), 4)

    def test_prefill_past_the_prompt_cache(self):
        # Turn 2 extends turn 1, which is in the cache: only its tail is fed,
        # with the image positions of the whole prompt.
        image = png(64, 96, 0)
        turn1 = list(range(10, 22)) + [IMG] + list(range(30, 40))
        turn2 = turn1 + [50, 51, 52, 60, 61]
        model = self.model

        cache = make_prompt_cache(model)
        p1, e1, _ = self.inputs.build(turn1, [image])
        model(mx.array(p1)[None], cache=cache, input_embeddings=e1[None])
        p2, e2, _ = self.inputs.build(turn2, [image])
        n = len(p1)
        tail = model(mx.array(p2[n:])[None], cache=cache, input_embeddings=e2[None, n:])
        step = model(mx.array([[70]]), cache=cache)

        p2, e2, _ = self.inputs.build(turn2, [image])
        full = make_prompt_cache(model)
        ref = model(mx.array(p2)[None], cache=full, input_embeddings=e2[None])
        ref_step = model(mx.array([[70]]), cache=full)
        self.assertTrue(mx.allclose(tail, ref[:, n:], atol=1e-4).item())
        # Decoding after the image keeps its shifted positions.
        self.assertTrue(mx.allclose(step, ref_step, atol=1e-4).item())

    def test_quantized_tower(self):
        # A tower quantized by a custom predicate takes float pixels.
        import copy

        import mlx.nn as nn

        rng = np.random.default_rng(0)
        pixels = mx.array(rng.standard_normal((3, 64, 96)).astype(np.float32))
        tower = self.model.model.vision_tower
        ref = tower(pixels)
        quantized = copy.deepcopy(tower)
        nn.quantize(
            quantized,
            group_size=32,
            bits=8,
            class_predicate=lambda _, m: hasattr(m, "to_quantized")
            and m.weight.shape[-1] % 32 == 0,
        )
        self.assertTrue(hasattr(quantized.patch_embed.proj, "scales"))
        out = quantized(pixels)
        cos = (out * ref).sum(-1) / (
            mx.linalg.norm(out, axis=-1) * mx.linalg.norm(ref, axis=-1)
        )
        self.assertGreater(cos.min().item(), 0.99)


if __name__ == "__main__":
    unittest.main()
