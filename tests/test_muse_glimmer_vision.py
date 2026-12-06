# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.models import muse_glimmer
from mlx_lm.models.muse_glimmer_vision import PatchEmbed, VisionConfig, VisionModel

TEXT = {
    "model_type": "muse_glimmer",
    "vocab_size": 1000,
    "hidden_size": 128,
    "num_hidden_layers": 4,
    "intermediate_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "sliding_window": 8,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
}
VISION = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "patch_size": 14,
    "patch_temporal": 2,
    "pos_emb_height": 8,
    "pos_emb_width": 8,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
}
IMAGE = 999


def tiny_model():
    args = muse_glimmer.ModelArgs.from_dict(
        {
            **TEXT,
            "vision_config": VISION,
            "image_token_id": IMAGE,
            "out_hidden_size": 256,
            "projector_hidden_size": 96,
        }
    )
    model = muse_glimmer.Model(args)
    mx.eval(model.parameters())
    return model


class TestMuseGlimmerVision(unittest.TestCase):

    def test_config_defaults_follow_the_reference(self):
        c = VisionConfig.from_dict(VISION)
        # The last layer is full attention too (transformers' default).
        self.assertEqual(
            c.layer_types,
            ["window_attention"] * 3 + ["full_attention", "full_attention"],
        )
        self.assertEqual(c.hidden_act, "gelu")

    def test_position_table_reads_width_first(self):
        # Values from transformers' MuseGlimmerVisionPatchEmbedder with a
        # 4x4 table holding 0..15: a non-square grid reads it at (w, h).
        c = VisionConfig(
            hidden_size=1,
            pos_emb_height=4,
            pos_emb_width=4,
            patch_size=1,
            patch_temporal=1,
            num_attention_heads=1,
            num_hidden_layers=1,
        )
        pe = PatchEmbed(c)
        pe.patch_embedding.weight = mx.zeros_like(pe.patch_embedding.weight)
        pe.position_embedding_table.weight = mx.arange(16, dtype=mx.float32)[:, None]
        expected = {
            (1, 2, 4): [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5],
            (1, 4, 2): [2.0, 3.0, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0],
            (1, 4, 4): list(range(16)),
        }
        for grid, want in expected.items():
            n = grid[0] * grid[1] * grid[2]
            out = pe(mx.zeros((n, 3)), np.array([grid]))
            np.testing.assert_allclose(np.array(out[:, 0]), want, atol=1e-5)

    def test_images_in_the_prompt(self):
        model = tiny_model()
        grid = np.array([[1, 8, 12], [1, 6, 4]])
        n_patches = int(grid.prod(-1).sum())
        pixels = mx.random.normal((n_patches, 3 * 2 * 14 * 14))
        ids = mx.array([[5, 17] + [IMAGE] * 24 + [7] + [IMAGE] * 6 + [300]])

        features = model.image_features(pixels, grid)
        self.assertEqual(features.shape, (30, TEXT["hidden_size"]))

        embeds = model.embed_with_images(ids, pixels, grid)
        text = model.model.embed(ids)
        is_image = np.array(ids[0] == IMAGE)
        # Text rows keep their embeddings; image rows are the features.
        np.testing.assert_allclose(
            np.array(embeds[0])[~is_image], np.array(text[0])[~is_image], atol=1e-6
        )
        np.testing.assert_allclose(
            np.array(embeds[0])[is_image], np.array(features), atol=1e-6
        )
        logits = model(ids, input_embeddings=embeds)
        self.assertEqual(logits.shape, (1, ids.shape[1], TEXT["vocab_size"]))

        with self.assertRaises(ValueError):
            model.embed_with_images(ids[:, :-8], pixels, grid)

    def test_text_embeddings_path_matches_ids(self):
        model = tiny_model()
        ids = mx.array([[5, 17, 230, 41, 7]])
        a = model(ids)
        b = model(ids, input_embeddings=model.model.embed(ids))
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-5)

    def test_sanitize_keeps_vision_weights(self):
        model = tiny_model()
        w = mx.zeros((1,))
        out = model.sanitize(
            {
                "model.vision_tower.vision_model.ln_pre.weight": w,
                "vision_adapter.fc1.weight": w,
                "vision_tower.position_ids": w,
            }
        )
        self.assertIn("vision_tower.ln_pre.weight", out)
        self.assertIn("vision_adapter.fc1.weight", out)
        self.assertNotIn("vision_tower.position_ids", out)

    def test_text_only_checkpoint_drops_the_tower(self):
        # A text-only export whose config still has vision_config.
        model = tiny_model()
        model.sanitize(
            {
                "model.embed_tokens.weight": mx.zeros((1,)),
                "vision_tower.position_ids": mx.zeros((1,)),
            }
        )
        self.assertIsNone(model.vision_tower)
        names = [k for k, _ in tree_flatten(model.parameters())]
        self.assertFalse(any(k.startswith("vision") for k in names))

    def test_bf16_image_rows_are_the_features(self):
        model = tiny_model()
        model.set_dtype(mx.bfloat16)
        grid = np.array([[1, 4, 4]])
        pixels = mx.random.normal((16, 3 * 2 * 14 * 14)).astype(mx.bfloat16)
        ids = mx.array([[5] + [IMAGE] * 4 + [6]])
        embeds = model.embed_with_images(ids, pixels, grid)
        features = model.image_features(pixels, grid)
        self.assertEqual(features.dtype, mx.bfloat16)
        self.assertTrue(mx.array_equal(embeds[0, 1:5], features))

    def test_silu_activation(self):
        c = VisionConfig.from_dict({**VISION, "hidden_act": "silu"})
        self.assertEqual(c.hidden_act, "silu")
        VisionModel(c)


if __name__ == "__main__":
    unittest.main()
