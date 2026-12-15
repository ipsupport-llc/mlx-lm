# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.models import lfm3_vl
from mlx_lm.models.lfm3_vl_vision import block_positions, from_raster, to_raster

TEXT = {
    "model_type": "lfm3",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "layer_types": ["conv", "conv", "full_attention", "conv"],
    "conv_L_cache": 3,
}
VISION = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "patch_size": 2,
    "temporal_patch_size": 2,
    "layer_types": ["conv", "full_attention", "conv"],
}


def make_model():
    args = lfm3_vl.ModelArgs(
        model_type="lfm3_vl",
        text_config=dict(TEXT),
        vision_config=dict(VISION),
        image_token_id=7,
        projector_hidden_size=40,
    )
    return lfm3_vl.Model(args)


class TestLfm3Vl(unittest.TestCase):
    def test_block_order(self):
        rows, cols = block_positions(4, 6, 2)
        # First 2 x 2 block, then the block to its right.
        self.assertEqual(rows.tolist()[:8], [0, 0, 1, 1, 0, 0, 1, 1])
        self.assertEqual(cols.tolist()[:8], [0, 1, 0, 1, 2, 3, 2, 3])
        x = mx.random.normal((2, 24, 5))
        mx.eval(x)
        self.assertTrue(mx.array_equal(from_raster(to_raster(x, 4, 6, 2), 2), x))

    def test_image_features_and_embedding(self):
        model = make_model()
        grids = [(1, 4, 6), (1, 2, 2)]
        n = sum(t * h * w for t, h, w in grids)
        pixels = mx.random.normal((n, 3 * 2 * 2 * 2))
        feats = model.image_features(pixels, grids)
        self.assertEqual(feats.shape, (6 + 1, 32))

        ids = mx.array([[1] + [7] * 6 + [2, 3] + [7] + [4]])
        embeds = model.embed_with_images(ids, pixels, grids)
        self.assertEqual(embeds.shape, (1, 11, 32))
        self.assertTrue(mx.allclose(embeds[0, 1:7], feats[:6].astype(embeds.dtype)))
        out = model(ids, input_embeddings=embeds)
        self.assertEqual(out.shape, (1, 11, 64))

    def test_sanitize(self):
        model = make_model()
        weights = {
            "model.language_model.embed_tokens.weight": mx.zeros((64, 32)),
            "model.vision_tower.layers.0.conv.spatial_conv.weight": mx.zeros(
                (32, 1, 3, 3)
            ),
            "model.multi_modal_projector.linear_1.weight": mx.zeros((40, 128)),
            "lm_head.weight": mx.zeros((64, 32)),
        }
        out = model.sanitize(weights)
        self.assertIn("language_model.model.embed_tokens.weight", out)
        self.assertEqual(
            out["vision_tower.layers.0.conv.spatial_conv.weight"].shape, (32, 3, 3, 1)
        )
        self.assertNotIn("lm_head.weight", out)
        params = {k: v.shape for k, v in tree_flatten(model.parameters())}
        for k, v in out.items():
            self.assertEqual(params[k], v.shape, k)


if __name__ == "__main__":
    unittest.main()
