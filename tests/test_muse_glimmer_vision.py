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

    def test_position_table_ij_reads_height_first(self):
        # Glimmer 1.5 (use_ij_pos_encoding): patch (h, w) reads the table at
        # (h, w), the vLLM / llama.cpp "ij" layout.
        c = VisionConfig(
            hidden_size=1,
            pos_emb_height=4,
            pos_emb_width=4,
            patch_size=1,
            patch_temporal=1,
            num_attention_heads=1,
            num_hidden_layers=1,
            use_ij_pos_encoding=True,
        )
        self.assertTrue(
            VisionConfig.from_dict(
                {**VISION, "use_ij_pos_encoding": True}
            ).use_ij_pos_encoding
        )
        pe = PatchEmbed(c)
        pe.patch_embedding.weight = mx.zeros_like(pe.patch_embedding.weight)
        pe.position_embedding_table.weight = mx.arange(16, dtype=mx.float32)[:, None]
        expected = {
            (1, 2, 4): [2.0, 3.0, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0],
            (1, 4, 2): [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5],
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


class TestMuseGlimmerImages(unittest.TestCase):

    def test_resize_keeps_aspect_under_the_cap(self):
        from mlx_lm.processors.muse_glimmer import smart_resize

        # Small enough: rounded to whole merged patches (28 px).
        self.assertEqual(smart_resize(280, 420, 28, 4096), (280, 420))
        self.assertEqual(smart_resize(300, 410, 28, 4096), (308, 420))
        # Too big: scaled down to at most max_tokens merged patches.
        h, w = smart_resize(3000, 4000, 28, 1024)
        self.assertLessEqual((h // 28) * (w // 28), 1024)
        self.assertAlmostEqual(w / h, 4 / 3, delta=0.05)
        # Never below one patch.
        self.assertEqual(smart_resize(5, 5000, 28, 1024), (28, 28 * 179))

    def test_patch_layout(self):
        from mlx_lm.processors.muse_glimmer import Processor

        proc = Processor()
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (56, 84, 3), dtype=np.uint8)
        patches, grid = proc.preprocess_image(image)
        self.assertEqual(grid.tolist(), [1, 4, 6])
        self.assertEqual(patches.shape, (24, 2 * 3 * 14 * 14))
        x = (image.astype(np.float32) / 255 - 0.5) / 0.5
        # Patch (row 1, column 2): both temporal frames are the same
        # channel-first 14x14 crop.
        crop = x[14:28, 28:42].transpose(2, 0, 1).reshape(-1)
        row = patches[1 * 6 + 2]
        np.testing.assert_allclose(row[: crop.size], crop, atol=1e-6)
        np.testing.assert_allclose(row[crop.size :], crop, atol=1e-6)

    def test_build_expands_and_fuses(self):
        import io

        from PIL import Image

        from mlx_lm.multimodal import _IMAGE_KEY_BASE, MuseGlimmerImageInputs

        model = tiny_model()
        start, end = 990, 991
        inputs = MuseGlimmerImageInputs(
            model,
            {"image_processor": {"max_image_tokens": 4096}},
            {"<|image_start|>": start, "<|image_end|>": end},
        )
        blobs = []
        for size in ((56, 84), (28, 56)):
            buf = io.BytesIO()
            pixels = np.random.default_rng(1).integers(0, 256, (*size, 3))
            Image.fromarray(pixels.astype(np.uint8)).save(buf, "PNG")
            blobs.append(buf.getvalue())
        prompt = [5, IMAGE, 7, IMAGE, 8]
        expanded, embeds, key = inputs.build(prompt, blobs)
        # 4x6 patches -> 6 tokens, 2x4 -> 2.
        self.assertEqual(
            expanded,
            [5, start] + [IMAGE] * 6 + [end, 7, start] + [IMAGE] * 2 + [end, 8],
        )
        self.assertEqual(embeds.shape, (len(expanded), TEXT["hidden_size"]))
        self.assertEqual(len(key), len(expanded))
        self.assertEqual(len({t for t in key if t >= _IMAGE_KEY_BASE}), 2)
        text = model.model.embed(mx.array(expanded))
        np.testing.assert_allclose(np.array(embeds[0]), np.array(text[0]), atol=1e-6)
        with self.assertRaises(ValueError):
            inputs.build([5, IMAGE, 8], blobs)

    def test_load_picks_glimmer_by_either_model_type(self):
        import json
        import tempfile
        from pathlib import Path

        from mlx_lm.multimodal import MuseGlimmerImageInputs, load_image_inputs

        model = tiny_model()
        with tempfile.TemporaryDirectory() as d:
            added = [
                {"content": "<|image_start|>", "id": 990},
                {"content": "<|image_end|>", "id": 991},
            ]
            (Path(d) / "tokenizer.json").write_text(json.dumps({"added_tokens": added}))
            for name in ("muse_glimmer", "muse_glimmer_text"):
                model.model_type = name
                inputs = load_image_inputs(model, d)
                self.assertIsInstance(inputs, MuseGlimmerImageInputs)
                self.assertEqual(inputs.processor.max_image_tokens, 1024)
            model.vision_tower = None
            self.assertIsNone(load_image_inputs(model, d))


if __name__ == "__main__":
    unittest.main()
