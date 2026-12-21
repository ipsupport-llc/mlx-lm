# Copyright © 2026 IPSupport LLC

import base64
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models import muse_glimmer
from mlx_lm.models.muse_glimmer_vision import get_pixel_shuffle_index, pool_frames
from mlx_lm.multimodal import MuseGlimmerImageInputs, extract_videos
from mlx_lm.processors.muse_glimmer import VideoProcessor, sample_frame_indices

VIDEO = 998
IMAGE = 999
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
    "use_ij_pos_encoding": True,
    "video_compression_ratio": 4,
}


def tiny_model():
    args = muse_glimmer.ModelArgs.from_dict(
        {
            **TEXT,
            "vision_config": VISION,
            "image_token_id": IMAGE,
            "video_token_id": VIDEO,
            "out_hidden_size": 256,
            "projector_hidden_size": 96,
        }
    )
    model = muse_glimmer.Model(args)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


class TestMuseGlimmerVideo(unittest.TestCase):
    def test_frame_sampling_matches_the_reference(self):
        # vLLM's _sample_video_indices: float64 linspace, truncated.
        def ref(total, avg_fps, fps, max_frames, tp):
            n = int(total * fps / avg_fps)
            n = min(max(tp, n), max_frames, total)
            n = max(tp, (n // tp) * tp)
            return (
                np.linspace(0, total - 1, n, dtype=np.float64).astype(np.int64).tolist()
            )

        for total, avg in (
            (300, 30.0),
            (7, 25.0),
            (1801, 29.97),
            (2, 1.0),
            (5000, 60.0),
        ):
            self.assertEqual(
                sample_frame_indices(total, avg, 2.0, 600, 2),
                ref(total, avg, 2.0, 600, 2),
            )

    def test_patch_layout_and_timestamps(self):
        vp = VideoProcessor(max_video_frame_tokens=4, video_compression_ratio=4)
        # 56 = patch 14 x merge 2 x pool 2: one merged, pooled token per frame pair.
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (112, 56, 3), dtype=np.uint8) for _ in range(3)]
        patches, grid, times = vp.preprocess(frames, [0, 15, 30], 30.0)
        self.assertEqual(grid.tolist(), [2, 8, 4])  # odd count: the last frame repeated
        self.assertEqual(times, [0.0, 1.0])
        self.assertEqual(vp.tokens_per_pair(grid), 2)
        # Reference patchify: (t, tp, C, gh, p, gw, p) -> (t, gh, gw, tp, C, p, p)
        x = (np.stack(frames + [frames[-1]]).astype(np.float32) / 255 - 0.5) / 0.5
        x = x.transpose(0, 3, 1, 2).reshape(2, 2, 3, 8, 14, 4, 14)
        want = x.transpose(0, 3, 5, 1, 2, 4, 6).reshape(2 * 8 * 4, -1)
        np.testing.assert_allclose(patches, want, atol=1e-6)

    def test_pooling_is_a_block_mean_before_the_shuffle(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((2 * 4 * 8, 3)).astype(np.float32)
        pooled, grid = pool_frames(mx.array(x), np.array([[2, 4, 8]]), 2)
        self.assertEqual(grid.tolist(), [[2, 2, 4]])
        want = x.reshape(2, 2, 2, 4, 2, 3).mean(axis=(2, 4)).reshape(-1, 3)
        np.testing.assert_allclose(np.array(pooled), want, atol=1e-6)

    def test_video_features_are_pooled_image_features(self):
        model = tiny_model()
        grid = np.array([[2, 8, 12]])
        pixels = mx.random.normal((2 * 8 * 12, 3 * 2 * 14 * 14))
        feats = model.video_features(pixels, grid)
        self.assertEqual(feats.shape, (2 * 2 * 3, TEXT["hidden_size"]))
        # By hand: the tower without the merge, pooled, shuffled, merged.
        tower = model.vision_tower
        orig = get_pixel_shuffle_index
        import mlx_lm.models.muse_glimmer_vision as mv

        try:
            mv.get_pixel_shuffle_index = lambda g, m: mx.arange(
                int(np.prod(g, -1).sum())
            )
            tower.merge_size = 1
            raw = tower(pixels, grid)  # [t*h*w, C], ln_post applied, no pooling
        finally:
            mv.get_pixel_shuffle_index = orig
            tower.merge_size = 2
        pooled, pgrid = pool_frames(raw, grid, 2)
        idx = get_pixel_shuffle_index(pgrid, 2)
        x = pooled[idx]
        x = (
            x.reshape(-1, 4, x.shape[-1])
            .transpose(0, 2, 1)
            .reshape(-1, x.shape[-1] * 4)
        )
        x = model.vision_projection(model.vision_adapter(x))
        want = mx.fast.rms_norm(x, None, model.model.embed_eps)
        np.testing.assert_allclose(np.array(feats), np.array(want), atol=1e-4)

    def test_extract_videos(self):
        blob = b"\x00\x00\x00\x18ftypmp42"
        url = "data:video/mp4;base64," + base64.b64encode(blob).decode()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": url}},
                    {"type": "text", "text": "what happens?"},
                ],
            }
        ]
        self.assertEqual(extract_videos(messages), [blob])
        self.assertEqual(messages[0]["content"][0], {"type": "video"})
        with self.assertRaises(ValueError):
            extract_videos([{"role": "user", "content": [{"type": "video"}]}])
        with self.assertRaises(ValueError):
            extract_videos(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video_url",
                                "video_url": {"url": "http://x/v.mp4"},
                            }
                        ],
                    }
                ]
            )

    def test_prompt_span(self):
        import mlx_lm.multimodal as mm

        model = tiny_model()

        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) % 50 + 100 for c in text]

        ids = {
            "<|image_start|>": 1,
            "<|image_end|>": 2,
            "<|vid_start|>": 3,
            "<|vid_frame_separator|>": 4,
            "<|vid_end|>": 5,
        }
        cfg = {"video_processor": {"max_video_frame_tokens": 6, "fps": 2.0}}
        inputs = MuseGlimmerImageInputs(model, cfg, ids, Tok())
        self.assertTrue(inputs.accepts_video)
        rng = np.random.default_rng(2)
        video = [rng.integers(0, 256, (112, 168, 3), dtype=np.uint8) for _ in range(90)]

        def fake_decode(blob, pick):
            idx, size = pick(len(video), 30.0, 112, 168)
            self.assertEqual(size, (112, 168))
            return [video[i] for i in idx], idx, 30.0

        orig = mm.decode_video
        mm.decode_video = fake_decode
        try:
            prompt, embeds, key = inputs.build([7, VIDEO, 8], [], videos=[b"v"])
        finally:
            mm.decode_video = orig
        # 3 s at 2 fps: 6 frames, 3 pairs of 2 x 3 tokens (112 x 168 in 56-pixel blocks).
        self.assertEqual(prompt[:2], [7, 3])
        self.assertEqual(prompt[-2:], [5, 8])
        self.assertEqual(prompt.count(VIDEO), 3 * 6)
        self.assertEqual(prompt.count(4), 2)
        # Frames 0, 35, 71 of 90 at 30 fps start the pairs.
        stamp = Tok().encode("Time: 1.2s")
        self.assertIn(stamp, [prompt[i : i + len(stamp)] for i in range(len(prompt))])
        self.assertEqual(embeds.shape, (len(prompt), TEXT["hidden_size"]))
        self.assertEqual(len(key), len(prompt))


class TestRollbackEdges(unittest.TestCase):
    def test_rollback_at_a_ring_revolution(self):
        from mlx_lm.models.cache import RotatingKVCache

        c = RotatingKVCache(max_size=12, slack=4)
        for i in range(24):  # two full revolutions of single-token updates
            x = mx.full((1, 1, 1, 1), float(i))
            c.update_and_fetch(x, x)
        self.assertEqual(c.rollback(1), 1)
        x = mx.full((1, 1, 1, 1), 100.0)
        k, _ = c.update_and_fetch(x, x)
        # the newest token replaced the rolled-back one (23)
        vals = sorted(np.array(k).reshape(-1).tolist())
        self.assertNotIn(23.0, vals)
        self.assertIn(100.0, vals)

    def test_restored_cache_gets_its_slack_back(self):
        from mlx_lm.models.cache import RotatingKVCache, can_rollback_cache

        model = tiny_model()
        cache = model.make_cache()
        restored = [
            type(c).from_state(c.state) if c.keys is not None else c for c in cache
        ]
        for c in cache:
            if isinstance(c, RotatingKVCache):
                x = mx.zeros((1, 2, 30, 16))
                c.update_and_fetch(x, x)
        restored = [type(c).from_state(c.state) for c in cache]
        self.assertFalse(can_rollback_cache(restored, 15))
        model.restore_cache_slack(restored)
        self.assertTrue(can_rollback_cache(restored, 15))


class TestMuseGlimmerConfig(unittest.TestCase):
    def test_save_config_keeps_vision(self):
        import json
        import tempfile

        from mlx_lm.utils import save_config

        with tempfile.TemporaryDirectory() as d:
            save_config(
                {"model_type": "muse_glimmer", "vision_config": VISION},
                f"{d}/config.json",
            )
            self.assertEqual(
                json.load(open(f"{d}/config.json"))["vision_config"], VISION
            )


if __name__ == "__main__":
    unittest.main()
