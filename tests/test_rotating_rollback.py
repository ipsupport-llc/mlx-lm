# Copyright © 2026 IPSupport LLC

import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models import muse_glimmer
from mlx_lm.models.cache import RotatingKVCache, can_rollback_cache, rollback_cache

WINDOW = 8


def tiny_model():
    args = muse_glimmer.ModelArgs.from_dict(
        {
            "model_type": "muse_glimmer",
            "vocab_size": 200,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        }
    )
    model = muse_glimmer.Model(args)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


class TestRotatingRollback(unittest.TestCase):
    def test_speculative_blocks_match_a_fresh_run(self):
        # Drafted blocks are verified in one forward and the rejected tail is
        # rolled back, well past the window, as DFlash does.
        mx.random.seed(0)
        rng = np.random.default_rng(0)
        model = tiny_model()
        tokens = rng.integers(0, 200, 400).tolist()
        cache = model.make_cache()
        self.assertTrue(any(isinstance(c, RotatingKVCache) for c in cache))
        self.assertTrue(can_rollback_cache(cache, 15))
        self.assertFalse(can_rollback_cache(cache, 17))
        model(mx.array([tokens[:5]]), cache=cache)
        pos = 5
        for _ in range(120):
            k = int(rng.integers(1, 16))
            accept = int(rng.integers(1, k + 1))
            block = (
                tokens[pos : pos + accept] + rng.integers(0, 200, k - accept).tolist()
            )
            model(mx.array([block]), cache=cache)
            rollback_cache(cache, k - accept)
            pos += accept
            if rng.random() < 0.3:  # single-token steps use the in-place ring path
                model(mx.array([[tokens[pos]]]), cache=cache)
                pos += 1
            if pos > 360:
                break
        self.assertGreater(pos, 4 * (WINDOW + 16))
        got = model(mx.array([[tokens[pos]]]), cache=cache)[0, -1]
        want = model(mx.array([tokens[: pos + 1]]))[0, -1]
        # Incremental decoding alone differs from one fresh pass by ~1e-3 here;
        # a window that still sees the rejected tokens is off by ~0.5.
        np.testing.assert_allclose(np.array(got), np.array(want), atol=5e-3)

    def test_rollback_beyond_slack_is_refused(self):
        c = RotatingKVCache(max_size=12, slack=4)
        x = mx.zeros((1, 1, 20, 2))
        c.update_and_fetch(x, x)
        self.assertTrue(c.can_rollback(4))
        self.assertFalse(c.can_rollback(5))
        with self.assertRaises(ValueError):
            c.rollback(5)


if __name__ == "__main__":
    unittest.main()
