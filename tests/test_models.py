# Copyright © 2024 Apple Inc.

import copy
import importlib
import math
import tempfile
import unittest
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models import rope_utils
from mlx_lm.models.base import create_causal_mask, scaled_dot_product_attention
from mlx_lm.models.cache import (
    BatchKVCache,
    KVCache,
    QuantizedRotatingKVCache,
    RotatingKVCache,
    load_prompt_cache,
    make_prompt_cache,
    save_prompt_cache,
)
from mlx_lm.models.gated_delta import (
    gated_delta_kernel,
    gated_delta_ops,
    gated_delta_update,
)
from mlx_lm.models.ssm import ssm_attn, ssm_update


class TestModels(unittest.TestCase):

    def _on_cpu(self):
        """The rest of the test on the CPU: these compare a whole prompt
        with token by token in float32, and on the GPU MLX runs a float32
        matmul of two or more rows as tf32 by default (MLX_ENABLE_TF32; one
        row isn't) -- ~1e-3 apart, past their 1e-4 tolerances."""
        device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, device)

    def test_kv_cache(self):
        cache = KVCache()

        k = mx.ones((1, 4, 1, 32), mx.float16)
        v = mx.ones((1, 4, 1, 32), mx.float16)

        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))
        self.assertEqual(cache.offset, 1)

        k = mx.ones((1, 4, cache.step, 32), mx.float16)
        v = mx.ones((1, 4, cache.step, 32), mx.float16)
        k_up, v_up = cache.update_and_fetch(k, v)

        expected = mx.ones((1, 4, cache.step + 1, 32), mx.float16)
        self.assertTrue(mx.array_equal(k_up, expected))
        self.assertTrue(mx.array_equal(v_up, expected))
        self.assertEqual(cache.offset, cache.step + 1)

    def test_rotating_kv_cache(self):
        b, h, d = 1, 2, 32
        cache = RotatingKVCache(max_size=8)

        k = mx.random.uniform(shape=(b, h, 2, d))
        v = mx.random.uniform(shape=(b, h, 2, d))

        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))
        self.assertEqual(cache.offset, 2)

        k = mx.random.uniform(shape=(b, h, 5, d))
        v = mx.random.uniform(shape=(b, h, 5, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up[..., 2:, :], k))
        self.assertTrue(mx.array_equal(v_up[..., 2:, :], v))

        k = mx.random.uniform(shape=(b, h, 4, d))
        v = mx.random.uniform(shape=(b, h, 4, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up[..., -4:, :], k))
        self.assertTrue(mx.array_equal(v_up[..., -4:, :], v))

        idx = 0
        for _ in range(10):
            k = mx.random.uniform(shape=(b, h, 1, d))
            v = mx.random.uniform(shape=(b, h, 1, d))
            k_up, v_up = cache.update_and_fetch(k, v)
            self.assertTrue(mx.array_equal(k_up[..., idx : idx + 1, :], k))
            self.assertTrue(mx.array_equal(v_up[..., idx : idx + 1, :], v))
            idx += 1
            idx %= 8

        # Try with nonzero keep
        cache = RotatingKVCache(max_size=8, keep=2)

        # Check a large update
        k = mx.random.uniform(shape=(b, h, 20, d))
        v = mx.random.uniform(shape=(b, h, 20, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))

        # A bunch of small updates
        self.assertEqual(cache.offset, 20)
        idx = 2
        for i in range(10):
            k = mx.random.uniform(shape=(b, h, 1, d))
            v = mx.random.uniform(shape=(b, h, 1, d))
            k_up, v_up = cache.update_and_fetch(k, v)
            self.assertTrue(mx.array_equal(k_up[..., idx : idx + 1, :], k))
            self.assertTrue(mx.array_equal(v_up[..., idx : idx + 1, :], v))
            self.assertEqual(cache.offset, 21 + i)
            idx += 1
            if idx >= 8:
                idx = 2

    def test_rotating_kv_cache_chat_mode(self):
        # Test that the rotating kv cache can handle
        # alternating prompt/prefill with generation
        d = 4
        h = 2
        cache = RotatingKVCache(max_size=18)

        x = mx.random.uniform(shape=(1, h, 8, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 8)
        self.assertEqual(cache.offset, 8)

        x = mx.random.uniform(shape=(1, h, 1, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 9)
        self.assertEqual(cache.offset, 9)
        self.assertTrue(mx.allclose(x, k[..., 8:9, :]))

        x = mx.random.uniform(shape=(1, h, 2, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 11)
        self.assertEqual(cache.offset, 11)
        self.assertTrue(mx.allclose(x, k[..., 9:11, :]))

        x = mx.random.uniform(shape=(1, h, 3, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 14)
        self.assertEqual(cache.offset, 14)
        self.assertTrue(mx.allclose(x, k[..., 11:14, :]))

        x = mx.random.uniform(shape=(1, h, 6, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(cache.offset, 20)
        self.assertTrue(mx.allclose(x, k[..., -6:, :]))

        x = mx.random.uniform(shape=(1, h, 2, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(cache.offset, 22)
        self.assertTrue(mx.allclose(x, k[..., -2:, :]))

    def test_quantized_rotating_kv_cache_in_place(self):
        b, h, d = 1, 2, 64
        cache = QuantizedRotatingKVCache(max_size=8, keep=0, group_size=32, bits=8)

        # Fill partially (in-place path)
        k = mx.random.normal(shape=(b, h, 1, d))
        v = mx.random.normal(shape=(b, h, 1, d))
        qk, qv = cache.update_and_fetch(k, v)
        self.assertEqual(qk[0].shape[2], 1)
        self.assertEqual(cache.offset, 1)

        # Fill up to max_size
        for _ in range(7):
            k = mx.random.normal(shape=(b, h, 1, d))
            v = mx.random.normal(shape=(b, h, 1, d))
            qk, qv = cache.update_and_fetch(k, v)

        self.assertEqual(cache.offset, 8)
        self.assertEqual(qk[0].shape[2], 8)

        # Continue past max_size (rotation)
        k_rot = mx.random.normal(shape=(b, h, 1, d))
        v_rot = mx.random.normal(shape=(b, h, 1, d))
        qk, qv = cache.update_and_fetch(k_rot, v_rot)
        self.assertEqual(cache.offset, 9)
        # Buffer stays at max_size
        self.assertEqual(qk[0].shape[2], 8)

        # Verify the rotated token actually landed at position keep=0
        # by dequantizing and comparing against the known written value.
        mx.eval(qk[0], qk[1], qk[2])
        dq_k = mx.dequantize(*qk, group_size=cache.group_size, bits=cache.bits)
        self.assertTrue(
            mx.allclose(dq_k[..., 0, :], k_rot[..., 0, :], atol=0.1).item(),
            "Rotated token at position 0 should match the most recently written key",
        )

        # Check bits and group_size are set (for SDPA dispatch)
        self.assertEqual(cache.bits, 8)
        self.assertEqual(cache.group_size, 32)

    def test_quantized_rotating_kv_cache_concat(self):
        b, h, d = 1, 2, 64
        cache = QuantizedRotatingKVCache(max_size=8, keep=2, group_size=32, bits=8)

        # Large initial prefill (concat path)
        k = mx.random.normal(shape=(b, h, 20, d))
        v = mx.random.normal(shape=(b, h, 20, d))
        qk, qv = cache.update_and_fetch(k, v)
        self.assertEqual(cache.offset, 20)
        # Stored data should be trimmed to at most max_size + S - 1
        self.assertLessEqual(qk[0].shape[2], 8 + 20 - 1)

        # Second multi-token update (concat path)
        k2 = mx.random.normal(shape=(b, h, 5, d))
        v2 = mx.random.normal(shape=(b, h, 5, d))
        qk2, qv2 = cache.update_and_fetch(k2, v2)
        self.assertEqual(cache.offset, 25)
        self.assertLessEqual(qk2[0].shape[2], 8 + 5 - 1)

        # Verify the last written tokens are recoverable after dequantization
        mx.eval(qk2[0], qk2[1], qk2[2])
        dq_k2 = mx.dequantize(*qk2, group_size=cache.group_size, bits=cache.bits)
        self.assertTrue(
            mx.allclose(dq_k2[..., -5:, :], k2, atol=0.1).item(),
            "Last 5 tokens in concat-path cache should match written keys within quantization tolerance",
        )

    def test_quantized_rotating_kv_cache_keep(self):
        b, h, d = 1, 2, 64
        keep = 2
        cache = QuantizedRotatingKVCache(max_size=8, keep=keep, group_size=32, bits=8)
        atol = 0.1

        # Write the sink tokens first -- these must never be evicted
        sink_k = mx.random.normal(shape=(b, h, keep, d))
        sink_v = mx.random.normal(shape=(b, h, keep, d))
        cache.update_and_fetch(sink_k, sink_v)
        mx.eval(sink_k, sink_v)

        # Fill to max_size then keep rotating (12 more tokens, well past max_size=8)
        for _ in range(12):
            k = mx.random.normal(shape=(b, h, 1, d))
            v = mx.random.normal(shape=(b, h, 1, d))
            qk, qv = cache.update_and_fetch(k, v)

        self.assertEqual(cache.offset, 14)  # 2 sink + 12 generated
        self.assertEqual(cache.size(), 8)  # capped at max_size

        # Verify sink tokens at positions 0..keep-1 are still the originals
        mx.eval(qk[0], qk[1], qk[2])
        dq_k = mx.dequantize(*qk, group_size=cache.group_size, bits=cache.bits)
        self.assertTrue(
            mx.allclose(dq_k[..., :keep, :], sink_k, atol=atol).item(),
            "Sink tokens (keep positions) must not be overwritten during rotation",
        )

    def test_quantized_rotating_kv_cache_wraparound(self):
        b, h, d = 1, 2, 64
        keep = 2
        max_size = 8
        cache = QuantizedRotatingKVCache(
            max_size=max_size, keep=keep, group_size=32, bits=8
        )
        atol = 0.1

        # Write sink tokens
        sink_k = mx.random.normal(shape=(b, h, keep, d))
        cache.update_and_fetch(sink_k, sink_k)

        # Fill the rest of the buffer exactly (max_size - keep = 6 tokens)
        for _ in range(max_size - keep):
            k = mx.random.normal(shape=(b, h, 1, d))
            cache.update_and_fetch(k, k)

        # At this point _idx == max_size; the next write should wrap to keep
        self.assertEqual(cache._idx, max_size)

        # Write the wraparound token
        k_wrap = mx.random.normal(shape=(b, h, 1, d))
        qk, _ = cache.update_and_fetch(k_wrap, k_wrap)
        mx.eval(qk[0], qk[1], qk[2])

        # _idx should now be keep+1 (wrapped and advanced one)
        self.assertEqual(cache._idx, keep + 1)

        # The token at position `keep` must be the newly written one
        dq_k = mx.dequantize(*qk, group_size=cache.group_size, bits=cache.bits)
        self.assertTrue(
            mx.allclose(dq_k[..., keep : keep + 1, :], k_wrap, atol=atol).item(),
            "After wraparound, token at position `keep` must hold the newly written value",
        )

        # Sink tokens at 0..keep-1 must be unchanged
        self.assertTrue(
            mx.allclose(dq_k[..., :keep, :], sink_k, atol=atol).item(),
            "Sink tokens must survive wraparound",
        )

    def test_rotating_kv_cache_to_quantized(self):
        b, h, d = 1, 2, 64
        group_size = 32
        bits = 8

        rot_cache = RotatingKVCache(max_size=16, keep=2)

        # Prefill with multi-token prompt (offset < max_size, no rotation yet)
        k = 1e-1 * mx.random.normal(shape=(b, h, 12, d))
        v = 1e-1 * mx.random.normal(shape=(b, h, 12, d))
        rot_cache.update_and_fetch(k, v)

        # Must not raise NotImplementedError
        qrot_cache = rot_cache.to_quantized(group_size=group_size, bits=bits)

        self.assertIsInstance(qrot_cache, QuantizedRotatingKVCache)
        self.assertEqual(qrot_cache.max_size, rot_cache.max_size)
        self.assertEqual(qrot_cache.keep, rot_cache.keep)
        self.assertEqual(qrot_cache.offset, rot_cache.offset)
        self.assertEqual(qrot_cache._idx, rot_cache._idx)
        self.assertEqual(qrot_cache.group_size, group_size)
        self.assertEqual(qrot_cache.bits, bits)
        self.assertEqual(len(qrot_cache.keys), 3)
        self.assertEqual(len(qrot_cache.values), 3)

        # Continued generation must work and advance offset correctly
        k_new = 1e-1 * mx.random.normal(shape=(b, h, 1, d))
        v_new = 1e-1 * mx.random.normal(shape=(b, h, 1, d))
        qk, qv = qrot_cache.update_and_fetch(k_new, v_new)
        self.assertEqual(qrot_cache.offset, 13)
        self.assertEqual(len(qk), 3)

    def test_rotating_kv_cache_to_quantized_empty(self):
        rot_cache = RotatingKVCache(max_size=16, keep=0)
        qrot_cache = rot_cache.to_quantized(group_size=64, bits=4)
        self.assertIsInstance(qrot_cache, QuantizedRotatingKVCache)
        self.assertIsNone(qrot_cache.keys)

        # state property must not crash on an empty cache
        state = qrot_cache.state
        self.assertIsNone(state[0])
        self.assertIsNone(state[1])

    def test_maybe_quantize_kv_cache_rotating(self):
        # Verify maybe_quantize_kv_cache converts RotatingKVCache when kv_bits is set
        b, h, d = 1, 2, 64
        cache_list = [RotatingKVCache(max_size=32, keep=0) for _ in range(2)]

        # Populate past the quantized_kv_start threshold
        for c in cache_list:
            k = mx.random.normal(shape=(b, h, 10, d))
            v = mx.random.normal(shape=(b, h, 10, d))
            c.update_and_fetch(k, v)

        maybe_quantize_kv_cache(
            cache_list,
            quantized_kv_start=5,
            kv_group_size=32,
            kv_bits=8,
        )

        for c in cache_list:
            self.assertIsInstance(c, QuantizedRotatingKVCache)

    def test_quantized_rotating_kv_cache_save_load(self):
        b, h, d = 1, 2, 64
        group_size, bits = 32, 8

        cache = QuantizedRotatingKVCache(
            max_size=16, keep=2, group_size=group_size, bits=bits
        )

        # Fill with data so rotation has started
        for _ in range(20):
            k = mx.random.normal(shape=(b, h, 1, d))
            cache.update_and_fetch(k, k)
        mx.eval(cache.keys[0])

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name

        save_prompt_cache(path, [cache])
        [loaded] = load_prompt_cache(path)

        self.assertIsInstance(loaded, QuantizedRotatingKVCache)
        self.assertEqual(loaded.offset, cache.offset)
        self.assertEqual(loaded._idx, cache._idx)
        self.assertEqual(loaded.max_size, cache.max_size)
        self.assertEqual(loaded.keep, cache.keep)
        self.assertEqual(loaded.group_size, cache.group_size)
        self.assertEqual(loaded.bits, cache.bits)

        # Continue generating after load -- must not crash and shape must be valid
        k_new = mx.random.normal(shape=(b, h, 1, d))
        qk, qv = loaded.update_and_fetch(k_new, k_new)
        mx.eval(qk[0])
        self.assertEqual(qk[0].shape[2], cache.max_size)
        self.assertEqual(loaded.offset, cache.offset + 1)

    def test_quantized_rotating_kv_cache_temporal_reorder_after_rotation(self):
        b, h, d = 1, 2, 64
        keep = 2
        max_size = 8
        group_size = 32
        bits = 8
        atol = 0.1
        cache = QuantizedRotatingKVCache(
            max_size=max_size, keep=keep, group_size=group_size, bits=bits
        )

        # In-place writes until rotation has happened (_idx has wrapped back to keep)
        for _ in range(max_size + 1):
            k = mx.random.normal(shape=(b, h, 1, d)).astype(mx.float16)
            cache.update_and_fetch(k, k)

        self.assertGreater(cache.offset, max_size)
        self.assertLess(cache._idx, max_size)

        # Multi-token concat triggers _temporal_order (rotated branch)
        k_new = mx.random.normal(shape=(b, h, 3, d)).astype(mx.float16)
        v_new = mx.random.normal(shape=(b, h, 3, d)).astype(mx.float16)
        qk, qv = cache.update_and_fetch(k_new, v_new)
        mx.eval(qk[0], qk[1], qk[2], qv[0], qv[1], qv[2])

        dq_k = mx.dequantize(*qk, group_size=group_size, bits=bits)
        dq_v = mx.dequantize(*qv, group_size=group_size, bits=bits)

        self.assertTrue(mx.allclose(dq_k[..., -3:, :], k_new, atol=atol).item())
        self.assertTrue(mx.allclose(dq_v[..., -3:, :], v_new, atol=atol).item())

    def test_quantized_rotating_kv_cache_keys_not_values(self):
        b, h, d = 1, 2, 64
        max_size = 8
        group_size = 32
        bits = 8
        atol = 0.1

        for path_name, n_tokens in [("concat", 5), ("in_place", 1)]:
            cache = QuantizedRotatingKVCache(
                max_size=max_size, keep=0, group_size=group_size, bits=bits
            )

            k = mx.ones((b, h, n_tokens, d), dtype=mx.float16)
            v = -mx.ones((b, h, n_tokens, d), dtype=mx.float16)
            qk, qv = cache.update_and_fetch(k, v)
            mx.eval(qk[0], qk[1], qk[2], qv[0], qv[1], qv[2])

            dq_k = mx.dequantize(*qk, group_size=group_size, bits=bits)
            dq_v = mx.dequantize(*qv, group_size=group_size, bits=bits)

            self.assertTrue(
                mx.allclose(dq_k, mx.ones_like(dq_k), atol=atol).item(),
                f"[{path_name}] keys cross-wired with values",
            )
            self.assertTrue(
                mx.allclose(dq_v, -mx.ones_like(dq_v), atol=atol).item(),
                f"[{path_name}] values cross-wired with keys",
            )

    def test_causal_mask_padding(self):
        right_padding = mx.array([2, 1, 0])
        mask = create_causal_mask(3, right_padding=right_padding)

        causal_mask = create_causal_mask(3)
        self.assertTrue(
            mx.array_equal(mask[0, 0], causal_mask & mx.array([True, False, False]))
        )
        self.assertTrue(
            mx.array_equal(mask[1, 0], causal_mask & mx.array([True, True, False]))
        )
        self.assertTrue(mx.array_equal(mask[2, 0], causal_mask))

        left_padding = mx.array([2, 1, 0])
        mask = create_causal_mask(3, left_padding=left_padding)

        self.assertTrue(
            mx.array_equal(mask[0, 0], causal_mask & mx.array([False, False, True]))
        )
        self.assertTrue(
            mx.array_equal(mask[1, 0], causal_mask & mx.array([False, True, True]))
        )
        self.assertTrue(mx.array_equal(mask[2, 0], causal_mask))

    def test_mask_with_window(self):
        mask = create_causal_mask(5, 0, window_size=3)
        expected_sums = mx.array([1, 2, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

        mask = create_causal_mask(5, 1, window_size=3)
        self.assertEqual(mask.shape, (5, 6))
        expected_sums = mx.array([2, 3, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

        mask = create_causal_mask(5, 2, window_size=3)
        self.assertEqual(mask.shape, (5, 7))
        expected_sums = mx.array([3, 3, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

    def test_llama_model_sliding_attention(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            sliding_window=4,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            tie_word_embeddings=False,
            rope_theta=10000.0,
        )
        model = llama.Model(args)

        tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        out = model(tokens)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 5, args.vocab_size))

        caches = model.make_cache()
        self.assertIsInstance(caches[0], KVCache)
        self.assertIsInstance(caches[1], RotatingKVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)

        caches = model.make_cache()
        step = model(tokens[:, :2], cache=caches)
        mx.eval(step)
        step = model(tokens[:, 2:3], cache=caches)
        mx.eval(step)
        self.assertEqual(caches[0].offset, 3)
        self.assertEqual(caches[1].offset, 3)

    def test_rope(self):
        rope = rope_utils.initialize_rope(32, base=100, traditional=False)
        self.assertTrue(isinstance(rope, nn.RoPE))

        rope = rope_utils.initialize_rope(
            32,
            base=100,
            traditional=False,
            scaling_config={"rope_type": "linear", "factor": 10.0},
        )
        self.assertTrue(isinstance(rope, nn.RoPE))

        rope = rope_utils.initialize_rope(
            32,
            base=100,
            traditional=False,
            scaling_config={"rope_type": "llama3", "factor": 2.0},
        )
        self.assertTrue(isinstance(rope, rope_utils.Llama3RoPE))

        rope = rope_utils.initialize_rope(
            16,
            base=100.0,
            traditional=False,
            scaling_config={
                "rope_type": "proportional",
                "partial_rotary_factor": 0.5,
            },
        )
        self.assertTrue(isinstance(rope, rope_utils.ProportionalRoPE))
        expected_freqs = 100.0 ** (mx.arange(0, 8, 2, dtype=mx.float32) / 16)
        self.assertTrue(mx.allclose(rope._freqs[:4], expected_freqs))
        self.assertTrue(mx.all(mx.isinf(rope._freqs[4:])))

        x = mx.arange(16, dtype=mx.float32).reshape(1, 1, 1, 16)
        y = rope(x, offset=1)
        expected_rotated = mx.fast.rope(
            mx.concatenate([x[..., :4], x[..., 8:12]], axis=-1),
            8,
            traditional=False,
            base=None,
            scale=1.0,
            offset=1,
            freqs=expected_freqs,
        )
        expected = mx.concatenate(
            [
                expected_rotated[..., :4],
                x[..., 4:8],
                expected_rotated[..., 4:],
                x[..., 12:],
            ],
            axis=-1,
        )
        mx.eval(y, expected)
        self.assertTrue(mx.allclose(y, expected))

    def test_su_scaled_rope_no_mutation(self):
        rope = rope_utils.SuScaledRoPE(
            dims=8,
            max_position_embeddings=131072,
            original_max_position_embeddings=4096,
            long_factor=[1.0] * 4,
        )
        x = mx.ones((1, 2, 4, 8))
        rope(x)
        mx.eval(x)
        self.assertTrue((x == 1).all())

    def test_yarn_rope_no_mutation(self):
        rope = rope_utils.YarnRoPE(
            dims=8,
            scaling_factor=2.0,
            mscale=1.0,
            mscale_all_dim=0,
        )
        x = mx.ones((1, 2, 4, 8))
        rope(x)
        mx.eval(x)
        self.assertTrue((x == 1).all())

    def test_quantized_sdpa(self):
        cache = KVCache()

        k = 1e-1 * mx.random.normal(shape=(1, 1, 256, 32))
        v = 1e-1 * mx.random.normal(shape=(1, 1, 256, 32))

        cache.update_and_fetch(k, v)
        quant_cache = cache.to_quantized(group_size=32, bits=8)

        k = 1e-1 * mx.random.normal(shape=(1, 1, 1, 32))
        v = 1e-1 * mx.random.normal(shape=(1, 1, 1, 32))

        k_up, v_up = cache.update_and_fetch(k, v)
        qk_up, qv_up = quant_cache.update_and_fetch(k, v)

        q = 1e-1 * mx.random.normal(shape=(1, 4, 257, 32))

        mask = "causal"
        out = scaled_dot_product_attention(
            q,
            k_up,
            v_up,
            cache=cache,
            mask=mask,
            scale=1.0,
        )
        qout = scaled_dot_product_attention(
            q,
            qk_up,
            qv_up,
            cache=quant_cache,
            mask=mask,
            scale=1.0,
        )
        self.assertTrue(mx.allclose(out, qout, rtol=1e-2, atol=1e-2))

    def test_quantized_sdpa_gqa_batched_mask(self):
        # Regression test: quantized SDPA with grouped-query attention and a
        # batched (B >= 2) padding mask used to crash with a broadcast error
        # because the mask lacked the n_repeats axis introduced by the GQA
        # reshape of the scores.
        B, n_q_heads, n_kv_heads, L, D = 2, 8, 2, 16, 32

        cache = KVCache()
        k = 1e-1 * mx.random.normal(shape=(B, n_kv_heads, L, D))
        v = 1e-1 * mx.random.normal(shape=(B, n_kv_heads, L, D))
        k_up, v_up = cache.update_and_fetch(k, v)
        quant_cache = cache.to_quantized(group_size=32, bits=8)
        qk_up, qv_up = quant_cache.keys_and_values()

        q = 1e-1 * mx.random.normal(shape=(B, n_q_heads, L, D))

        # Batched padding mask, shape (B, 1, L, L), as produced by BatchKVCache.
        mask = mx.ones((B, 1, L, L), dtype=mx.bool_)
        mask[1, :, :, L // 2 :] = False

        out = scaled_dot_product_attention(
            q, k_up, v_up, cache=cache, mask=mask, scale=1.0
        )
        qout = scaled_dot_product_attention(
            q, qk_up, qv_up, cache=quant_cache, mask=mask, scale=1.0
        )
        mx.eval(out, qout)
        self.assertEqual(qout.shape, (B, n_q_heads, L, D))
        self.assertTrue(mx.all(mx.isfinite(qout)).item())
        self.assertTrue(mx.allclose(out, qout, rtol=1e-2, atol=1e-2))

    def _k2_horizon_args(self, **overrides):
        from mlx_lm.models import k2_horizon

        config = dict(
            model_type="k2_horizon",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=1000,
            rms_norm_eps=1e-6,
            max_position_embeddings=512,
            rope_theta=10000.0,
            num_experts=0,
            num_experts_per_tok=0,
            moe_intermediate_size=0,
            mlp_only_layers=[0, 1, 2, 3],
            num_shared_experts=0,
            mova_num_experts=0,
            mova_num_experts_per_tok=0,
            attention_bias=False,
            query_key_norm=False,
            layernorm_num_groups=1,
            rope_parameters=None,
            use_sliding_window=False,
            tie_word_embeddings=False,
        )
        config.update(overrides)
        return k2_horizon.ModelArgs(**config)

    def test_k2_horizon(self):
        from mlx_lm.models import k2_horizon

        args = self._k2_horizon_args()
        model = k2_horizon.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def model_test_runner(self, model, model_type, vocab_size, num_layers):
        self.assertEqual(len(model.layers), num_layers)
        self.assertEqual(model.model_type, model_type)

        for t in [mx.float32, mx.float16]:
            model.update(tree_map(lambda p: p.astype(t), model.parameters()))

            inputs = mx.array([[0, 1]])
            outputs = model(inputs)
            self.assertEqual(outputs.shape, (1, 2, vocab_size))
            self.assertEqual(outputs.dtype, t)

            cache = make_prompt_cache(model)
            outputs = model(inputs, cache=cache)
            self.assertEqual(outputs.shape, (1, 2, vocab_size))
            self.assertEqual(outputs.dtype, t)

            outputs = model(mx.argmax(outputs[0, -1:, :], keepdims=True), cache=cache)
            self.assertEqual(outputs.shape, (1, 1, vocab_size))
            self.assertEqual(outputs.dtype, t)

        # Test batch size > 1
        inputs = mx.array([[0, 1], [2, 3]])
        outputs = model(inputs)
        self.assertEqual(outputs.shape, (2, 2, vocab_size))

        # Make sure the model can be copied / pickled
        copy.deepcopy(model)

    @unittest.skipIf(
        not mx.metal.is_available(), "Global scale is only supported on Metal backend"
    )
    def test_switch_linear_global_scale(self):
        from mlx_lm.models.switch_layers import SwitchLinear
        from mlx_lm.utils import dequantize_model

        mx.random.seed(0)
        E, N, K = 8, 128, 256
        layer = SwitchLinear(K, N, E, bias=False)
        # Scale the experts apart so a mixed up scale shows in the output.
        layer.weight = layer.weight * mx.array(
            [[1, 2, 4, 8][e % 4] for e in range(E)], mx.float32
        ).reshape((E, 1, 1))

        ql = layer.to_quantized(group_size=16, bits=4, mode="nvfp4", global_scale=True)
        self.assertEqual(ql.global_scale.shape, (E,))
        self.assertEqual(ql.global_scale.dtype, mx.float32)

        x = mx.random.normal((16, 1, K))
        indices = mx.random.randint(0, E, (16,))
        w_hat = mx.stack(
            [
                mx.dequantize(
                    ql.weight[e],
                    ql.scales[e],
                    mode="nvfp4",
                    global_scale=ql.global_scale[e],
                    dtype=x.dtype,
                )
                for e in range(E)
            ]
        )
        expected = x @ w_hat[indices].swapaxes(-1, -2)
        self.assertTrue(mx.allclose(ql(x, indices), expected, atol=1e-4))

        # dequantize_model applies each expert's scale.
        holder = nn.Module()
        holder.layer = ql
        weight = dequantize_model(holder).layer.weight.astype(mx.float32)
        self.assertTrue(mx.allclose(weight, w_hat, rtol=1e-2, atol=1e-6))

        # Without it the layer keeps the plain nvfp4 parameters
        self.assertNotIn(
            "global_scale",
            layer.to_quantized(group_size=16, bits=4, mode="nvfp4", global_scale=False),
        )
        with self.assertRaises(ValueError):
            layer.to_quantized(group_size=32, bits=4, mode="mxfp4", global_scale=True)

    def left_padding_test_runner(self, model):
        # A prompt run on its own must produce the same logits as the same
        # prompt run as a shorter, left-padded member of a batch, both for
        # the prefill and for a subsequent decode step.
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        short = [5, 6, 7]
        long = [11, 12, 13, 14, 15, 16]
        pad = len(long) - len(short)

        cache = make_prompt_cache(model)
        single = model(mx.array([short]), cache=cache)[0, -1]
        next_tok = mx.argmax(single)
        single_next = model(next_tok.reshape(1, 1), cache=cache)[0, -1]

        batch_cache = [
            BatchKVCache(left_padding=[pad, 0]) for _ in make_prompt_cache(model)
        ]
        batch = mx.array([[0] * pad + short, long])
        batched = model(batch, cache=batch_cache)[0, -1]
        next_toks = mx.array([[next_tok.item()], [0]])
        batched_next = model(next_toks, cache=batch_cache)[0, -1]

        self.assertTrue(mx.allclose(single, batched, rtol=1e-4, atol=1e-4))
        self.assertTrue(mx.allclose(single_next, batched_next, rtol=1e-4, atol=1e-4))

    def test_bailing_moe_v3(self):
        from dataclasses import replace

        from mlx_lm import utils
        from mlx_lm.models import bailing_moe_v3
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear

        args = bailing_moe_v3.ModelArgs(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            n_group=2,
            topk_group=1,
            layer_group_size=4,
            head_dim=32,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=32,
        )
        model = bailing_moe_v3.Model(args)
        model.eval()
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        flash_args = replace(args, q_lora_rank=None)
        flash_model = bailing_moe_v3.Model(flash_args)
        flash_model.eval()
        self.assertIsInstance(flash_model.layers[3].attention.q_proj, nn.Linear)
        self.model_test_runner(
            flash_model,
            flash_args.model_type,
            flash_args.vocab_size,
            flash_args.num_hidden_layers,
        )

        fp8_model, _ = utils.quantize_model(
            bailing_moe_v3.Model(args),
            {},
            group_size=None,
            bits=None,
            mode="mxfp8",
        )
        kda = fp8_model.layers[0].attention
        mla = fp8_model.layers[3].attention
        self.assertIsInstance(kda.q_proj, nn.QuantizedLinear)
        self.assertIsInstance(kda.g_proj, nn.QuantizedLinear)
        self.assertIsInstance(kda.b_proj, nn.Linear)
        self.assertIsInstance(
            fp8_model.layers[1].mlp.switch_mlp.gate_proj,
            QuantizedSwitchLinear,
        )
        self.assertIsInstance(fp8_model.model.word_embeddings, nn.Embedding)
        self.assertIsInstance(fp8_model.lm_head, nn.Linear)
        for projection in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "g_proj"):
            self.assertIsInstance(getattr(mla, projection), nn.Linear)
        for projection in ("embed_q", "unembed_out"):
            self.assertIsInstance(getattr(mla, projection), bailing_moe_v3.MultiLinear)

        base_scale = (args.qk_nope_head_dim + args.qk_rope_head_dim) ** -0.5
        self.assertAlmostEqual(model.layers[3].attention.scale, base_scale)
        yarn_args = replace(
            args,
            rope_scaling={"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 1.0},
        )
        s = 0.1 * math.log(40.0) + 1.0
        self.assertAlmostEqual(
            bailing_moe_v3.Model(yarn_args).layers[3].attention.scale,
            base_scale * s * s,
        )
        # these must leave the scale alone
        for rs in (
            {"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 0},
            {"rope_type": "yarn", "factor": 1.0, "mscale_all_dim": 1.0},
            {"rope_type": "default", "factor": 40.0, "mscale_all_dim": 1.0},
        ):
            self.assertAlmostEqual(
                bailing_moe_v3.Model(replace(args, rope_scaling=rs))
                .layers[3]
                .attention.scale,
                base_scale,
            )

    def test_gear(self):
        from mlx_lm.models import gear

        args = gear.ModelArgs(
            model_type="gear",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=16,
            rms_norm_eps=1e-6,
            vocab_size=100,
            layer_types=[
                "sliding_attention",
                "conv_mixer",
                "full_attention",
                "conv_mixer",
            ],
            sliding_window=4,
            conv_L_cache=3,
            rope_theta=10000,
            rope_local_base_freq=1000,
        )
        model = gear.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_llama(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = llama.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_lfm3(self):
        from mlx_lm.models import lfm3

        args = lfm3.ModelArgs.from_dict(
            {
                "model_type": "lfm3",
                "vocab_size": 10_000,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "norm_eps": 1e-5,
                "conv_bias": False,
                "conv_L_cache": 7,
                "layer_types": ["conv", "full_attention", "conv", "sliding_attention"],
                "sliding_window": 16,
                "rope_parameters": {
                    "full_attention": {"rope_theta": 1e6, "partial_rotary_factor": 0.5},
                    "sliding_attention": {"rope_theta": 1e4},
                },
            }
        )
        model = lfm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_dory(self):
        from mlx_lm.models import dory

        args = dory.ModelArgs(
            model_type="dory",
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            sliding_window=16,
            n_input_layers=4,
            n_recurrent_layers=8,
            n_output_layers=4,
            n_recurrent_loops=2,
        )
        model = dory.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_dory_sliding_window_cache(self):
        from mlx.utils import tree_map_with_path

        from mlx_lm.models import dory
        from mlx_lm.models.cache import RotatingKVCache

        args = dory.ModelArgs(
            model_type="dory",
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            sliding_window=8,
            n_input_layers=4,
            n_recurrent_layers=8,
            n_output_layers=4,
        )
        # A single sliding-window attention layer: chunked prefill followed by
        # token-by-token decoding past the window must match one full pass.
        # Seed before building the layer, and set the scale parameters as a
        # checkpoint stores them (multiples of initializer_range): left at ones,
        # attention is so sharp that float32 rounding can exceed the tolerance.
        mx.random.seed(0)
        attn = dory.DoryAttention(args, sliding=True)
        attn.update(
            tree_map_with_path(
                lambda p, v: (
                    mx.full(v.shape, args.initializer_range)
                    if p.split(".")[-1] in ("sqk", "s_gate")
                    else v
                ),
                attn.parameters(),
            )
        )
        x = mx.random.normal((1, 40, args.hidden_size)) * 0.1
        expected = attn(x)

        cache = RotatingKVCache(max_size=args.sliding_window)
        outs = [attn(x[:, :13], cache), attn(x[:, 13:30], cache)]
        outs += [attn(x[:, i : i + 1], cache) for i in range(30, 40)]
        out = mx.concatenate(outs, axis=1)
        self.assertTrue(mx.allclose(out, expected, rtol=1e-3, atol=1e-3))

    def _dory_tiny_args(self, **kw):
        from mlx_lm.models import dory

        return dory.ModelArgs(
            model_type="dory",
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            n_input_layers=4,
            n_recurrent_layers=8,
            n_output_layers=4,
            **kw,
        )

    def test_dory_last_loop_cache_types(self):
        from mlx_lm.models import dory
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        args = self._dory_tiny_args(
            sliding_window=8, n_recurrent_loops=2, recurrent_kv_cache_mode="last_loop"
        )
        model = dory.Model(args)
        plan, _ = model._cache_plan()
        cache = model.make_cache()
        lo, hi = args.n_input_layers, args.n_input_layers + args.n_recurrent_layers
        for (i, _), idx in plan.items():
            sliding = args.layer_types[i] == "sliding_attention"
            if sliding and not lo <= i < hi:
                self.assertIsInstance(cache[idx], RotatingKVCache)
            else:
                self.assertIs(type(cache[idx]), KVCache)

        args = self._dory_tiny_args(
            sliding_window=8, n_recurrent_loops=2, recurrent_kv_cache_mode="per_loop"
        )
        model = dory.Model(args)
        plan, _ = model._cache_plan()
        cache = model.make_cache()
        for (i, _), idx in plan.items():
            if args.layer_types[i] == "sliding_attention":
                self.assertIsInstance(cache[idx], RotatingKVCache)
            else:
                self.assertIs(type(cache[idx]), KVCache)

    def test_dory_last_loop_past_window(self):
        from mlx.utils import tree_map_with_path

        from mlx_lm.models import dory
        from mlx_lm.models.cache import KVCache

        def run(mode, full_kv=False):
            args = self._dory_tiny_args(
                sliding_window=8, n_recurrent_loops=2, recurrent_kv_cache_mode=mode
            )
            mx.random.seed(0)
            model = dory.Model(args)
            # Scale parameters as stored in a checkpoint (multiples of
            # initializer_range); all-ones would make attention extremely sharp.
            names = {"sqk", "s_gate", "suv_gate", "suv_up", "attn_alpha"}
            names |= {"mlp_alpha", "logit_scale"}
            std = args.initializer_range
            model.update(
                tree_map_with_path(
                    lambda p, v: (
                        mx.full(v.shape, std) if p.split(".")[-1] in names else v
                    ),
                    model.parameters(),
                )
            )
            inputs = mx.random.randint(0, args.vocab_size, (1, 40))
            expected = model(inputs)
            cache = model.make_cache()
            if full_kv:
                cache = [KVCache() for _ in cache]
            # Chunked prefill, then token-by-token decoding well past the window.
            outs = [model(inputs[:, i : i + 5], cache=cache) for i in range(0, 30, 5)]
            outs += [model(inputs[:, i : i + 1], cache=cache) for i in range(30, 40)]
            return mx.concatenate(outs, axis=1), expected

        # per_loop: the cached run matches one full uncached pass.
        out, expected = run("per_loop")
        self.assertTrue(mx.allclose(out, expected, rtol=1e-3, atol=1e-3))

        # last_loop keeps only the last loop's keys/values for the recurrent
        # layers (by design), so compare its cache layout with an all-KVCache
        # cache: rotating caches on the non-recurrent sliding layers must give
        # the same outputs past the window (the mask enforces the window).
        out, _ = run("last_loop")
        ref, _ = run("last_loop", full_kv=True)
        self.assertTrue(mx.allclose(out, ref, rtol=1e-4, atol=1e-4))

    def test_dory_last_loop_batch_cache(self):
        from mlx.utils import tree_map_with_path

        from mlx_lm.models import dory
        from mlx_lm.models.cache import BatchKVCache, KVCache

        def run(use_batch_cache):
            args = self._dory_tiny_args(
                sliding_window=8,
                n_recurrent_loops=2,
                recurrent_kv_cache_mode="last_loop",
            )
            mx.random.seed(0)
            model = dory.Model(args)
            names = {"sqk", "s_gate", "suv_gate", "suv_up", "attn_alpha"}
            names |= {"mlp_alpha", "logit_scale"}
            std = args.initializer_range
            model.update(
                tree_map_with_path(
                    lambda p, v: (
                        mx.full(v.shape, std) if p.split(".")[-1] in names else v
                    ),
                    model.parameters(),
                )
            )
            inputs = mx.random.randint(0, args.vocab_size, (1, 40))
            cache = model.make_cache()
            if use_batch_cache:
                # As BatchGenerator substitutes for batched decoding: a
                # single-row BatchKVCache, which tracks its write cursor in
                # `_idx` separately from `offset`.
                cache = [
                    BatchKVCache(left_padding=[0]) if type(c) is KVCache else c
                    for c in cache
                ]
            outs = [model(inputs[:, i : i + 5], cache=cache) for i in range(0, 30, 5)]
            outs += [model(inputs[:, i : i + 1], cache=cache) for i in range(30, 40)]
            return mx.concatenate(outs, axis=1)

        # A single-row BatchKVCache must rewind the same way plain KVCache
        # does between loops in last_loop mode.
        self.assertTrue(mx.allclose(run(False), run(True), rtol=1e-4, atol=1e-4))

    def test_dory_sanitize_fuses_split_checkpoint_weights(self):
        from mlx_lm.models import dory

        args = self._dory_tiny_args()
        mx.random.seed(0)
        model = dory.Model(args)
        params = dict(tree_flatten(model.parameters()))

        H, K, d = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        I = args.intermediate_size
        n_qk, n_v = (H + K) * d, K * d

        # The real checkpoint stores q/k/v/g and gate/up as separate
        # tensors; sanitize() fuses them into qkvg_proj/gate_up_proj.
        # Split a fused model's own weights back apart and feed them
        # through sanitize() to check it reassembles them in the exact
        # [q|k|v|g] / [gate|up] order DoryAttention/DoryMLP expect.
        split = {}
        for k, v in params.items():
            if k.endswith(".mixer.qkvg_proj.weight"):
                p = k[: -len("qkvg_proj.weight")]
                split[p + "q_proj.weight"] = v[: H * d]
                split[p + "k_proj.weight"] = v[H * d : n_qk]
                split[p + "v_proj.weight"] = v[n_qk : n_qk + n_v]
                split[p + "g_proj.weight"] = v[n_qk + n_v :]
            elif k.endswith(".mixer.gate_up_proj.weight"):
                p = k[: -len("gate_up_proj.weight")]
                split[p + "gate_proj.weight"] = v[:I]
                split[p + "up_proj.weight"] = v[I:]
            else:
                split[k] = v

        fused = model.sanitize(split)
        self.assertEqual(set(fused.keys()), set(params.keys()))
        for k, v in params.items():
            self.assertTrue(mx.array_equal(fused[k], v), k)

    def test_lfm2(self):
        from mlx_lm.models import lfm2

        args = lfm2.ModelArgs(
            model_type="lfm2",
            hidden_size=1024,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            norm_eps=1e-5,
            vocab_size=10_000,
            full_attn_idxs=[0, 1, 2],
            rope_theta=10000,
            block_dim=1024,
            block_ffn_dim_multiplier=1.5,
            block_auto_adjust_ff_dim=True,
            block_ff_dim=2048,
            block_multiple_of=256,
            max_position_embeddings=1000,
            conv_bias=True,
            conv_L_cache=3,
        )
        model = lfm2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_lfm2_intermediate_size(self):
        from mlx_lm.models import lfm2

        # Newer LFM2.5 configs ship intermediate_size instead of block_ff_dim
        args = lfm2.ModelArgs.from_dict(
            {
                "model_type": "lfm2",
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "norm_eps": 1e-5,
                "vocab_size": 10_000,
                "full_attn_idxs": [0, 1, 2],
                "rope_theta": 10000,
                "block_dim": 1024,
                "block_ffn_dim_multiplier": 1.0,
                "block_auto_adjust_ff_dim": False,
                "intermediate_size": 2560,
                "block_multiple_of": 256,
                "max_position_embeddings": 1000,
                "conv_bias": True,
                "conv_L_cache": 3,
            }
        )
        self.assertEqual(args.block_ff_dim, 2560)
        model = lfm2.Model(args)
        self.assertEqual(
            model.model.layers[0].feed_forward.w1.weight.shape, (2560, 1024)
        )

    def test_lfm2_moe(self):
        from mlx_lm.models import lfm2_moe

        args = lfm2_moe.ModelArgs(
            model_type="lfm2_moe",
            hidden_size=1024,
            intermediate_size=7168,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            norm_eps=1e-5,
            vocab_size=10_000,
            full_attn_idxs=[0, 1, 2],
            rope_theta=10000,
            max_position_embeddings=1000,
            conv_bias=True,
            conv_L_cache=3,
            moe_intermediate_size=1792,
            num_dense_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            use_expert_bias=True,
        )
        model = lfm2_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_bitnet(self):
        from mlx_lm.models import bitnet

        args = bitnet.ModelArgs(
            model_type="bitnet",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = bitnet.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_phi2(self):
        from mlx_lm.models import phi

        args = phi.ModelArgs()
        model = phi.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_phi3(self):
        from mlx_lm.models import phi3

        args = phi3.ModelArgs(
            model_type="phi3",
            hidden_size=3072,
            num_hidden_layers=32,
            intermediate_size=8192,
            num_attention_heads=32,
            rms_norm_eps=1e-5,
            vocab_size=32064,
        )
        model = phi3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma(self):
        from mlx_lm.models import gemma

        args = gemma.ModelArgs(
            model_type="gemma",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            head_dim=128,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            num_key_value_heads=4,
        )
        model = gemma.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_mixtral(self):
        from mlx_lm.models import mixtral

        # Make a baby mixtral, because it will actually do the
        # eval
        args = mixtral.ModelArgs(
            model_type="mixtral",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts_per_tok=2,
            num_key_value_heads=2,
            num_local_experts=4,
        )
        model = mixtral.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    @unittest.skip("requires ai2-olmo")
    def test_olmo(self):
        from mlx_lm.models import olmo

        args = olmo.ModelArgs(
            model_type="olmo",
            d_model=1024,
            n_layers=4,
            mlp_hidden_size=2048,
            n_heads=2,
            vocab_size=10_000,
            embedding_size=10_000,
        )
        model = olmo.Model(args)
        self.model_test_runner(
            model,
            args.model_type,
            args.vocab_size,
            args.n_layers,
        )

    def test_qwen4_exp(self):
        from mlx_lm.models import qwen4_exp

        args = qwen4_exp.ModelArgs(
            model_type="qwen4_exp",
            text_config=dict(
                hidden_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                vocab_size=10_000,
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
                },
            ),
        )
        model = qwen4_exp.Model(args)

        # Each checkpoint layout (split block inject, n-gram row shards, norms as `w`
        # for HF and mlx-vlm) must sanitize to the model weights.
        ref = copy.deepcopy(model)
        nn.quantize(
            ref,
            32,
            4,
            class_predicate=lambda _, m: hasattr(m, "to_quantized")
            and m.weight.shape[-1] % 32 == 0,
        )
        weights = dict(tree_flatten(ref.parameters()))
        self.assertEqual(set(ref.sanitize(weights)), set(weights))
        r = args.text.hc_lowrank
        n = len(ref.model.layers[1].ple.ple_embedding.ngram_embedding)
        layouts = [
            ("model.language_model.", True, "shard_"),  # HF
            ("language_model.model.", True, "shards."),  # mlx-vlm
            ("language_model.model.", False, "shard_"),  # TensorFold
            ("model.", False, "shards."),  # older mlx-lm conversions
        ]
        for pre, raw, shard in layouts:
            ckpt = {}
            for k, v in weights.items():
                if raw and k.endswith(qwen4_exp.checkpoint._FOLD_ONE):
                    v = v - 1
                ckpt[k.replace("model.", pre, 1)] = v
            for k in [k for k in ckpt if k.endswith("input_mix_weight_down.weight")]:
                p = k[: -len("weight")]
                inject = p.replace("input_mix_weight_down", "block_inject_weight")
                for name in ("weight", "scales", "biases"):
                    v = ckpt.pop(p + name)
                    ckpt[p + name] = v[:r]
                    ckpt[inject + name] = v[r:]
            p = pre + "layers.1.ple.ple_embedding.ngram_embedding."
            ckpt[p + "weight_scale"] = mx.array([2.0])
            for name in ("weight", "scales", "biases"):
                table = mx.concatenate([ckpt.pop(f"{p}{h}.{name}") for h in range(n)])
                if name != "weight":
                    table = table / 2
                rows = math.ceil(table.shape[0] / 128) * 128
                table = mx.pad(table, [(0, rows - table.shape[0]), (0, 0)])
                for i, part in enumerate(mx.split(table, 4)):
                    ckpt[f"{p}{shard}{i}.{name}"] = part
            out = ref.sanitize(ckpt)
            self.assertEqual(set(out), set(weights))
            for k, v in weights.items():
                self.assertTrue(mx.array_equal(out[k], v), (pre, k))

        # The checkpoint's n-gram hash constants are checked, then dropped.
        key = "model.layers.1.ple.ple_embedding.layer_multipliers"
        mults = model.model.layers[1].ple.ple_embedding._mults
        self.assertEqual(model.sanitize({key: mults}), {})
        with self.assertRaises(ValueError):
            model.sanitize({key: mults + 2})

        self.model_test_runner(
            model, args.model_type, args.text.vocab_size, args.text.num_hidden_layers
        )

        # The runner leaves the model in float16, too coarse to compare logits.
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        # Past the indexer budget, prefill plus decoding must match a full prefill.
        a = mx.array([list(range(2, 24))])
        full = model(a)
        cache = make_prompt_cache(model)
        steps = [model(a[:, :15], cache=cache)]
        steps += [model(a[:, i : i + 1], cache=cache) for i in range(15, 22)]
        self.assertTrue(mx.allclose(full, mx.concatenate(steps, axis=1), atol=1e-4))

        # A batch must match each row alone: a fresh row merged next to one with
        # state (left padding), and right-padded prompts (batch generator).
        b = mx.array([list(range(30, 37))])
        cache = make_prompt_cache(model)
        model(a[:, :15], cache=cache)
        fresh = make_prompt_cache(model)
        merged = [cs[0].merge(list(cs)) for cs in zip(cache, fresh, strict=True)]
        out = model(mx.concatenate([a[:, 15:], b]), cache=merged)
        self.assertTrue(mx.allclose(out[:1], full[:, 15:], atol=1e-4))
        self.assertTrue(mx.allclose(out[1:], model(b), atol=1e-4))

        empty = zip(make_prompt_cache(model), make_prompt_cache(model), strict=True)
        right = [cs[0].merge(list(cs)) for cs in empty]
        for c in right:
            c.prepare(lengths=[22, 7], right_padding=[0, 15])
        model(mx.concatenate([a, mx.pad(b, [(0, 0), (0, 15)])]), cache=right)
        for c in right:
            c.finalize()
        step = mx.array([[31], [31]])
        out = model(step, cache=right)
        for i, x in enumerate((a, b)):
            alone = model(mx.concatenate([x, step[:1]], axis=1))[:, -1:]
            self.assertTrue(mx.allclose(out[i : i + 1], alone, atol=1e-4))

        # A Qwen4 MoE config as transformers saves it.
        layer_types = ["linear_attention"] * 3 + ["indexed_attention"]
        config = {
            "model_type": "qwen4_moe",
            "text_config": {**args.text_config, "layer_types": layer_types},
        }
        moe = qwen4_exp.ModelArgs.from_dict(config)
        self.assertEqual(moe.text.layer_types, args.text.layer_types)

        # An image prompt in chunks, then decoding, matches one full forward.
        vision = dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            num_position_embeddings=16,
        )
        model = qwen4_exp.Model(
            qwen4_exp.ModelArgs(
                model_type="qwen4_exp",
                text_config=args.text_config,
                vision_config=vision,
                image_token_id=99,
            )
        )
        image = mx.random.uniform(-1, 1, (3, 64, 96))
        ids = mx.array([[5, 6, 7] + [99] * 6 + list(range(10, 31))])
        emb = model.embed_inputs(ids[0], pixel_values=[image])
        full = model(ids, input_embeddings=emb[None])
        cache = make_prompt_cache(model)
        emb = model.embed_inputs(ids[0, :25], pixel_values=[image])
        steps = [
            model(ids[:, :5], cache=cache, input_embeddings=emb[None, :5]),
            model(ids[:, 5:25], cache=cache, input_embeddings=emb[None, 5:]),
        ]
        steps += [model(ids[:, i : i + 1], cache=cache) for i in range(25, 30)]
        steps = mx.concatenate(steps, axis=1)
        self.assertTrue(mx.allclose(steps, full[:, :30], atol=1e-4))

        tower = dict(tree_flatten(model.model.vision_tower.parameters()))
        ckpt = {"vision_tower." + k: v for k, v in tower.items()}
        w = tower["patch_embed.proj.weight"]
        w = w.reshape(w.shape[0], 3, 2, 16, 16).transpose(0, 2, 3, 4, 1)
        ckpt["vision_tower.patch_embed.proj.weight"] = w
        out = model.sanitize(ckpt)
        self.assertEqual(set(out), {"model.vision_tower." + k for k in tower})
        for k, v in tower.items():
            self.assertTrue(mx.array_equal(out["model.vision_tower." + k], v), k)

    def test_qwen3_moe(self):
        from mlx_lm.models import qwen3_moe

        args = qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            head_dim=128,
            vocab_size=10_000,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            num_experts_per_tok=4,
            num_experts=16,
            moe_intermediate_size=1024,
            rope_theta=1000,
            max_position_embeddings=4096,
            tie_word_embeddings=False,
            norm_topk_prob=True,
        )
        model = qwen3_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen3_moe_rope_scaling(self):
        # Regression test: qwen3_moe declared rope_scaling but built a plain
        # nn.RoPE, so YaRN configs were silently ignored. Mirrors the qwen3
        # (dense) handling, including transformers >= 5 rope_parameters nesting.
        from mlx_lm.models import qwen3_moe, rope_utils

        config = {
            "model_type": "qwen3_moe",
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "intermediate_size": 2048,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-5,
            "head_dim": 128,
            "vocab_size": 10_000,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "num_experts_per_tok": 4,
            "num_experts": 16,
            "moe_intermediate_size": 1024,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "norm_topk_prob": True,
            "rope_theta": 1000.0,
        }

        # No scaling: unchanged behaviour, a plain RoPE.
        args = qwen3_moe.ModelArgs.from_dict(config)
        model = qwen3_moe.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, nn.RoPE)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Flat rope_scaling (the shape Qwen documents for enabling YaRN) must
        # reach the rope layer.
        config["rope_scaling"] = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 1024,
        }
        args = qwen3_moe.ModelArgs.from_dict(config)
        model = qwen3_moe.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, rope_utils.YarnRoPE)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # transformers >= 5 nests rope_theta and rope_scaling under
        # rope_parameters and drops the flat fields.
        del config["rope_theta"], config["rope_scaling"]
        config["rope_parameters"] = {
            "rope_theta": 1000.0,
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 1024,
        }
        args = qwen3_moe.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)
        self.assertEqual(args.rope_scaling, config["rope_parameters"])
        model = qwen3_moe.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, rope_utils.YarnRoPE)

        # Flat fields from older configs still take priority.
        config["rope_theta"] = 2000.0
        config["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
        args = qwen3_moe.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 2000.0)
        self.assertEqual(args.rope_scaling, config["rope_scaling"])

        # No rope_theta anywhere is an error, not a silent default.
        del config["rope_theta"], config["rope_scaling"]
        del config["rope_parameters"]["rope_theta"]
        with self.assertRaises(ValueError):
            qwen3_moe.ModelArgs.from_dict(config)

    def test_kolibri1(self):
        from mlx_lm.models import kolibri1

        args = kolibri1.ModelArgs(
            model_type="kolibri1",
            hidden_size=128,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            sliding_window=4,
            layer_types=["sliding_attention"] * 4 + ["full_attention"],
        )
        model = kolibri1.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_kolibri1_sanitize_expert_names(self):
        from mlx_lm.models import kolibri1

        args = kolibri1.ModelArgs(
            model_type="kolibri1",
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
        )
        model = kolibri1.Model(args)
        nn.quantize(model, group_size=64, bits=4)
        weights = dict(tree_flatten(model.parameters()))
        inputs = mx.array([[0, 1, 2]])
        expected = model(inputs)

        # Stacked experts named `experts`, and one entry per expert.
        stacked = {k.replace("switch_mlp", "experts"): v for k, v in weights.items()}
        per_expert = {}
        for k, v in weights.items():
            if "switch_mlp" in k:
                for e in range(args.num_experts):
                    per_expert[k.replace("switch_mlp", f"experts.{e}")] = v[e]
            else:
                per_expert[k] = v

        for layout in [weights, stacked, per_expert]:
            loaded = kolibri1.Model(args)
            nn.quantize(loaded, group_size=64, bits=4)
            loaded.load_weights(list(loaded.sanitize(dict(layout)).items()))
            self.assertTrue(mx.array_equal(loaded(inputs), expected))

    def check_moe_sanitize(self, model, num_experts, moe_attr):
        """Expert stacking must not be gated on layer 0 being an MoE layer."""
        moe = [i for i, l in enumerate(model.model.layers) if hasattr(l.mlp, moe_attr)]
        self.assertNotIn(0, moe)
        names = ("gate_proj", "up_proj", "down_proj")
        weights = {
            f"model.layers.{i}.mlp.experts.{e}.{n}.weight": mx.zeros((1, 1))
            for i in moe
            for e in range(num_experts)
            for n in names
        }
        self.assertEqual(
            sorted(model.sanitize(weights)),
            sorted(
                f"model.layers.{i}.mlp.{moe_attr}.{n}.weight"
                for i in moe
                for n in names
            ),
        )

    def test_qwen3_moe_sanitize_sparse_step(self):
        from mlx_lm.models import qwen3_moe

        args = qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=8,
            vocab_size=128,
            decoder_sparse_step=2,
            mlp_only_layers=[],
            num_experts_per_tok=2,
            num_experts=4,
            moe_intermediate_size=64,
            rope_theta=1000,
            max_position_embeddings=512,
            tie_word_embeddings=False,
            norm_topk_prob=True,
        )
        # A sparse step of 2 makes only the odd layers MoE.
        self.check_moe_sanitize(qwen3_moe.Model(args), args.num_experts, "switch_mlp")

    def test_qwen3_next_sanitize_sparse_step(self):
        from mlx_lm.models import qwen3_next

        args = qwen3_next.ModelArgs(
            model_type="qwen3_next",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=2,
            shared_expert_intermediate_size=64,
            mlp_only_layers=[],
            moe_intermediate_size=64,
            rms_norm_eps=1e-5,
            vocab_size=128,
            num_key_value_heads=2,
            rope_theta=1000.0,
            partial_rotary_factor=0.25,
            max_position_embeddings=512,
            head_dim=8,
        )
        self.check_moe_sanitize(qwen3_next.Model(args), args.num_experts, "switch_mlp")

    def test_klear_sanitize_sparse_step(self):
        from mlx_lm.models import Klear

        args = Klear.ModelArgs(
            model_type="Klear",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            attention_bias=False,
            mlp_only_layers=[],
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=2,
            n_shared_experts=1,
            moe_intermediate_size=64,
            rms_norm_eps=1e-5,
            vocab_size=128,
            num_key_value_heads=2,
            rope_theta=1000.0,
            max_position_embeddings=512,
            norm_topk_prob=True,
        )
        self.check_moe_sanitize(Klear.Model(args), args.num_experts, "experts")

    def ernie4_5_moe_model(self):
        from mlx_lm.models import ernie4_5_moe

        args = ernie4_5_moe.ModelArgs(
            hidden_size=8,
            intermediate_size=8,
            moe_intermediate_size=8,
            model_type="ernie4_5_moe",
            max_position_embeddings=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            rms_norm_eps=1e-5,
            vocab_size=16,
            rope_theta=1000.0,
            use_bias=False,
            tie_word_embeddings=True,
            moe_num_experts=4,
            moe_k=2,
            moe_layer_start_index=1,
        )
        return ernie4_5_moe.Model(args)

    def test_ernie4_5_moe_sanitize_correction_bias(self):
        model = self.ernie4_5_moe_model()
        gate = "model.layers.1.mlp.gate.weight"
        key = "model.layers.1.mlp.moe_statics.e_score_correction_bias"
        gate_weight = mx.zeros((4, 8))

        # The checkpoint stores the bias as [1, E]. The model expects [E].
        bias = mx.arange(4, dtype=mx.float32)
        weights = model.sanitize({gate: gate_weight, key: bias[None]})
        self.assertEqual(weights[key].shape, (4,))
        self.assertTrue(mx.array_equal(weights[key], bias))
        weights = model.sanitize(weights)
        self.assertTrue(mx.array_equal(weights[key], bias))

        # A MoE layer without a bias gets zeros.
        weights = model.sanitize({gate: gate_weight})
        self.assertTrue(mx.array_equal(weights[key], mx.zeros((4,))))

        # Pipeline loading can pass only some layers, or none.
        self.assertEqual(model.sanitize({}), {})
        dense = {"model.layers.0.mlp.gate_proj.weight": mx.zeros((8, 8))}
        self.assertEqual(list(model.sanitize(dense)), list(dense))

        self.assertFalse(model.cast_predicate(key))
        self.assertTrue(model.cast_predicate(gate))

    def test_ernie4_5_moe_correction_bias_routing(self):
        model = self.ernie4_5_moe_model()
        moe = model.layers[1].mlp

        # With x = ones, the logit of expert e is the sum of its gate row.
        logits = mx.array([2.0, 1.0, 0.99, -3.0])
        bias = mx.array([0.0, 0.0, 0.05, 0.0])
        weights = dict(tree_flatten(model.parameters()))
        weights["model.layers.1.mlp.gate.weight"] = mx.broadcast_to(
            logits[:, None] / 8, (4, 8)
        )
        weights["model.layers.1.mlp.moe_statics.e_score_correction_bias"] = bias[
            None
        ].astype(mx.bfloat16)
        model.load_weights(list(model.sanitize(weights).items()), strict=True)
        self.assertEqual(moe.moe_statics.e_score_correction_bias.dtype, mx.bfloat16)

        probs = mx.softmax(logits)
        unbiased = set(mx.argsort(-probs)[:2].tolist())
        expected = set(mx.argsort(-(probs + bias))[:2].tolist())
        # The bias must flip a near-tie, otherwise the test checks nothing.
        self.assertNotEqual(unbiased, expected)

        # Replace the experts with one-hot outputs to read the routing weights.
        selected = {}

        def switch_mlp(x, inds):
            selected["inds"] = inds
            one_hot = (inds[..., None] == mx.arange(4)).astype(mx.float32)
            return mx.pad(one_hot, [(0, 0), (0, 0), (0, 0), (0, 4)])

        moe.switch_mlp = switch_mlp
        with mock.patch.object(mx, "argpartition", wraps=mx.argpartition) as argpart:
            out = moe(mx.ones((1, 1, 8)))

        # A bf16 bias must not lower the precision of the selection scores.
        self.assertEqual(argpart.call_args.args[0].dtype, mx.float32)
        self.assertEqual(set(selected["inds"].flatten().tolist()), expected)

        expected_weights = mx.zeros(4)
        for i in expected:
            expected_weights[i] = probs[i] / sum(probs[j] for j in expected)
        self.assertTrue(mx.allclose(out[0, 0, :4], expected_weights, atol=1e-5))

    def test_sarvam_moe(self):
        from mlx_lm.models import sarvam_moe

        args = sarvam_moe.ModelArgs(
            model_type="sarvam_moe",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-6,
            head_dim=256,
            vocab_size=10_000,
            num_experts=16,
            num_shared_experts=1,
            num_experts_per_tok=4,
            moe_intermediate_size=512,
            first_k_dense_replace=1,
            rope_theta=10000.0,
            max_position_embeddings=4096,
            tie_word_embeddings=False,
            use_qk_norm=True,
            moe_router_enable_expert_bias=True,
            routed_scaling_factor=2.5,
        )
        model = sarvam_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen3(self):
        from mlx_lm.models import qwen3

        args = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            head_dim=128,
            max_position_embeddings=4096,
            tie_word_embeddings=False,
            rope_theta=1000,
        )
        model = qwen3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen3_rope_parameters(self):
        # Regression test: configs saved by transformers >= 5 nest rope_theta
        # and rope_scaling under rope_parameters and drop the flat fields.
        from mlx_lm.models import qwen3

        config = {
            "model_type": "qwen3",
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "intermediate_size": 2048,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-5,
            "vocab_size": 10_000,
            "head_dim": 128,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rope_parameters": {"rope_theta": 1000.0, "rope_type": "default"},
        }
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)
        model = qwen3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Scaling parameters must reach the rope layer.
        config["rope_parameters"] = {
            "rope_theta": 1000.0,
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 1024,
        }
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)
        self.assertEqual(args.rope_scaling, config["rope_parameters"])
        model = qwen3.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, rope_utils.YarnRoPE)

        # Flat fields from older configs still take priority.
        config["rope_theta"] = 2000.0
        config["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 2000.0)
        self.assertEqual(args.rope_scaling, config["rope_scaling"])

        # No rope_theta anywhere is an error, not a silent default.
        del config["rope_theta"], config["rope_scaling"]
        del config["rope_parameters"]["rope_theta"]
        with self.assertRaises(ValueError):
            qwen3.ModelArgs.from_dict(config)

    def test_rope_parameters_from_transformers_v5(self):
        # transformers >= 5 saves rope_theta, rope_scaling and
        # partial_rotary_factor under rope_parameters, nested by layer type
        # when sliding and full attention layers use different RoPE. Both
        # layouts of the same config must build the same model.
        from mlx_lm.models import exaone4, gemma3_text, granite, llama, phi3

        base = {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "rms_norm_eps": 1e-5,
            "vocab_size": 128,
        }
        granite_config = {
            **base,
            "model_type": "granite",
            "num_key_value_heads": 2,
            "logits_scaling": 1.0,
            "attention_multiplier": 1.0,
            "embedding_multiplier": 1.0,
            "residual_multiplier": 1.0,
            "max_position_embeddings": 128,
            "attention_bias": False,
            "mlp_bias": False,
        }
        exaone4_config = {
            **base,
            "model_type": "exaone4",
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "head_dim": 16,
            "tie_word_embeddings": False,
            "sliding_window": None,
            "sliding_window_pattern": None,
        }
        gemma3_config = {
            **base,
            "model_type": "gemma3_text",
            "head_dim": 16,
            "num_key_value_heads": 1,
            "sliding_window": 8,
            "sliding_window_pattern": 2,
        }
        llama3 = {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 32,
        }
        longrope = {
            "short_factor": [1.0, 1.1, 1.2, 1.3],
            "long_factor": [2.0, 2.5, 3.0, 4.0],
        }
        cases = (
            (
                llama,
                {**base, "model_type": "llama"},
                {"rope_theta": 500000.0},
                {"rope_type": "default", "rope_theta": 500000.0},
            ),
            (
                llama,
                {**base, "model_type": "llama"},
                {
                    "rope_theta": 500000.0,
                    "rope_scaling": {"rope_type": "llama3", **llama3},
                },
                {"rope_type": "llama3", "rope_theta": 500000.0, **llama3},
            ),
            (
                granite,
                granite_config,
                {"rope_theta": 300000.0},
                {"rope_type": "default", "rope_theta": 300000.0},
            ),
            (
                exaone4,
                exaone4_config,
                {"rope_theta": 1000000.0, "rope_scaling": None},
                {"rope_type": "default", "rope_theta": 1000000.0},
            ),
            (
                phi3,
                {**base, "model_type": "phi3"},
                {
                    "rope_theta": 250000.0,
                    "partial_rotary_factor": 0.5,
                    "original_max_position_embeddings": 32,
                    "rope_scaling": {"type": "longrope", **longrope},
                },
                {
                    "rope_type": "longrope",
                    "rope_theta": 250000.0,
                    "partial_rotary_factor": 0.5,
                    "original_max_position_embeddings": 32,
                    **longrope,
                },
            ),
            (
                gemma3_text,
                gemma3_config,
                {
                    "rope_theta": 500000.0,
                    "rope_local_base_freq": 20000.0,
                    "rope_scaling": {"rope_type": "linear", "factor": 8.0},
                },
                {
                    "full_attention": {
                        "rope_type": "linear",
                        "factor": 8.0,
                        "rope_theta": 500000.0,
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 20000.0,
                    },
                },
            ),
        )
        inputs = mx.arange(48)[None]
        for module, config, flat, rope_parameters in cases:
            expected = module.Model(module.ModelArgs.from_dict({**config, **flat}))
            args = module.ModelArgs.from_dict(
                {**config, "rope_parameters": rope_parameters}
            )
            self.assertEqual(args.rope_theta, flat["rope_theta"])
            model = module.Model(args)
            model.update(expected.parameters())
            self.assertTrue(
                mx.array_equal(model(inputs), expected(inputs)), config["model_type"]
            )

    def test_rope_scaling_reaches_rope_layer(self):
        # Regression test: these model types built nn.RoPE directly, so
        # rope_scaling in the config had no effect.
        llama3 = {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 16,
        }
        linear = {"rope_type": "linear", "factor": 4.0}
        common = {
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        }
        # model_type -> (extra config, rotary dims, traditional)
        cases = {
            "stablelm": (
                {
                    "rope_theta": 10000,
                    "use_qkv_bias": False,
                    "partial_rotary_factor": 0.25,
                    "layer_norm_eps": 1e-5,
                },
                4,
                False,
            ),
            "phi": ({"partial_rotary_factor": 0.5}, 8, False),
            "mixtral": ({"num_local_experts": 4, "num_experts_per_tok": 2}, 16, False),
            "starcoder2": ({}, 16, False),
            "gemma": ({"head_dim": 16, "rms_norm_eps": 1e-5}, 16, False),
            "cohere": ({}, 16, True),
        }

        def rope_of(module, config):
            args = module.ModelArgs.from_dict(config)
            return module.Model(args).layers[0].self_attn.rope

        for model_type, (extra, dims, traditional) in cases.items():
            with self.subTest(model_type=model_type):
                module = importlib.import_module(f"mlx_lm.models.{model_type}")
                config = {"model_type": model_type, **common, **extra}

                rope = rope_of(module, {**config, "rope_scaling": llama3})
                self.assertIsInstance(rope, rope_utils.Llama3RoPE)
                self.assertEqual(rope.dims, dims)
                self.assertEqual(rope.traditional, traditional)

                rope = rope_of(module, {**config, "rope_scaling": linear})
                self.assertIsInstance(rope, nn.RoPE)
                self.assertEqual(rope.scale, 0.25)
                self.assertEqual(rope.dims, dims)

                # Without rope_scaling the rotary is unchanged.
                rope = rope_of(module, config)
                self.assertIsInstance(rope, nn.RoPE)
                self.assertEqual(rope.scale, 1.0)
                self.assertEqual(rope.dims, dims)
                self.assertEqual(rope.traditional, traditional)

    def test_qwen3_5_family_convert_then_load_norm_not_shift_twice(self):
        text_config = {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-5,
            "vocab_size": 32,
            "linear_num_value_heads": 1,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 1,
            "full_attention_interval": 1,
            "tie_word_embeddings": False,
            "max_position_embeddings": 64,
        }
        hf_norm_key = "model.language_model.layers.0.input_layernorm.weight"
        hf_conv_key = "model.language_model.layers.0.linear_attn.conv1d.weight"
        mlx_norm_key = "language_model.model.layers.0.input_layernorm.weight"
        mlx_conv_key = "language_model.model.layers.0.linear_attn.conv1d.weight"

        for model_type, hf_mtp_key in (
            ("qwen3_5", "mtp.fc.weights"),
            ("qwen3_5_moe", "mtp.fc.weight"),
        ):
            module = importlib.import_module(f"mlx_lm.models.{model_type}")
            args = module.ModelArgs.from_dict(
                {
                    "model_type": model_type,
                    "text_config": {"model_type": model_type, **text_config},
                }
            )
            model = module.Model(args)

            base = mx.arange(8, dtype=mx.float32)
            raw_conv = mx.zeros((4, 1, 3), dtype=mx.float32)

            # Raw HF Conv1D layout is the reliable signal that RMSNorm weights
            # are still zero-centered and need the MLX +1 conversion.
            converted = model.sanitize(
                {
                    hf_norm_key: base,
                    hf_conv_key: raw_conv,
                    hf_mtp_key: mx.zeros((1,), dtype=mx.float32),
                }
            )
            self.assertIn(mlx_norm_key, converted)
            self.assertTrue(mx.array_equal(converted[mlx_norm_key], base + 1.0))
            self.assertEqual(converted[mlx_conv_key].shape, (4, 3, 1))
            self.assertFalse(any("mtp." in k for k in converted))

            # MTP can also be present in an already-converted checkpoint. It
            # must be dropped without shifting converted norm weights again.
            loaded = model.sanitize(
                {**converted, hf_mtp_key: mx.zeros((1,), dtype=mx.float32)}
            )
            self.assertTrue(
                mx.array_equal(loaded[mlx_norm_key], converted[mlx_norm_key])
            )

    def test_gemma4_convert_then_load_keeps_language_model_prefix(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "intermediate_size": 16,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 8,
                    "global_head_dim": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
        model = gemma4.Model(args)

        base = mx.arange(8, dtype=mx.float32)
        hf_norm_key = "model.language_model.layers.0.input_layernorm.weight"
        mlx_norm_key = "language_model.model.layers.0.input_layernorm.weight"

        converted = model.sanitize(
            {
                hf_norm_key: base,
                "model.vision_tower.stub": mx.zeros((1,), dtype=mx.float32),
            }
        )
        self.assertIn(mlx_norm_key, converted)
        self.assertNotIn(
            "language_model.model.model.layers.0.input_layernorm.weight", converted
        )
        self.assertTrue(mx.array_equal(converted[mlx_norm_key], base))
        self.assertFalse(any("vision_tower" in k for k in converted))

        loaded = model.sanitize({mlx_norm_key: base})
        self.assertIn(mlx_norm_key, loaded)
        self.assertNotIn(
            "language_model.model.model.layers.0.input_layernorm.weight", loaded
        )
        self.assertTrue(mx.array_equal(loaded[mlx_norm_key], base))

    def test_gemma4_raw_hf_language_model_prefixes_model(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "intermediate_size": 16,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 8,
                    "global_head_dim": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
        model = gemma4.Model(args)

        base = mx.arange(8, dtype=mx.float32)
        hf_norm_key = "model.language_model.layers.0.input_layernorm.weight"
        mlx_norm_key = "language_model.model.layers.0.input_layernorm.weight"

        converted = model.sanitize({hf_norm_key: base})
        self.assertIn(mlx_norm_key, converted)
        self.assertTrue(mx.array_equal(converted[mlx_norm_key], base))

    def _gemma4_unified_model(self):
        from mlx_lm.models import gemma4

        text_config = {
            "model_type": "gemma4_unified_text",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "intermediate_size": 16,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "sliding_window": 8,
            "sliding_window_pattern": 1,
            "layer_types": ["full_attention"],
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "tie_word_embeddings": True,
        }
        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4_unified",
                "vocab_size": 32,
                "image_token_id": 30,
                "audio_token_id": 31,
                "text_config": text_config,
                "vision_config": {
                    "model_type": "gemma4_unified_vision",
                    "patch_size": 1,
                    "pooling_kernel_size": 2,
                    "mm_embed_dim": 6,
                    "mm_posemb_size": 4,
                    "output_proj_dims": 6,
                },
                "audio_config": {
                    "model_type": "gemma4_unified_audio",
                    "audio_embed_dim": 5,
                },
            }
        )
        return gemma4.Model(args)

    def test_gemma4_unified_media_modules(self):
        # Encoder-free (the 12B): no towers; a vision_embedder for raw pixel
        # patches and embed_vision / embed_audio projections.
        model = self._gemma4_unified_model()
        self.assertIsNone(model.vision_tower)
        self.assertIsNone(model.audio_tower)
        self.assertEqual(model.vision_embedder.patch_dense.weight.shape, (6, 12))
        self.assertEqual(model.embed_vision.embedding_projection.weight.shape, (8, 6))
        self.assertEqual(model.embed_audio.embedding_projection.weight.shape, (8, 5))

        w = mx.ones((4,))
        kept = model.sanitize(
            {
                "language_model.model.layers.0.input_layernorm.weight": w,
                "model.vision_embedder.patch_dense.weight": w,
                "model.embed_vision.embedding_projection.weight": w,
                "model.embed_audio.embedding_projection.weight": w,
            }
        )
        self.assertEqual(
            sorted(kept),
            [
                "embed_audio.embedding_projection.weight",
                "embed_vision.embedding_projection.weight",
                "language_model.model.layers.0.input_layernorm.weight",
                "vision_embedder.patch_dense.weight",
            ],
        )

    def test_gemma4_unified_transformers_module_names(self):
        # The same weights named as transformers' Gemma4UnifiedModel tree
        # has them: embed_vision.patch_* / pos_* and embed_vision.multimodal_embedder.
        model = self._gemma4_unified_model()
        w = mx.ones((4,))
        kept = model.sanitize(
            {
                "model.embed_vision.patch_dense.weight": w,
                "model.embed_vision.pos_embedding": w,
                "model.embed_vision.multimodal_embedder.embedding_projection.weight": w,
                "model.embed_audio.embedding_projection.weight": w,
            }
        )
        self.assertEqual(
            sorted(kept),
            [
                "embed_audio.embedding_projection.weight",
                "embed_vision.embedding_projection.weight",
                "vision_embedder.patch_dense.weight",
                "vision_embedder.pos_embedding",
            ],
        )
        self.assertIsNotNone(model.vision_embedder)

    def test_gemma4_unified_without_media_weights_loads_text_only(self):
        # A conversion that dropped the media weights (an mlx-lm that loaded
        # the 12B text-only): it still loads, without vision and audio.
        model = self._gemma4_unified_model()
        kept = model.sanitize(
            {"language_model.model.layers.0.input_layernorm.weight": mx.ones((4,))}
        )
        self.assertEqual(
            list(kept), ["language_model.model.layers.0.input_layernorm.weight"]
        )
        self.assertIsNone(model.vision_embedder)
        self.assertIsNone(model.embed_vision)
        self.assertIsNone(model.embed_audio)

    def test_gemma4_unified_fuses_image_patches_and_audio_frames(self):
        model = self._gemma4_unified_model()
        # Two real patches and one padding patch; three waveform frames.
        pixels = mx.random.uniform(shape=(1, 3, 12))
        positions = mx.array([[[0, 0], [1, 0], [-1, -1]]])
        frames = mx.random.uniform(shape=(1, 3, 5))
        ids = mx.array([[1, 30, 30, 2, 31, 31, 31, 3]])
        fused, _ = model._fuse_multimodal_inputs(
            ids, pixels, positions, frames, mx.ones((1, 3), dtype=mx.bool_)
        )
        scale = model.language_model.model.embed_scale
        h, valid = model.vision_embedder(pixels, positions)
        self.assertEqual(valid.tolist(), [[True, True, False]])
        image = model.embed_vision(h)[0, :2] / scale
        audio = model.embed_audio(frames)[0] / scale
        self.assertTrue(
            mx.allclose(fused[0, 1:3], image.astype(fused.dtype), atol=1e-5)
        )
        self.assertTrue(
            mx.allclose(fused[0, 4:7], audio.astype(fused.dtype), atol=1e-5)
        )
        text = model.language_model.model.embed_tokens(mx.array([1, 2, 3]))
        self.assertTrue(mx.allclose(fused[0, mx.array([0, 3, 7])], text))

    def test_gemma4_unified_image_processor_matches_hf_patch_merge(self):
        # HF's Gemma4UnifiedImageProcessor cuts 16 px patches and merges
        # 3x3 of them (convert_image_to_patches + patches_merge, in numpy
        # here): the same as 48 px patches row by row, flattened HWC.
        import numpy as np
        from PIL import Image

        from mlx_lm.multimodal import UnifiedImageProcessor

        def hf(img, p=16, k=3):
            C, H, W = img.shape
            ph, pw = H // p, W // p
            t = (
                img.reshape(C, ph, p, pw, p)
                .transpose(1, 3, 2, 4, 0)
                .reshape(ph * pw, -1)
            )
            gx, gy = np.meshgrid(np.arange(pw), np.arange(ph), indexing="xy")
            pos = np.stack([gx, gy], -1).reshape(-1, 2)
            L, max_x = len(t) // (k * k), pos[:, 0].max() + 1
            kid, win = pos // k, pos % k
            order = (
                win[:, 0] + win[:, 1] * k + k * k * kid[:, 0] + k * max_x * kid[:, 1]
            )
            perm = np.argsort(order, kind="stable")
            merged = (
                t[perm]
                .reshape(L, k, k, p, p, 3)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(L, -1)
            )
            return merged, (pos[perm].reshape(L, k * k, 2) // k).min(1)

        proc = UnifiedImageProcessor(
            patch_size=16, max_soft_tokens=280, pooling_kernel_size=3
        )
        rng = np.random.default_rng(0)
        for size in ((480, 640), (1000, 300), (37, 900)):
            image = Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8))
            out = proc([image])
            n = out["num_soft_tokens_per_image"][0]
            h, w = proc.size(*size)
            ref = (
                np.asarray(image.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255
            )
            patches, positions = hf(ref.transpose(2, 0, 1))
            np.testing.assert_allclose(out["pixel_values"][0, :n], patches, atol=1e-6)
            np.testing.assert_array_equal(out["image_position_ids"][0, :n], positions)
            self.assertTrue((out["image_position_ids"][0, n:] == -1).all())
            self.assertTrue((out["pixel_values"][0, n:] == 0).all())

    def test_gemma4_raw_hf_moe_expert_weights_split_for_switch_glu(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "intermediate_size": 16,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 8,
                    "global_head_dim": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                    "enable_moe_block": True,
                    "num_experts": 2,
                    "top_k_experts": 1,
                    "moe_intermediate_size": 3,
                },
            }
        )
        model = gemma4.Model(args)

        gate_up = mx.arange(2 * 6 * 8, dtype=mx.float32).reshape(2, 6, 8)
        down = mx.arange(2 * 8 * 3, dtype=mx.float32).reshape(2, 8, 3)

        converted = model.sanitize(
            {
                "model.language_model.layers.0.experts.gate_up_proj": gate_up,
                "model.language_model.layers.0.experts.down_proj": down,
            }
        )

        gate_key = "language_model.model.layers.0.experts.switch_glu.gate_proj.weight"
        up_key = "language_model.model.layers.0.experts.switch_glu.up_proj.weight"
        down_key = "language_model.model.layers.0.experts.switch_glu.down_proj.weight"

        self.assertIn(gate_key, converted)
        self.assertIn(up_key, converted)
        self.assertIn(down_key, converted)
        self.assertTrue(mx.array_equal(converted[gate_key], gate_up[:, :3, :]))
        self.assertTrue(mx.array_equal(converted[up_key], gate_up[:, 3:, :]))
        self.assertTrue(mx.array_equal(converted[down_key], down))
        self.assertFalse(any("gate_up_proj" in k for k in converted))

    def test_gemma4_moe_router_quantizes_to_8bit(self):
        from mlx_lm.models import gemma4
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear
        from mlx_lm.utils import quantize_model

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 64,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "intermediate_size": 128,
                    "moe_intermediate_size": 128,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                    "enable_moe_block": True,
                    "num_experts": 8,
                    "top_k_experts": 2,
                },
            }
        )
        model = gemma4.Model(args)
        model, config = quantize_model(
            model,
            {"model_type": "gemma4", "text_config": copy.deepcopy(args.text_config)},
            group_size=64,
            bits=4,
        )

        layer = model.language_model.model.layers[0]
        self.assertIsInstance(layer.router.proj, nn.QuantizedLinear)
        self.assertEqual(layer.router.proj.bits, 8)
        self.assertIsInstance(layer.experts.switch_glu.gate_proj, QuantizedSwitchLinear)
        self.assertEqual(layer.experts.switch_glu.gate_proj.bits, 4)
        self.assertEqual(
            config["quantization"]["language_model.model.layers.0.router.proj"]["bits"],
            8,
        )
        self.assertEqual(config["quantization"]["bits"], 4)

    def test_granite_sensitive_projections_quantize_to_8bit(self):
        from mlx_lm.models import granite
        from mlx_lm.utils import quantize_model

        args = granite.ModelArgs(
            model_type="granite",
            hidden_size=64,
            num_hidden_layers=1,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=64,
            logits_scaling=1.0,
            attention_multiplier=0.015625,
            embedding_multiplier=1.0,
            residual_multiplier=1.0,
            max_position_embeddings=2048,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
        model = granite.Model(args)
        model, config = quantize_model(
            model,
            {"model_type": "granite"},
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

        layer = model.model.layers[0]
        for sensitive in (layer.self_attn.o_proj, layer.mlp.down_proj, model.lm_head):
            self.assertIsInstance(sensitive, nn.QuantizedLinear)
            self.assertEqual(sensitive.bits, 8)
        self.assertIsInstance(layer.self_attn.q_proj, nn.QuantizedLinear)
        self.assertEqual(layer.self_attn.q_proj.bits, 4)
        self.assertEqual(
            config["quantization"]["model.layers.0.self_attn.o_proj"]["bits"], 8
        )
        self.assertEqual(
            config["quantization"]["model.layers.0.mlp.down_proj"]["bits"], 8
        )
        self.assertEqual(config["quantization"]["lm_head"]["bits"], 8)
        self.assertEqual(config["quantization"]["bits"], 4)

    def test_qwen2_moe(self):
        from mlx_lm.models import qwen2_moe

        args = qwen2_moe.ModelArgs(
            model_type="qwen2_moe",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            num_experts_per_tok=4,
            num_experts=16,
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=2048,
        )
        model = qwen2_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen2(self):
        from mlx_lm.models import qwen2

        args = qwen2.ModelArgs(
            model_type="qwen2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = qwen2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen(self):
        from mlx_lm.models import qwen

        args = qwen.ModelArgs(
            model_type="qwen",
        )
        model = qwen.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo(self):
        from mlx_lm.models import plamo

        args = plamo.ModelArgs(
            model_type="plamo",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = plamo.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo2(self):
        from mlx_lm.models import plamo2

        args = plamo2.ModelArgs(
            model_type="plamo2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = plamo2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo3(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            model_type="plamo3",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-5,
            vocab_size=100,
            window_size=8,
            sliding_window_pattern=2,
        )
        model = plamo3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo3_attention_cache_rope_policy(self):
        from mlx_lm.models import plamo3

        class CountingRoPE:
            def __init__(self, rope):
                self.rope = rope
                self.calls = []

            def __call__(self, x, *args, **kwargs):
                self.calls.append((tuple(x.shape), kwargs.get("offset")))
                return self.rope(x, *args, **kwargs)

        args = plamo3.ModelArgs(
            model_type="plamo3",
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            window_size=8,
            sliding_window_pattern=2,
        )

        hidden = mx.random.uniform(shape=(1, 3, args.hidden_size))
        next_hidden = mx.random.uniform(shape=(1, 1, args.hidden_size))

        full_attention = plamo3.Attention(args, layer_idx=1)
        full_rope = CountingRoPE(full_attention.rope)
        full_attention.rope = full_rope
        full_cache = KVCache()
        mx.eval(full_attention(hidden, cache=full_cache))

        full_rope.calls.clear()
        mx.eval(full_attention(next_hidden, cache=full_cache))
        self.assertEqual(
            full_rope.calls,
            [
                ((1, args.num_attention_heads, 1, args.head_dim), 3),
                ((1, args.num_key_value_heads, 1, args.head_dim), 3),
            ],
        )

        sliding_attention = plamo3.Attention(args, layer_idx=0)
        sliding_rope = CountingRoPE(sliding_attention.rope)
        sliding_attention.rope = sliding_rope
        sliding_cache = RotatingKVCache(max_size=args.window_size + 1)
        mx.eval(sliding_attention(hidden, cache=sliding_cache))

        sliding_rope.calls.clear()
        mx.eval(sliding_attention(next_hidden, cache=sliding_cache))
        self.assertEqual(
            sliding_rope.calls,
            [
                ((1, args.num_attention_heads, 1, args.head_dim), 3),
                ((1, args.num_key_value_heads, 1, args.head_dim), 3),
            ],
        )

    def test_plamo3_yarn(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            hidden_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            sliding_window_pattern=2,
            rope_scaling_factor=256.0,
            initial_context_length=4096,
            max_position_embeddings=262144,
        )
        full = plamo3.Attention(args, layer_idx=1)
        local = plamo3.Attention(args, layer_idx=0)

        dims = args.head_dim
        freq = args.rope_theta ** (np.arange(0, dims, 2, dtype=np.float32) / dims)
        low = (
            dims * math.log(4096 / (32 * 2 * math.pi)) / (2 * math.log(args.rope_theta))
        )
        high = dims * math.log(4096 / (2 * math.pi)) / (2 * math.log(args.rope_theta))
        ramp = np.clip(
            (np.arange(dims // 2, dtype=np.float32) - low) / (high - low), 0, 1
        )
        inv_freq = ((1 - ramp) / freq + ramp / (256 * freq)).astype(np.float32)
        np.testing.assert_allclose(1 / np.array(full.rope._freqs), inv_freq, rtol=3e-7)

        x = mx.sin(mx.arange(6 * dims, dtype=mx.float32)).reshape(1, 2, 3, dims)
        x_np = np.array(x)
        rotated = np.concatenate(
            (-x_np[..., dims // 2 :], x_np[..., : dims // 2]), axis=-1
        )
        for offset in (0, 4096):
            phase = np.arange(offset, offset + 3, dtype=np.float32)[:, None] * inv_freq
            phase = np.concatenate((phase, phase), axis=-1)
            expected = (x_np * np.cos(phase) + rotated * np.sin(phase)) * (
                1 + 0.1 * math.log(256)
            )
            np.testing.assert_allclose(
                np.array(full.rope(x, offset=offset)), expected, atol=1e-3, rtol=2e-4
            )
        expected_local = nn.RoPE(dims, traditional=False, base=args.rope_local_theta)
        self.assertTrue(mx.array_equal(local.rope(x), expected_local(x)))

        with self.assertRaisesRegex(ValueError, "initial_context_length"):
            plamo3.ModelArgs(rope_scaling_factor=256)

    @unittest.skipUnless(mx.metal.is_available(), "Metal is required")
    def test_plamo3_fused_qk_norm_rope(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=128,
            sliding_window_pattern=2,
            rope_scaling_factor=256,
            initial_context_length=4096,
        )
        mx.random.seed(0)
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            for layer_idx in (0, 1):
                attention = plamo3.Attention(args, layer_idx)
                attention.q_norm.weight = mx.random.normal((128,)) * 0.2
                attention.k_norm.weight = mx.random.normal((128,)) * 0.2
                attention.set_dtype(dtype)
                attention.eval()
                qkv = mx.random.normal((1, 1, 6 * 128)).astype(dtype)
                q, k, _ = mx.split(qkv, [4 * 128, 5 * 128], axis=-1)
                q = q.reshape(1, 4, 1, 128)
                k = k.reshape(1, 1, 1, 128)
                for offset in (0, 9, 2048, 4096, 262143):
                    actual = plamo3._qk_norm_rope_kernel(
                        inputs=[
                            qkv,
                            attention.q_norm.scale,
                            attention.k_norm.scale,
                            attention._rope_freqs,
                            mx.array(offset),
                            attention._norm_eps,
                            attention._rope_mscale,
                            attention._rope_base,
                        ],
                        template=[("T", dtype), ("NQ", 4), ("YARN", attention._yarn)],
                        grid=(32 * 5, 1, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[q.shape, k.shape],
                        output_dtypes=[dtype, dtype],
                    )
                    expected = [
                        attention.rope(attention.q_norm(q), offset=offset),
                        attention.rope(attention.k_norm(k), offset=offset),
                    ]
                    for a, b in zip(actual, expected):
                        self.assertTrue(
                            mx.array_equal(a, b), (dtype, layer_idx, offset)
                        )

    @unittest.skipUnless(mx.metal.is_available(), "Metal is required")
    def test_plamo3_fused_residual_norm(self):
        from mlx_lm.models import plamo3

        mx.random.seed(0)
        for dims in (128, 1536, 4096):
            for dtype in (mx.float32, mx.float16, mx.bfloat16):
                x = mx.random.normal((1, 1, dims)).astype(dtype)
                residual = mx.random.normal(x.shape).astype(dtype)
                post = mx.random.uniform(0.1, 0.3, (dims,)).astype(dtype)
                pre = mx.random.uniform(0.8, 1.2, (dims,)).astype(dtype)
                h = residual + mx.fast.rms_norm(x, post, 1e-6)
                normalized = mx.fast.rms_norm(h, pre, 1e-6)
                actual = plamo3._residual_norm_kernel(
                    inputs=[x, residual, post, pre, mx.array(1e-6)],
                    template=[("T", dtype), ("D", dims)],
                    grid=(dims // 4, 1, 1),
                    threadgroup=(dims // 4, 1, 1),
                    output_shapes=[x.shape, x.shape],
                    output_dtypes=[dtype, dtype],
                )
                for a, b in zip(actual, (h, normalized)):
                    self.assertTrue(mx.array_equal(a, b), (dims, dtype))

    def test_plamo3_fused_attention_fallback(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=128,
            sliding_window_pattern=2,
            rope_scaling_factor=256,
            initial_context_length=4096,
        )
        for layer_idx in (0, 1):
            attention = plamo3.Attention(args, layer_idx)
            attention.eval()
            cache = KVCache()
            mx.eval(attention(mx.random.normal((1, 7, 64)), mask="causal", cache=cache))
            baseline_cache = copy.deepcopy(cache)
            x = mx.random.normal((1, 1, 64))
            actual = attention(x, cache=cache)
            with mock.patch.object(plamo3, "_qk_norm_rope_kernel", None):
                expected = attention(x, cache=baseline_cache)
            self.assertTrue(mx.array_equal(actual, expected))
            attention.train()
            # Several rows: MLX's single-query SDPA kernels have no VJP.
            x = mx.random.normal((1, 64, 64))
            grad = mx.grad(lambda x: attention(x).sum())(x)
            self.assertTrue(mx.all(mx.isfinite(grad)))

    def test_plamo3_sliding_window_cache_equivalence(self):
        from mlx_lm.models import plamo3

        for factor in (None, 1.0, 256.0):
            with self.subTest(factor=factor):
                args = plamo3.ModelArgs(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=32,
                    vocab_size=100,
                    window_size=8,
                    sliding_window_pattern=2,
                    rope_scaling_factor=factor,
                    initial_context_length=4096 if factor == 256 else None,
                    tie_word_embeddings=False,
                )
                model = plamo3.Model(args)
                model.eval()
                window_size = 9 if factor is None else 8
                self.assertEqual(model.make_cache()[0].max_size, window_size)
                mask = model.make_cache()[0].make_mask(10, return_array=True)
                self.assertEqual(int(mask[-1].sum()), window_size)
                tokens = mx.random.randint(0, args.vocab_size, (1, 23))
                expected = model(tokens)
                for chunks in ([1] * 23, [7, 1, 6, 9], [11, 12]):
                    cache = model.make_cache()
                    outputs = []
                    offset = 0
                    for size in chunks:
                        outputs.append(
                            model(tokens[:, offset : offset + size], cache=cache)
                        )
                        offset += size
                    actual = mx.concatenate(outputs, axis=1)
                    self.assertTrue(mx.allclose(actual, expected, atol=2e-5, rtol=2e-5))

    def test_plamo3_scaled_embeddings(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            vocab_size=100,
            sliding_window_pattern=2,
            scale_embedding=True,
        )
        model = plamo3.Model(args)
        tokens = mx.array([[1, 2, 3]])
        embeddings = model.model.embed_tokens(tokens) * args.hidden_size**0.5
        self.assertTrue(
            mx.array_equal(model(tokens), model(tokens, input_embeddings=embeddings))
        )

    def test_stablelm(self):
        from mlx_lm.models import stablelm

        args = stablelm.ModelArgs(
            model_type="stablelm",
            vocab_size=10_000,
            hidden_size=1024,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            partial_rotary_factor=1.0,
            intermediate_size=2048,
            layer_norm_eps=1e-2,
            rope_theta=10_000,
            use_qkv_bias=False,
        )
        model = stablelm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # StableLM 2
        args = stablelm.ModelArgs(
            model_type="stablelm",
            vocab_size=10000,
            hidden_size=512,
            num_attention_heads=8,
            num_hidden_layers=4,
            num_key_value_heads=2,
            partial_rotary_factor=0.25,
            intermediate_size=1024,
            layer_norm_eps=1e-5,
            rope_theta=10000,
            use_qkv_bias=True,
        )
        model = stablelm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_starcoder2(self):
        from mlx_lm.models import starcoder2

        args = starcoder2.ModelArgs(
            model_type="starcoder2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        model = starcoder2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_step3p5(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=[10000.0, 10000.0, 10000.0, 10000.0],
            sliding_window=64,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            partial_rotary_factors=[0.5, 1.0, 1.0, 0.5],
            attention_other_setting={
                "num_attention_heads": 8,
                "num_attention_groups": 2,
            },
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        model = step3p5.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_step3p5_make_cache_uses_rotating_for_sliding_layers(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=[10000.0, 10000.0, 10000.0, 10000.0],
            sliding_window=4,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            partial_rotary_factors=[0.5, 1.0, 1.0, 0.5],
            attention_other_setting={
                "num_attention_heads": 8,
                "num_attention_groups": 2,
            },
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        model = step3p5.Model(args)

        caches = model.make_cache()
        self.assertIsInstance(caches[0], KVCache)
        self.assertIsInstance(caches[1], RotatingKVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)

        tokens = mx.array([[1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)
        step = model(tokens[:, :3], cache=caches)
        mx.eval(step)
        for i in range(3, 7):
            step = model(tokens[:, i : i + 1], cache=caches)
            mx.eval(step)

        self.assertEqual(caches[0].size(), 7)
        self.assertEqual(caches[1].size(), args.sliding_window)
        self.assertEqual(caches[2].size(), args.sliding_window)
        self.assertEqual(caches[3].size(), 7)

    def test_step3p5_make_cache_uses_fallback_sliding_pattern(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=5,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            sliding_window=4,
            partial_rotary_factors=[1.0] * 5,
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3,4",
        )
        model = step3p5.Model(args)

        caches = model.make_cache()
        self.assertIsInstance(caches[0], RotatingKVCache)
        self.assertIsInstance(caches[1], KVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)
        self.assertIsInstance(caches[4], RotatingKVCache)

        tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
        step = model(tokens[:, :2], cache=caches)
        mx.eval(step)
        for i in range(2, 6):
            step = model(tokens[:, i : i + 1], cache=caches)
            mx.eval(step)

        self.assertEqual(caches[0].size(), args.sliding_window)
        self.assertEqual(caches[1].size(), 6)
        self.assertEqual(caches[2].size(), args.sliding_window)
        self.assertEqual(caches[3].size(), 6)
        self.assertEqual(caches[4].size(), args.sliding_window)

    def test_step3p7(self):
        from mlx_lm.models import step3p7

        text_config = dict(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=[10000.0, 10000.0, 10000.0, 10000.0],
            sliding_window=64,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            partial_rotary_factors=[0.5, 1.0, 1.0, 0.5],
            attention_other_setting={
                "num_attention_heads": 8,
                "num_attention_groups": 2,
            },
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        args = step3p7.ModelArgs(model_type="step3p7", text_config=text_config)
        model = step3p7.Model(args)
        self.assertIsInstance(model.make_cache()[1], RotatingKVCache)
        self.model_test_runner(
            model,
            args.model_type,
            text_config["vocab_size"],
            text_config["num_hidden_layers"],
        )

    def test_step3p7_sanitize_drops_vision_and_nests_text(self):
        from mlx_lm.models import step3p7

        text_config = dict(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            sliding_window=64,
            partial_rotary_factors=[1.0] * 4,
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        args = step3p7.ModelArgs(model_type="step3p7", text_config=text_config)
        model = step3p7.Model(args)

        weights = {
            "vision_model.conv1.weight": mx.zeros((4, 4)),
            "vision_model.transformer.resblocks.0.ln_1.weight": mx.zeros((4,)),
            "vit_large_projector.weight": mx.zeros((4, 4)),
            "model.embed_tokens.weight": mx.zeros((1024, 256)),
            "lm_head.weight": mx.zeros((1024, 256)),
            "model.norm.weight": mx.ones((256,)),
            "model.layers.0.self_attn.q_proj.weight": mx.zeros((256, 256)),
            "model.layers.0.self_attn.q_norm.weight": mx.zeros((64,)),
            "model.layers.1.moe.gate.weight": mx.zeros((4, 256)),
            "model.layers.1.moe.router_bias": mx.zeros((4,)),
            "model.layers.1.moe.gate_proj.weight": mx.zeros((4, 256, 256)),
            "model.layers.4.enorm.weight": mx.zeros((256,)),
            "model.layers.4.self_attn.q_proj.weight": mx.zeros((256, 256)),
        }

        out = model.sanitize(weights)

        self.assertFalse(any(k.startswith("vision_model") for k in out))
        self.assertFalse(any("vit_large_projector" in k for k in out))
        self.assertFalse(any("layers.4." in k for k in out))

        self.assertTrue(all(k.startswith("language_model.") for k in out))
        self.assertIn("language_model.lm_head.weight", out)
        self.assertIn("language_model.model.embed_tokens.weight", out)

        self.assertIn(
            "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight", out
        )
        self.assertIn("language_model.model.layers.1.mlp.gate.gate.weight", out)
        self.assertIn("language_model.model.layers.1.mlp.gate.router_bias", out)

        self.assertTrue(
            mx.allclose(out["language_model.model.norm.weight"], mx.full((256,), 2.0))
        )

    def test_cohere(self):
        from mlx_lm.models import cohere

        args = cohere.ModelArgs(
            model_type="cohere",
        )
        model = cohere.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_cohere2_moe(self):
        from mlx_lm.models import cohere2_moe

        args = cohere2_moe.ModelArgs(
            model_type="cohere2_moe",
            hidden_size=64,
            head_dim=16,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=1000,
            sliding_window=4,
            sliding_window_pattern=3,
            num_experts=4,
            num_experts_per_tok=2,
            moe_num_shared_experts=0,
            first_k_dense_replace=1,
            prefix_dense_intermediate_size=96,
            rms_norm_eps=1e-5,
        )
        model = cohere2_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_dbrx(self):
        from mlx_lm.models import dbrx

        args = dbrx.ModelArgs(
            model_type="dbrx",
            d_model=1024,
            ffn_config={"ffn_hidden_size": 2048, "moe_num_experts": 4, "moe_top_k": 2},
            attn_config={"kv_n_heads": 2, "clip_qkv": True, "rope_theta": 10000},
            n_layers=4,
            n_heads=4,
            vocab_size=10_000,
        )
        model = dbrx.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layers)

    def test_minicpm(self):
        from mlx_lm.models import minicpm

        args = minicpm.ModelArgs(
            model_type="minicpm",
            hidden_size=1024,
            dim_model_base=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-4,
            vocab_size=10000,
            num_key_value_heads=2,
            scale_depth=1.0,
            scale_emb=1.0,
        )
        model = minicpm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_minicpm3(self):
        from mlx_lm.models import minicpm3

        args = minicpm3.ModelArgs(
            model_type="minicpm3",
            hidden_size=64,
            dim_model_base=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=100,
            num_key_value_heads=4,
            q_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            kv_lora_rank=32,
            scale_depth=1.0,
            scale_emb=1.0,
            max_position_embeddings=64,
            rope_scaling={
                "original_max_position_embeddings": 64,
                "short_factor": [1.0] * 4,
                "long_factor": [1.0] * 4,
            },
        )
        model = minicpm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )
        self.left_padding_test_runner(model)

    def test_phixtral(self):
        from mlx_lm.models import phixtral

        args = phixtral.ModelArgs(
            model_type="phixtral",
            num_vocab=100,
            model_dim=64,
            num_heads=4,
            num_layers=2,
            rotary_dim=16,
            num_experts_per_tok=2,
            num_local_experts=4,
        )
        model = phixtral.Model(args)
        self.model_test_runner(model, args.model_type, args.num_vocab, args.num_layers)
        self.left_padding_test_runner(model)

    def test_afm7_left_padding(self):
        from mlx_lm.models import afm7

        args = afm7.ModelArgs(
            model_type="afm7",
            vocab_size=1000,
            hidden_dim=256,
            num_layers=16,
            num_kv_reuse_layers=8,
            num_heads=8,
            num_kv_heads=4,
        )
        model = afm7.Model(args)
        # The KV-reuse layers need the owner layer's offset in a padded batch.
        self.left_padding_test_runner(model)

    def test_mamba(self):
        from mlx_lm.models import mamba

        args = mamba.ModelArgs(
            model_type="mamba",
            vocab_size=10000,
            use_bias=False,
            use_conv_bias=True,
            conv_kernel=4,
            hidden_size=768,
            num_hidden_layers=24,
            state_size=16,
            intermediate_size=1536,
            time_step_rank=48,
        )
        model = mamba.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_falcon_mamba_bcdt_normalization(self):
        from mlx_lm.models import mamba

        args = mamba.ModelArgs(
            model_type="falcon_mamba",
            vocab_size=32,
            use_bias=False,
            use_conv_bias=True,
            conv_kernel=4,
            hidden_size=4,
            num_hidden_layers=1,
            state_size=2,
            intermediate_size=8,
            time_step_rank=2,
        )
        block = mamba.MambaBlock(args)

        x = mx.ones((1, args.intermediate_size))
        A = -mx.ones((args.intermediate_size, args.state_size))

        # Not combined: a parenthesised multi-context `with` needs py3.9
        with mock.patch.object(  # noqa: SIM117
            mx.fast, "rms_norm", wraps=mx.fast.rms_norm
        ) as rms_norm:
            with mock.patch.object(mx, "ones", wraps=mx.ones) as ones:
                y, state = block.ssm_step(x, A)

        mx.eval(y, state)
        self.assertEqual(rms_norm.call_count, 3)
        for call in rms_norm.call_args_list:
            self.assertIsNone(call.kwargs["weight"])
        self.assertEqual(ones.call_count, 0)
        self.assertEqual(y.shape, (1, args.intermediate_size))
        self.assertEqual(state.shape, (1, args.intermediate_size, args.state_size))

    def test_falcon_h1(self):
        from mlx_lm.models import falcon_h1

        args = falcon_h1.ModelArgs(
            model_type="falcon_h1",
            num_hidden_layers=12,
            vocab_size=10000,
        )
        model = falcon_h1.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_g9v3(self):
        from mlx_lm.models import g9v3

        args = g9v3.ModelArgs(
            model_type="g9v3",
            vocab_size=130560,
            hidden_size=2048,
            num_attention_heads=32,
            head_dim=128,
            num_key_value_heads=2,
            use_gated_attention=False,
            rope_theta=5000000,
            rope_scaling=None,
            first_k_dense_replace=1,
            intermediate_size=8192,
            n_routed_experts=320,
            num_experts_per_tok=32,
            routed_scaling_factor=3.66,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            moe_intermediate_size=512,
            n_shared_experts=1,
            rms_norm_eps=1e-06,
            num_hidden_layers=38,
        )
        model = g9v3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_falcon_h1_without_cache(self):
        from mlx_lm.models import falcon_h1

        mx.random.seed(0)
        args = falcon_h1.ModelArgs(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            vocab_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            mamba_d_ssm=32,
            mamba_n_heads=2,
            mamba_d_head=16,
            mamba_d_state=8,
        )
        model = falcon_h1.Model(args)
        inputs = mx.array([[0, 1, 2], [2, 1, 0]])
        targets = mx.array([[1, 2, 3], [1, 0, 3]])

        with self.subTest("logits"):
            logits = model(inputs)
            cached_logits = model(inputs, cache=model.make_cache())
            self.assertTrue(mx.allclose(logits, cached_logits, atol=1e-5))

        def loss_fn(model):
            return nn.losses.cross_entropy(model(inputs), targets).mean()

        loss, grads = nn.value_and_grad(model, loss_fn)(model)
        self.assertTrue(mx.isfinite(loss).item())
        for i, layer_grads in enumerate(grads["model"]["layers"]):
            with self.subTest(layer=i):
                grad = layer_grads["feed_forward"]["down_proj"]["weight"]
                self.assertTrue(mx.all(mx.isfinite(grad)).item())
                self.assertGreater(mx.max(mx.abs(grad)).item(), 0)

    def test_gpt2(self):
        from mlx_lm.models import gpt2

        args = gpt2.ModelArgs(
            model_type="gpt2",
            n_ctx=1024,
            n_embd=768,
            n_head=12,
            n_layer=12,
            n_positions=1024,
            layer_norm_epsilon=1e-5,
            vocab_size=50256,
        )
        model = gpt2.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_gptj(self):

        from mlx_lm.models import gptj

        args = gptj.ModelArgs(
            model_type="gptj",
            n_embd=4096,
            vocab_size=50400,
            layer_norm_epsilon=1e-5,
            n_positions=2048,
            n_head=16,
            rotary_dim=64,
            n_layer=28,
        )
        model = gptj.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_gpt_neox(self):
        from mlx_lm.models import gpt_neox

        args = gpt_neox.ModelArgs(
            model_type="gpt_neox",
            max_position_embeddings=2048,
            hidden_size=6144,
            num_attention_heads=64,
            num_hidden_layers=44,
            layer_norm_eps=1e-5,
            vocab_size=50432,
            rotary_emb_base=10_000,
            rotary_pct=0.25,
        )
        model = gpt_neox.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_openelm(self):
        from mlx_lm.models import openelm

        args = openelm.ModelArgs(
            model_type="openelm",
            ffn_dim_divisor=256,
            ffn_multipliers=[
                0.5,
                0.73,
                0.97,
                1.2,
                1.43,
                1.67,
                1.9,
                2.13,
                2.37,
                2.6,
                2.83,
                3.07,
                3.3,
                3.53,
                3.77,
                4.0,
            ],
            head_dim=64,
            model_dim=1280,
            normalize_qk_projections=True,
            num_kv_heads=[3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5],
            num_query_heads=[
                12,
                12,
                12,
                12,
                12,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                20,
                20,
                20,
                20,
            ],
            num_transformer_layers=16,
            vocab_size=32000,
        )

        model = openelm.Model(args)
        self.model_test_runner(
            model,
            args.model_type,
            args.vocab_size,
            len(args.ffn_multipliers),
        )

    def test_internlm2(self):
        from mlx_lm.models import internlm2

        args = internlm2.ModelArgs(
            model_type="internlm2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10000,
        )
        model = internlm2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_llama3_1(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            max_position_embeddings=128,
            mlp_bias=False,
            num_key_value_heads=2,
            rope_scaling={
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
                "rope_type": "llama3",
            },
        )
        model = llama.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek(self):
        from mlx_lm.models import deepseek

        args = deepseek.ModelArgs(
            model_type="deepseek",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
        )
        model = deepseek.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v2(self):
        from mlx_lm.models import deepseek_v2

        args = deepseek_v2.ModelArgs(
            model_type="deepseek_v2",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            rope_scaling={
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
                "type": "yarn",
            },
        )
        model = deepseek_v2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v3(self):
        from mlx_lm.models import deepseek_v3

        args = deepseek_v3.ModelArgs(
            model_type="deepseek_v3",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            n_routed_experts=4,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            n_shared_experts=1,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            rope_scaling={
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
                "type": "yarn",
            },
        )
        model = deepseek_v3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v41(self):
        from mlx_lm.models import deepseek_v41

        args = deepseek_v41.ModelArgs(
            model_type="deepseek_v41",
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            head_dim=32,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            moe_intermediate_size=32,
            n_routed_experts=8,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=(0, 2, 2, 2, 1, 1),
            kv_source_layer_ids=(1, 4),
            index_source_layer_ids=(1, 2, 4, 5),
            index_n_heads=4,
            index_head_dim=32,
            index_topk=3,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        )
        model = deepseek_v41.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_mistral4(self):
        from mlx_lm.models import mistral4

        args = mistral4.ModelArgs(
            model_type="mistral4",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            n_routed_experts=4,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            n_shared_experts=1,
            routed_scaling_factor=1.0,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            norm_topk_prob=True,
            max_position_embeddings=4096,
            rms_norm_eps=1e-6,
            first_k_dense_replace=0,
            rope_parameters={
                "rope_type": "yarn",
                "factor": 128.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 4096,
                "rope_theta": 100000.0,
                "llama_4_scaling_beta": 0.1,
            },
        )
        model = mistral4.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        s = 0.1 * math.log(128.0) + 1.0
        self.assertAlmostEqual(
            model.layers[0].self_attn.scale,
            (args.qk_nope_head_dim + args.qk_rope_head_dim) ** -0.5 * s * s,
        )

        # Real fp8 layout: rank-0 scales, [E, 1, 1] for expert stacks, no "weight_".
        e, mi, h = args.n_routed_experts, args.moe_intermediate_size, args.hidden_size
        fp8 = lambda *s: mx.full(s, 0x38, dtype=mx.uint8)  # 0x38 is 1.0 in e4m3
        scale = lambda v, *s: mx.full(s, v, dtype=mx.bfloat16)
        p = "model.layers.0.mlp"
        out = model.sanitize(
            {
                f"{p}.shared_experts.down_proj.weight": fp8(h, mi),
                f"{p}.shared_experts.down_proj.weight_scale_inv": scale(2.0),
                f"{p}.shared_experts.down_proj.activation_scale": scale(1.0),
                f"{p}.experts.down_proj": fp8(e, h, mi),
                f"{p}.experts.down_proj_scale_inv": scale(4.0, e, 1, 1),
                f"{p}.experts.down_proj_activation_scale": scale(1.0, e, 1, 1),
                f"{p}.experts.gate_up_proj": fp8(e, 2 * mi, h),
                f"{p}.experts.gate_up_proj_scale_inv": scale(8.0, e, 1, 1),
            }
        )
        self.assertFalse([k for k in out if "activation_scale" in k])
        self.assertFalse([k for k, v in out.items() if v.dtype == mx.uint8])
        for name, shape, value in (
            ("shared_experts.down_proj", (h, mi), 2.0),
            ("switch_mlp.down_proj", (e, h, mi), 4.0),
            ("switch_mlp.gate_proj", (e, mi, h), 8.0),
            ("switch_mlp.up_proj", (e, mi, h), 8.0),
        ):
            w = out[f"{p}.{name}.weight"]
            self.assertEqual(w.shape, shape)
            self.assertEqual(w.reshape(-1)[0].item(), value)

    def test_deepseek_v32_indexer_keeps_attention_sinks(self):
        # Regression test for #1443: once a sequence exceeds `index_topk`, the
        # Indexer's learned top-k selection must never let the first few key
        # positions (attention sinks) drop out, or sparse decoding collapses.
        from mlx_lm.models import deepseek_v32

        mx.random.seed(0)

        args = deepseek_v32.ModelArgs(
            model_type="deepseek_v32",
            hidden_size=32,
            index_head_dim=8,
            index_n_heads=2,
            index_topk=200,
            q_lora_rank=16,
            qk_rope_head_dim=4,
        )
        indexer = deepseek_v32.Indexer(args)

        b, s_total = 1, 400
        x = mx.random.normal((b, s_total, args.hidden_size)) * 0.05
        # A "distractor" block outside both the sink zone (0..3) and the local
        # recency window competes for the ranking on raw score alone.
        x = mx.concatenate([x[:, :50], x[:, 50:150] * 20.0, x[:, 150:]], axis=1)
        qr = mx.random.normal((b, s_total, args.q_lora_rank))
        mask = mx.tril(mx.ones((s_total, s_total), dtype=mx.bool_))

        topk_indices = indexer(x, qr, mask, cache=None)
        self.assertIsNotNone(topk_indices)

        last_row = set(topk_indices[0, 0, -1].tolist())
        self.assertEqual(last_row & set(range(4)), set(range(4)))

    def test_deepseek_v32_indexer_keeps_padded_batch_sinks(self):
        # Under BatchKVCache, offset/left_padding are per-sequence arrays, not
        # a python scalar, and "sink" means the first real tokens of each
        # sequence rather than buffer column 0 once left-padding shifts them.
        from mlx_lm.models import deepseek_v32
        from mlx_lm.models.base import create_causal_mask
        from mlx_lm.models.cache import BatchKVCache

        mx.random.seed(0)

        args = deepseek_v32.ModelArgs(
            model_type="deepseek_v32",
            hidden_size=32,
            index_head_dim=8,
            index_n_heads=2,
            index_topk=200,
            q_lora_rank=16,
            qk_rope_head_dim=4,
        )
        indexer = deepseek_v32.Indexer(args)

        b, s_total = 2, 400
        left_padding = [0, 30]
        x = mx.random.normal((b, s_total, args.hidden_size)) * 0.05
        x = mx.concatenate([x[:, :50], x[:, 50:150] * 20.0, x[:, 150:]], axis=1)
        qr = mx.random.normal((b, s_total, args.q_lora_rank))
        mask = create_causal_mask(s_total, left_padding=mx.array(left_padding))

        cache = BatchKVCache(left_padding)
        topk_indices = indexer(x, qr, mask, cache=cache)
        self.assertEqual(topk_indices.shape[0], b)

        for i, pad in enumerate(left_padding):
            real_sinks = set(range(pad, pad + 4))
            last_row = set(topk_indices[i, 0, -1].tolist())
            self.assertEqual(last_row & real_sinks, real_sinks)

    def test_deepseek_v4_rope_inverse(self):

        from mlx_lm.models.deepseek_v4 import DeepseekV4RoPE

        scaling = {
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        }
        rope = DeepseekV4RoPE(8, 160000, scaling)
        x = mx.random.uniform(shape=(1, 2, 4, 8))
        y = rope(x, offset=3)
        z = rope(y, offset=3, inverse=True)
        self.assertTrue(mx.allclose(x, z, rtol=1e-5, atol=1e-5))

    def test_deepseek_v4_sinkhorn(self):
        from mlx_lm.models.deepseek_v4 import hc_split_sinkhorn

        hc = 4
        n = 16
        mix_hc = (2 + hc) * hc
        mixes = mx.random.normal(shape=(n, mix_hc))
        hc_scale = mx.ones((3,)) * 0.1
        hc_base = mx.zeros((mix_hc,))
        _pre, _post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, 20, 1e-6)
        row_sums = comb.sum(axis=-1)
        col_sums = comb.sum(axis=-2)
        self.assertTrue(mx.all(mx.abs(row_sums - 1.0) < 1e-3))
        self.assertTrue(mx.all(mx.abs(col_sums - 1.0) < 1e-3))

    def test_deepseek_v4(self):
        from mlx_lm.models import deepseek_v4
        from mlx_lm.models.cache import RotatingKVCache

        args = deepseek_v4.ModelArgs(
            model_type="deepseek_v4",
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            q_lora_rank=32,
            o_lora_rank=32,
            o_groups=2,
            head_dim=32,
            qk_rope_head_dim=8,
            sliding_window=8,
            compress_ratios=[0, 0, 4, 0],
            index_n_heads=4,
            index_head_dim=32,
            index_topk=4,
            moe_intermediate_size=64,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            num_hash_layers=1,
            hc_mult=2,
            hc_sinkhorn_iters=4,
            max_position_embeddings=256,
            rope_scaling={
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 2,
                "original_max_position_embeddings": 128,
                "type": "yarn",
            },
        )
        model = deepseek_v4.Model(args)
        self.assertEqual(len(model.layers), args.num_hidden_layers)
        self.assertEqual(model.model_type, args.model_type)

        caches = model.make_cache()
        from mlx_lm.models.cache import ArraysCache, CacheList

        self.assertIsInstance(caches[0], RotatingKVCache)
        self.assertIsInstance(caches[1], RotatingKVCache)
        self.assertIsInstance(caches[2], CacheList)
        self.assertIsInstance(caches[2].caches[0], RotatingKVCache)
        self.assertIsInstance(caches[2].caches[1], ArraysCache)
        self.assertIsInstance(caches[3], RotatingKVCache)

        # Prefill-only path (no cache)
        # Prefill length deliberately exceeds ``sliding_window=8`` so the
        # RotatingKVCache's post-wrap / ring-buffer path, the compressed-KV
        # buffer growth, and the stored-window-len > config-window case are
        # all covered. Previous test used 7 tokens (< window) and missed an
        # entire class of mask-size bugs.
        inputs = mx.array(
            [[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]], dtype=mx.int32
        )
        out = model(inputs)
        self.assertEqual(out.shape, (1, inputs.shape[1], args.vocab_size))

        # Stepped-decode with cache matches one-shot prefill on the last token.
        caches = model.make_cache()
        last = None
        for i in range(inputs.shape[1]):
            last = model(inputs[:, i : i + 1], cache=caches)
        diff = mx.max(mx.abs(out[0, -1] - last[0, -1])).item()
        self.assertLess(diff, 1e-3)

    def test_deepseek_v4_hash_gate(self):
        from mlx_lm.models import deepseek_v4

        args = deepseek_v4.ModelArgs(
            model_type="deepseek_v4",
            vocab_size=8,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            q_lora_rank=32,
            o_lora_rank=32,
            o_groups=1,
            head_dim=32,
            qk_rope_head_dim=8,
            sliding_window=4,
            compress_ratios=[0],
            index_n_heads=2,
            index_head_dim=32,
            index_topk=2,
            moe_intermediate_size=32,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            num_hash_layers=1,
            hc_mult=2,
            hc_sinkhorn_iters=2,
            max_position_embeddings=16,
            rope_scaling=None,
        )
        gate = deepseek_v4.MoEGate(args, layer_id=0)
        # Force a known tid2eid table
        table = mx.array(
            [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [0, 2],
                [1, 3],
                [2, 0],
                [3, 1],
            ],
            dtype=mx.int32,
        )
        gate.tid2eid = table
        x = mx.random.normal(shape=(1, 4, args.hidden_size))
        input_ids = mx.array([[0, 3, 5, 7]], dtype=mx.int32)
        inds, _ = gate(x, input_ids)
        inds = inds.reshape(-1, args.num_experts_per_tok)
        expected = mx.stack([table[0], table[3], table[5], table[7]])
        self.assertTrue(mx.all(inds == expected))

    def test_glm_moe_dsa(self):
        from mlx_lm.models import glm_moe_dsa

        args = glm_moe_dsa.ModelArgs(
            model_type="glm_moe_dsa",
            vocab_size=1024,
            hidden_size=128,
            index_head_dim=16,
            index_n_heads=4,
            index_topk=4,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=4,
            routed_scaling_factor=2.5,
            kv_lora_rank=16,
            q_lora_rank=24,
            qk_rope_head_dim=16,
            v_head_dim=32,
            qk_nope_head_dim=16,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
            norm_topk_prob=True,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            moe_layer_freq=1,
            first_k_dense_replace=1,
            max_position_embeddings=1024,
            rms_norm_eps=1e-5,
            rope_parameters={"rope_theta": 10000.0},
            attention_bias=False,
            index_topk_pattern="FSFSFS",
        )
        self.assertEqual(
            args.indexer_types,
            ["full", "shared", "full", "shared", "full", "shared"],
        )
        model = glm_moe_dsa.Model(args)

        has_indexer = [l.self_attn.indexer is not None for l in model.model.layers]
        self.assertEqual(has_indexer, [True, False, True, False, True, False])

        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        cache = make_prompt_cache(model)
        logits = model(prompt, cache=cache)
        self.assertEqual(logits.shape, (1, 8, args.vocab_size))
        nxt = mx.argmax(logits[0, -1:, :], keepdims=True)
        logits = model(nxt, cache=cache)
        self.assertEqual(logits.shape, (1, 1, args.vocab_size))
        self.assertTrue(mx.all(mx.isfinite(logits)).item())
        mx.eval([c.state for c in cache])

    def test_gemma2(self):
        from mlx_lm.models import gemma2

        args = gemma2.ModelArgs(
            model_type="gemma2",
            hidden_size=128,
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=2,
            head_dim=32,
            rms_norm_eps=1e-4,
            vocab_size=1024,
            num_key_value_heads=2,
        )
        model = gemma2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma2_grouped_query_batched_mask(self):
        # Under GQA, gemma2 makes 5-D scores but the mask stays 4-D.
        # test_gemma2 has repeats == 1, so it does not use this path.
        from mlx_lm.models import gemma2

        args = gemma2.ModelArgs(
            model_type="gemma2",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=8,
            head_dim=16,
            rms_norm_eps=1e-4,
            vocab_size=128,
            num_key_value_heads=4,  # repeats == 2
        )
        model = gemma2.Model(args)
        mx.eval(model.parameters())

        # A batch of n_kv_heads broadcasts without an error, but masks the
        # wrong axis. Other batch sizes raise.
        left_padding = [3, 1, 2, 0]
        B, L = len(left_padding), 6
        tokens = mx.broadcast_to(mx.arange(1, L + 1, dtype=mx.int32), (B, L))

        batched = model(
            tokens,
            cache=[BatchKVCache(left_padding) for _ in range(args.num_hidden_layers)],
        )
        mx.eval(batched)
        self.assertEqual(batched.shape, (B, L, args.vocab_size))

        # Each row on its own, with its padding dropped, is the reference.
        for i, pad in enumerate(left_padding):
            ref = model(
                tokens[i : i + 1, pad:],
                cache=[KVCache() for _ in range(args.num_hidden_layers)],
            )
            mx.eval(ref)
            self.assertTrue(
                mx.allclose(batched[i, pad:], ref[0], atol=1e-4),
                f"row {i} (left_padding={pad}) differs from the unbatched result",
            )

    def test_gemma3_text(self):
        from mlx_lm.models import gemma3_text

        args = gemma3_text.ModelArgs(
            model_type="gemma3_text",
            hidden_size=128,
            num_hidden_layers=12,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            rms_norm_eps=1e-4,
            num_key_value_heads=1,
            sliding_window=1024,
            sliding_window_pattern=6,
        )
        model = gemma3_text.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma3n_kv_shared_layers_ignore_chunking(self):
        # KV-shared layers reuse an earlier layer's cache, which that layer has
        # already advanced by L, so they must not read its offset for RoPE.
        from mlx_lm.models import gemma3n

        args = gemma3n.ModelArgs(
            model_type="gemma3n",
            text_config={
                "model_type": "gemma3n",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-5,
                "vocab_size": 64,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 2,
                "vocab_size_per_layer_input": 64,
                "sliding_window": 8,
                "max_position_embeddings": 128,
                "rope_local_base_freq": 1.0,
                "rope_theta": 1000.0,
                "final_logit_softcapping": 1.0,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "activation_sparsity_pattern": [0.0, 0.0, 0.0, 0.0],
                "hidden_size_per_layer_input": 8,
                "altup_num_inputs": 1,
                "altup_coef_clip": 1.0,
                "altup_correct_scale": True,
                "altup_active_idx": 0,
                "laurel_rank": 4,
            },
        )
        model = gemma3n.Model(args)
        mx.eval(model.parameters())

        def last_logits(chunks):
            cache = model.model.language_model.make_cache()
            for chunk in chunks:
                out = model(mx.array([chunk]), cache=cache)
            return out[:, -1]

        whole = last_logits([[1, 2, 3, 4]])
        chunked = last_logits([[1, 2], [3, 4]])
        self.assertTrue(mx.allclose(whole, chunked).item())

    def test_gemma4_text(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=10,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            vocab_size_per_layer_input=1000,
            num_key_value_heads=1,
            num_kv_shared_layers=4,
            hidden_size_per_layer_input=32,
            sliding_window=8,
            sliding_window_pattern=5,
            final_logit_softcapping=30.0,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                },
            },
        )
        model = gemma4_text.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma4_per_layer_config(self):
        from mlx_lm.models import gemma4

        config = {
            "vocab_size": 32,
            "text_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 2,
                "head_dim": 16,
                "global_head_dim": 32,
                "attention_k_eq_v": True,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "layer_types": ["sliding_attention", "full_attention"] * 2,
            },
        }
        legacy = gemma4.Model(gemma4.ModelArgs.from_dict(copy.deepcopy(config)))
        text_config = config["text_config"]
        head_dim = text_config.pop("global_head_dim")
        kv_heads = text_config.pop("num_global_key_value_heads")
        text_config["per_layer_config"] = {
            "01": {"head_dim": head_dim, "num_key_value_heads": kv_heads},
            "03": {"head_dim": head_dim, "num_key_value_heads": kv_heads},
        }
        model = gemma4.Model(gemma4.ModelArgs.from_dict(config))
        model.load_weights(tree_flatten(legacy.parameters()))

        tokens = mx.array([[1, 2, 3]])
        self.assertTrue(mx.array_equal(model(tokens), legacy(tokens)))

    def test_gemma4_quantized_embedding_preserves_lookup_scale(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=1,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            sliding_window=8,
            sliding_window_pattern=1,
            layer_types=["full_attention"],
            hidden_size_per_layer_input=0,
            vocab_size=4,
            num_kv_shared_layers=0,
        )
        model = gemma4_text.Gemma4TextModel(args)
        model.embed_tokens.weight = mx.ones((4, 32), dtype=mx.float32)
        model.embed_tokens = model.embed_tokens.to_quantized(group_size=32, bits=8)

        token_ids = mx.array([[0, 1]], dtype=mx.int32)
        lookup = model.embed_tokens(token_ids) * model.embed_scale
        logits = model.embed_tokens.as_linear(mx.ones((1, 1, 32), dtype=mx.float32))
        mx.eval(lookup, logits)

        self.assertTrue(
            mx.allclose(
                lookup,
                mx.ones((1, 2, 32), dtype=mx.float32) * (32.0**0.5),
            )
        )
        self.assertTrue(
            mx.allclose(logits, mx.ones((1, 1, 4), dtype=mx.float32) * 32.0)
        )

    def test_gemma4_kv_shared_layers_omit_kv_projections(self):
        """KV-shared layers must not create k_proj/v_proj/k_norm/v_norm so that
        models saved without redundant weights (e.g. via transformers
        save_pretrained) can be loaded with strict=True."""
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=10,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            vocab_size_per_layer_input=1000,
            num_key_value_heads=1,
            num_kv_shared_layers=4,
            hidden_size_per_layer_input=32,
            sliding_window=8,
            sliding_window_pattern=5,
            final_logit_softcapping=30.0,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                },
            },
        )
        model = gemma4_text.Model(args)

        # Non-shared layers (0-5) should have KV projections
        for i in range(6):
            attn = model.model.layers[i].self_attn
            self.assertTrue(attn.has_kv)
            self.assertTrue(hasattr(attn, "k_proj"))
            self.assertTrue(hasattr(attn, "k_norm"))

        # Shared layers (6-9) should NOT have KV projections
        for i in range(6, 10):
            attn = model.model.layers[i].self_attn
            self.assertFalse(attn.has_kv)
            self.assertFalse(hasattr(attn, "k_proj"))
            self.assertFalse(hasattr(attn, "k_norm"))
            self.assertFalse(hasattr(attn, "v_proj"))

        # Verify the model can load weights that omit shared-layer KV params
        weights = dict(tree_flatten(model.parameters()))
        kv_keys = [
            k for k in weights if "k_proj" in k or "v_proj" in k or "k_norm" in k
        ]
        for k in kv_keys:
            # All KV keys should belong to non-shared layers (0-5)
            layer_idx = int(k.split("layers.")[1].split(".")[0])
            self.assertLess(layer_idx, 6)

    def test_gemma4_input_embeddings_reconstruct_per_layer_inputs(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            sliding_window=8,
            sliding_window_pattern=1,
            layer_types=["full_attention", "full_attention"],
            hidden_size_per_layer_input=8,
            vocab_size=32,
            vocab_size_per_layer_input=32,
            num_kv_shared_layers=0,
        )
        model = gemma4_text.Model(args)
        tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
        embeddings = model.model.embed_tokens(tokens)
        per_layer_inputs = model.model._get_per_layer_inputs(tokens)

        direct = model(tokens)
        from_embeddings = model(None, input_embeddings=embeddings)
        explicit = model(
            None,
            input_embeddings=embeddings,
            per_layer_inputs=per_layer_inputs,
        )
        mx.eval(direct, from_embeddings, explicit)

        self.assertTrue(
            mx.allclose(direct.astype(mx.float32), from_embeddings.astype(mx.float32))
        )
        self.assertTrue(
            mx.allclose(direct.astype(mx.float32), explicit.astype(mx.float32))
        )

    def test_gpt_bigcode(self):
        from mlx_lm.models import gpt_bigcode

        args = gpt_bigcode.ModelArgs(
            model_type="gpt_bigcode",
            n_embd=128,
            n_layer=128,
            n_inner=256,
            n_head=4,
            n_positions=1000,
            layer_norm_epsilon=1e-5,
            vocab_size=1024,
        )
        model = gpt_bigcode.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_nemotron(self):
        from mlx_lm.models import nemotron

        args = nemotron.ModelArgs(
            model_type="nemotron",
            hidden_size=128,
            hidden_act="gelu",
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=4,
            norm_eps=1e-5,
            vocab_size=1024,
            num_key_value_heads=2,
        )
        model = nemotron.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_nemotron_h_layer_count_from_block_types(self):
        from mlx_lm.models import nemotron_h

        # transformers derives the layer count from layers_block_type and omits
        # num_hidden_layers, so recent checkpoints do not carry the key.
        config = {
            "model_type": "nemotron_h",
            "vocab_size": 1000,
            "hidden_size": 128,
            "intermediate_size": 128,
            "max_position_embeddings": 1000,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "attention_bias": False,
            "mamba_num_heads": 8,
            "mamba_head_dim": 64,
            "mamba_proj_bias": False,
            "ssm_state_size": 128,
            "conv_kernel": 3,
            "n_groups": 4,
            "mlp_bias": False,
            "layer_norm_epsilon": 1e-4,
            "use_bias": True,
            "use_conv_bias": True,
            "layers_block_type": ["full_attention", "linear_attention", "mlp", "moe"],
        }
        expected = ["*", "M", "-", "E"]

        args = nemotron_h.ModelArgs.from_dict(config)
        self.assertEqual(args.num_hidden_layers, 4)
        self.assertEqual(args.hybrid_override_pattern, expected)

        # The legacy spellings describe the same stack.
        legacy = dict(config, layers_block_type=["attention", "conv", "mlp", "moe"])
        self.assertEqual(
            nemotron_h.ModelArgs.from_dict(legacy).hybrid_override_pattern, expected
        )
        legacy["layers_block_type"] = ["attention", "mamba", "mlp", "moe"]
        self.assertEqual(
            nemotron_h.ModelArgs.from_dict(legacy).hybrid_override_pattern, expected
        )

        # An unmappable block type is reported instead of raising a KeyError.
        unknown = dict(config, layers_block_type=["sliding_attention"] * 4)
        with self.assertRaises(ValueError) as raised:
            nemotron_h.ModelArgs.from_dict(unknown)
        self.assertIn("sliding_attention", str(raised.exception))

    def test_phi3small(self):
        from mlx_lm.models import phi3small

        args = phi3small.ModelArgs(
            model_type="phi3small",
            hidden_size=128,
            dense_attention_every_n_layers=2,
            ff_intermediate_size=256,
            gegelu_limit=1.0,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            layer_norm_epsilon=1e-4,
            vocab_size=100352,
        )
        model = phi3small.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # The dummy tokens are masked in the vocab axis
        out = model(mx.array([[1, 2, 3]]))
        dummy = out[..., model._dummy_tokenizer_ids]
        self.assertTrue(mx.all(dummy == -float("inf")).item())

    def test_phimoe(self):
        from mlx_lm.models import phimoe

        # Near ties share the weight, other picks get 1.
        gates = mx.array([[3.0, 1.0, 0.0, -1.0], [3.0, 2.99, 0.0, -1.0]])
        inds, scores = phimoe.sparsemixer(gates, top_k=2, jitter_eps=0.01)
        self.assertEqual(inds.tolist(), [[0, 1], [0, 1]])
        self.assertTrue(mx.allclose(scores, mx.array([[1.0, 1.0], [0.5025, 1.0]])))
        loss = lambda g: phimoe.sparsemixer(g, top_k=2, jitter_eps=0.01)[1].sum()
        mx.eval(mx.grad(loss)(gates))

        args = phimoe.ModelArgs(
            model_type="phimoe",
            vocab_size=320,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            rope_scaling={
                "long_factor": [1.0] * 16,
                "long_mscale": 1.243163121016122,
                "original_max_position_embeddings": 4096,
                "short_factor": [1.0] * 16,
                "short_mscale": 1.243163121016122,
                "type": "longrope",
            },
        )
        model = phimoe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        args.rope_scaling = None
        model = phimoe.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, nn.RoPE)

    def test_recurrent_gemma(self):
        from mlx_lm.models import recurrent_gemma

        args = recurrent_gemma.ModelArgs(
            model_type="recurrent_gemma",
            hidden_size=128,
            attention_bias=False,
            conv1d_width=3,
            intermediate_size=256,
            logits_soft_cap=1.0,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            attention_window_size=1024,
            vocab_size=1000,
            block_types=["recurrent", "recurrent", "attention"],
        )
        model = recurrent_gemma.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_hunyuan(self):
        from mlx_lm.models import hunyuan

        args = hunyuan.ModelArgs(
            model_type="hunyuan",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
            moe_topk=2,
            num_experts=2,
            num_shared_expert=1,
            use_mixed_mlp_moe=True,
            use_qk_norm=True,
            rope_scaling={
                "alpha": 1000.0,
                "factor": 1.0,
                "type": "dynamic",
            },
            use_cla=True,
            cla_share_factor=2,
        )
        model = hunyuan.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_hunyuan_v1_dense(self):
        from mlx_lm.models import hunyuan_v1_dense

        args = hunyuan_v1_dense.ModelArgs(
            model_type="hunyuan_v1_dense",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
            use_qk_norm=True,
            rope_scaling={
                "alpha": 1000.0,
                "factor": 1.0,
                "type": "dynamic",
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 0.0,
                "original_max_position_embeddings": 8192,
            },
            max_position_embeddings=32768,
        )
        model = hunyuan_v1_dense.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo2(self):
        from mlx_lm.models import olmo2

        args = olmo2.ModelArgs(
            model_type="olmo2",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
        )
        model = olmo2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo_hybrid(self):
        from mlx_lm.models import olmo_hybrid

        args = olmo_hybrid.ModelArgs(
            model_type="olmo_hybrid",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            vocab_size=1000,
            max_position_embeddings=128,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=3,
            linear_allow_neg_eigval=False,
            tie_word_embeddings=False,
            attention_bias=False,
            rope_theta=1000,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        )
        model = olmo_hybrid.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_exaone(self):
        from mlx_lm.models import exaone

        args = exaone.ModelArgs(
            model_type="exaone",
            hidden_size=128,
            num_layers=4,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            vocab_size=1000,
            layer_norm_epsilon=1e-4,
            rope_theta=10000,
        )
        model = exaone.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.num_layers)

    def test_cohere2(self):
        from mlx_lm.models import cohere2

        args = cohere2.ModelArgs(
            model_type="cohere2",
            hidden_size=4096,
            head_dim=128,
            num_hidden_layers=40,
            sliding_window=4096,
            sliding_window_pattern=4,
        )
        model = cohere2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_internlm3(self):
        from mlx_lm.models import internlm3

        args = internlm3.ModelArgs(
            model_type="internlm3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = internlm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_iquestloopcoder(self):
        from mlx_lm.models import iquestloopcoder

        args = iquestloopcoder.ModelArgs(
            model_type="iquestloopcoder",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=32,
            vocab_size=1000,
            rope_theta=500000.0,
            tie_word_embeddings=False,
            loop_num=2,
            loop_window_size=32,
        )
        model = iquestloopcoder.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_nanbeige(self):
        from mlx_lm.models import nanbeige

        args = nanbeige.ModelArgs(
            model_type="nanbeige",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=32,
            vocab_size=1000,
            rope_theta=70000000.0,
            tie_word_embeddings=False,
            num_loops=2,
        )
        model = nanbeige.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_smollm3(self):
        from mlx_lm.models import smollm3

        args = smollm3.ModelArgs(
            model_type="smollm3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = smollm3.Model(args)
        self.model_test_runner(
            model, "smollm3", args.vocab_size, args.num_hidden_layers
        )

    def test_gpt_oss(self):
        from mlx_lm.models import gpt_oss

        args = gpt_oss.ModelArgs(
            model_type="gpt_oss",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            num_key_value_heads=2,
            num_local_experts=16,
            num_experts_per_tok=2,
            sliding_window=128,
            rope_theta=10000,
            vocab_size=10_000,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        model = gpt_oss.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_granitemoehybrid_rope_parameters(self):
        # Regression test: some checkpoints (e.g. Granite 4.0 Hybrid) only
        # provide rope_theta nested under rope_parameters, with no flat
        # rope_theta field, and ship a redundant lm_head.weight even though
        # tie_word_embeddings is True.
        from mlx_lm.models import granitemoehybrid

        config = {
            "model_type": "granitemoehybrid",
            "vocab_size": 1000,
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "max_position_embeddings": 1000,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "attention_bias": False,
            "embedding_multiplier": 1.0,
            "attention_multiplier": 1.0,
            "logits_scaling": 1.0,
            "residual_multiplier": 1.0,
            "mamba_n_heads": 8,
            "mamba_d_head": 16,
            "mamba_proj_bias": False,
            "mamba_d_state": 128,
            "mamba_d_conv": 4,
            "mamba_n_groups": 1,
            "mamba_conv_bias": False,
            "layer_types": ["mamba", "attention", "mamba", "attention"],
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "rope_parameters": {"rope_theta": 1000.0, "rope_type": "default"},
        }
        args = granitemoehybrid.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)

        model = granitemoehybrid.Model(args)
        self.model_test_runner(
            model, args.model_type, config["vocab_size"], config["num_hidden_layers"]
        )

        weights = dict(tree_flatten(model.parameters()))
        weights["lm_head.weight"] = mx.zeros(
            (config["vocab_size"], config["hidden_size"])
        )
        sanitized = model.sanitize(weights)
        self.assertNotIn("lm_head.weight", sanitized)

    def test_granitemoehybrid_padded_batch(self):
        from mlx_lm.generate import BatchGenerator, generate_step
        from mlx_lm.models import granitemoehybrid

        # Regression for #1908: the SSM update must use cache.lengths.
        mx.random.seed(0)
        args = granitemoehybrid.ModelArgs(
            model_type="granitemoehybrid",
            vocab_size=100,
            hidden_size=64,
            intermediate_size=128,
            shared_intermediate_size=128,
            num_hidden_layers=2,
            layer_types=["mamba", "attention"],
            max_position_embeddings=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_bias=False,
            embedding_multiplier=1.0,
            attention_multiplier=0.25,
            logits_scaling=1.0,
            residual_multiplier=1.0,
            rms_norm_eps=1e-5,
            position_embedding_type="nope",
            mamba_n_heads=4,
            mamba_d_head=32,
            mamba_d_state=32,
            mamba_d_conv=4,
            mamba_n_groups=1,
            mamba_proj_bias=False,
            mamba_conv_bias=True,
        )
        model = granitemoehybrid.Model(args)
        # Random init hides the SSM path; strengthen it so the bug shows.
        mamba = model.layers[0].mamba
        mamba.A_log = mx.full(mamba.A_log.shape, -4.0)
        mamba.conv1d.weight = mamba.conv1d.weight * 30

        _, alone = next(generate_step(mx.array([7, 8, 9]), model, max_tokens=1))

        gen = BatchGenerator(model, max_tokens=1)
        uids = gen.insert([list(range(1, 13)), [7, 8, 9]])
        got = {}
        while len(got) < 2:
            for r in gen.next_generated():
                got[r.uid] = r.logprobs
        gen.close()

        err = mx.abs(got[uids[1]] - alone).max().item()
        self.assertLess(err, 1e-5)

    def test_laguna_sanitize(self):
        from mlx_lm.models import laguna

        args = laguna.ModelArgs(
            model_type="laguna",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=4,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            layer_types=["full_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
        )
        model = laguna.Model(args)
        reference = dict(tree_flatten(model.parameters()))

        def check(weights):
            m = laguna.Model(args)
            m.load_weights(list(m.sanitize(weights).items()), strict=True)
            out = m(mx.array([[0, 1, 2]]))
            self.assertEqual(out.shape, (1, 3, args.vocab_size))

        # Native layout loads unchanged.
        check(dict(reference))

        # Public repacks (e.g. mlx-community/Laguna-XS-2.1-bf16) wrap every
        # tensor in a VLM-style `language_model.` prefix.
        check({f"language_model.{k}": v for k, v in reference.items()})

        # The original poolside layout (e.g. poolside/Laguna-S-2.1-bf16):
        # bare router matrix, correction bias under `experts.`, and
        # individually stored experts.
        original = {}
        for k, v in reference.items():
            if k.endswith(".mlp.gate.proj.weight"):
                original[k.replace(".gate.proj.weight", ".gate.weight")] = v
            elif k.endswith(".mlp.gate.e_score_correction_bias"):
                original[k.replace(".gate.", ".experts.")] = v
            elif ".mlp.switch_mlp." in k:
                base, proj_suffix = k.split(".switch_mlp.")
                proj, suffix = proj_suffix.rsplit(".", 1)
                for e in range(args.num_experts):
                    original[f"{base}.experts.{e}.{proj}.{suffix}"] = v[e]
            else:
                original[k] = v
        check(original)

    def test_mimo_v2_flash_attention_value_scale(self):
        from mlx_lm.models import mimo_v2_flash

        config = {
            "model_type": "mimo_v2_flash",
            "num_experts_per_tok": 2,
            "hybrid_layer_pattern": [0, 1],
            "moe_layer_freq": [0, 0],
            "add_swa_attention_sink_bias": True,
            "add_full_attention_sink_bias": False,
            "sliding_window_size": 4,
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "n_shared_experts": None,
            "n_routed_experts": 4,
            "routed_scaling_factor": None,
            "topk_method": "noaux_tc",
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
            "max_position_embeddings": 128,
            "layernorm_epsilon": 1e-5,
            "rope_theta": 1000.0,
            "swa_rope_theta": 1000.0,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "head_dim": 16,
            "v_head_dim": 8,
            "swa_head_dim": 16,
            "swa_v_head_dim": 8,
            "partial_rotary_factor": 0.5,
        }
        value_scale = 0.5
        model = mimo_v2_flash.Model(mimo_v2_flash.ModelArgs.from_dict(config))
        scaled = mimo_v2_flash.Model(
            mimo_v2_flash.ModelArgs.from_dict(
                {**config, "attention_value_scale": value_scale}
            )
        )

        # A scale on the values is equal to the same scale on v_proj.
        weights = tree_flatten(scaled.parameters())
        model.load_weights(
            [
                (k, v * value_scale if k.endswith("v_proj.weight") else v)
                for k, v in weights
            ]
        )
        inputs = mx.array([[0, 1, 2, 3, 4, 5]])
        self.assertTrue(mx.allclose(model(inputs), scaled(inputs)))

    def test_nemotron_labs_diffusion(self):
        from mlx_lm.models import nemotron_labs_diffusion

        args = nemotron_labs_diffusion.ModelArgs(
            model_type="nemotron_labs_diffusion",
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            tie_word_embeddings=False,
            rope_parameters={
                "rope_theta": 10000.0,
                "llama_4_scaling_beta": 0.5,
                "original_max_position_embeddings": 512,
            },
        )
        model = nemotron_labs_diffusion.Model(args)
        self.assertFalse(args.tie_word_embeddings)
        self.assertIsNot(model.model.embed_tokens.weight, model.lm_head.weight)

        reference = dict(tree_flatten(model.parameters()))

        def check(weights):
            m = nemotron_labs_diffusion.Model(args)
            m.load_weights(list(m.sanitize(weights).items()), strict=True)
            out = m(mx.array([[0, 1, 2]]))
            self.assertEqual(out.shape, (1, 3, args.vocab_size))

        # Native layout loads unchanged
        check(dict(reference))

        # NLD checkpoint layout: encoder.* backbone and diffusion_head.*
        nld_raw = {}
        for k, v in reference.items():
            if k.startswith("model."):
                nld_raw["encoder." + k[len("model.") :]] = v
            elif k.startswith("lm_head."):
                nld_raw["diffusion_head." + k[len("lm_head.") :]] = v
            else:
                nld_raw[k] = v
        check(nld_raw)

        # Community repack layout: language_model.* prefix
        check({f"language_model.{k}": v for k, v in reference.items()})

    def test_all_models(self):
        test_configs = [
            {
                "model_type": "nemotron_labs_diffusion",
                "vocab_size": 128,
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-5,
                "max_position_embeddings": 512,
                "tie_word_embeddings": False,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "llama_4_scaling_beta": 0.5,
                    "original_max_position_embeddings": 512,
                },
            },
            {
                "model_type": "mimo_v2",
                "vocab_size": 1000,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 96,
                "v_head_dim": 64,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "swa_head_dim": 96,
                "swa_v_head_dim": 64,
                "swa_rope_theta": 1000.0,
                "sliding_window_size": 32,
                "add_full_attention_sink_bias": False,
                "add_swa_attention_sink_bias": True,
                "hybrid_layer_pattern": [0, 1, 1, 0],
                "moe_layer_freq": [0, 1, 1, 1],
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "topk_method": "noaux_tc",
                "partial_rotary_factor": 0.334,
                "attention_bias": False,
                "attention_value_scale": 0.707,
                "layernorm_epsilon": 1e-5,
                "max_position_embeddings": 1000,
                "rope_theta": 1000.0,
            },
            {
                "model_type": "afm7",
                "vocab_size": 1000,
                "hidden_dim": 256,
                "num_layers": 16,
                "num_hidden_layers": 16,
                "num_kv_reuse_layers": 8,
                "num_heads": 8,
                "num_kv_heads": 4,
            },
            {
                "model_type": "apertus",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "mlp_bias": True,
                "num_attention_heads": 8,
                "attention_bias": False,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 4,
                "max_position_embeddings": 1000,
                "rope_theta": 1000,
                "post_norm": True,
                "qk_norm": True,
                "tie_word_embeddings": False,
            },
            {
                "model_type": "baichuan_m1",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rope_theta": 1000,
                "sliding_window": 128,
                "sliding_window_layers": [0, 2],
                "conv_window": 2,
                "rms_norm_eps": 1e-5,
            },
            {
                "model_type": "bailing_moe",
                "hidden_size": 64,
                "intermediate_size": 128,
                "max_position_embeddings": 1000,
                "moe_intermediate_size": 128,
                "num_experts": 4,
                "num_shared_experts": 1,
                "norm_topk_prob": True,
                "num_attention_heads": 4,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "vocab_size": 1000,
                "first_k_dense_replace": 2,
            },
            {
                "model_type": "dots1",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "max_position_embeddings": None,
                "num_key_value_heads": 2,
                "first_k_dense_replace": 1,
                "moe_intermediate_size": 64,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "norm_topk_prob": True,
                "num_experts_per_tok": 1,
                "rope_theta": 1000,
                "routed_scaling_factor": 1.0,
            },
            {
                "hidden_size": 128,
                "intermediate_size": 128,
                "model_type": "ernie4_5",
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": None,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "rope_theta": 10000,
                "use_bias": False,
                "tie_word_embeddings": True,
            },
            {
                "hidden_size": 128,
                "intermediate_size": 128,
                "model_type": "ernie4_5_moe",
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "rope_theta": 1000,
                "use_bias": False,
                "tie_word_embeddings": False,
                "moe_num_experts": 4,
            },
            {
                "model_type": "exaone4",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "vocab_size": 1000,
                "rms_norm_eps": 1e-5,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "rope_theta": 10000,
                "layer_norm_epsilon": 1e-5,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "tie_word_embeddings": False,
                "rope_scaling": None,
                "sliding_window": 8,
                "sliding_window_pattern": "LLGL",
            },
            {
                "model_type": "gemma4",
                "num_hidden_layers": 10,
                "vocab_size": 1000,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 128,
                    "num_hidden_layers": 10,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "head_dim": 32,
                    "global_head_dim": 64,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 1000,
                    "vocab_size_per_layer_input": 1000,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 4,
                    "hidden_size_per_layer_input": 32,
                    "sliding_window": 8,
                    "sliding_window_pattern": 5,
                    "final_logit_softcapping": 30.0,
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "rope_parameters": {
                        "full_attention": {
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                        },
                    },
                },
            },
            {
                "model_type": "gemma3n",
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "text_config": {
                    "model_type": "gemma3n",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "head_dim": 32,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 2,
                    "vocab_size_per_layer_input": 1000,
                    "sliding_window": 8,
                    "max_position_embeddings": 1000,
                    "rope_local_base_freq": 1.0,
                    "rope_theta": 1000.0,
                    "final_logit_softcapping": 1.0,
                    "layer_types": [
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "activation_sparsity_pattern": [0.5, 0.5, 0.5, 0.5],
                    "hidden_size_per_layer_input": 256,
                    "altup_num_inputs": 4,
                    "altup_coef_clip": 1.0,
                    "altup_correct_scale": True,
                    "altup_active_idx": 0,
                    "laurel_rank": 8,
                },
            },
            {
                "model_type": "glm4",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "attention_bias": False,
                "head_dim": 64,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "partial_rotary_factor": 0.5,
                "rope_theta": 1000,
            },
            {
                "model_type": "glm4_moe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "max_position_embeddings": 1000,
                "moe_intermediate_size": 128,
                "norm_topk_prob": True,
                "num_attention_heads": 4,
                "n_group": 2,
                "head_dim": 32,
                "topk_group": 1,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "routed_scaling_factor": 1.0,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "rope_scaling": None,
                "use_qk_norm": True,
                "tie_word_embeddings": False,
                "attention_bias": False,
                "partial_rotary_factor": 0.5,
            },
            {
                "model_type": "glm4_moe_lite",
                "vocab_size": 1000,
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "routed_scaling_factor": 1.0,
                "kv_lora_rank": 8,
                "q_lora_rank": 8,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 16,
                "v_head_dim": 8,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "n_group": 1,
                "topk_group": 1,
                "num_experts_per_tok": 2,
                "moe_layer_freq": 1,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "rope_scaling": None,
                "attention_bias": False,
                "partial_rotary_factor": 1.0,
                "tie_word_embeddings": False,
                "num_nextn_predict_layers": 1,
            },
            {
                "model_type": "granite",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "logits_scaling": 1.0,
                "attention_multiplier": 1.0,
                "embedding_multiplier": 1.0,
                "residual_multiplier": 1.0,
                "max_position_embeddings": 1000,
                "num_key_value_heads": 2,
                "attention_bias": False,
                "mlp_bias": False,
                "rope_theta": 1000,
            },
            {
                "model_type": "granitemoe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "logits_scaling": 1.0,
                "attention_multiplier": 1.0,
                "embedding_multiplier": 1.0,
                "residual_multiplier": 1.0,
                "max_position_embeddings": 1000,
                "num_key_value_heads": 2,
                "attention_bias": False,
                "rope_theta": 1000,
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
            },
            {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "attention_bias": False,
                "head_dim": 64,
                "max_position_embeddings": 1000,
                "mlp_bias": False,
                "model_type": "helium",
                "rope_theta": 1000,
                "tie_word_embeddings": False,
            },
            {
                "text_config": {
                    "vocab_size": 1000,
                    "hidden_size": 128,
                    "intermediate_size": 128,
                    "moe_intermediate_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "n_shared_experts": 1,
                    "n_routed_experts": 4,
                    "kv_lora_rank": 32,
                    "q_lora_rank": 32,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 16,
                    "qk_nope_head_dim": 16,
                },
                "model_type": "kimi_vl",
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "lfm2-vl",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "lfm2",
                    "vocab_size": 1000,
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 1000,
                    "norm_eps": 1e-5,
                    "conv_bias": False,
                    "conv_L_cache": 3,
                    "block_dim": 128,
                    "block_ff_dim": 128,
                    "block_multiple_of": 4,
                    "block_ffn_dim_multiplier": 2,
                    "block_auto_adjust_ff_dim": True,
                    "layer_types": ["full_attention", "", "full_attention", ""],
                    "rope_theta": 1000,
                },
            },
            {
                "model_type": "laguna",
                "vocab_size": 10_000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "rms_norm_eps": 1e-6,
                "sliding_window": 4,
                "partial_rotary_factor": 0.5,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "moe_routed_scaling_factor": 2.5,
                "moe_router_score_func": "sqrtsoftplus",
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                "num_attention_heads_per_layer": [4, 4, 4, 4],
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "yarn",
                        "rope_theta": 500000.0,
                        "factor": 8.0,
                        "original_max_position_embeddings": 4096,
                        "beta_slow": 1.0,
                        "beta_fast": 32.0,
                        "partial_rotary_factor": 0.5,
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                    },
                },
            },
            {
                "model_type": "llama4",
                "text_config": {
                    "attention_bias": False,
                    "attention_chunk_size": 8,
                    "head_dim": 32,
                    "hidden_size": 128,
                    "interleave_moe_layer_step": 2,
                    "intermediate_size": 128,
                    "intermediate_size_mlp": 128,
                    "max_position_embeddings": 1000,
                    "model_type": "llama4",
                    "num_attention_heads": 4,
                    "num_experts_per_tok": 1,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 2,
                    "num_local_experts": 2,
                    "rms_norm_eps": 1e-4,
                    "rope_scaling": None,
                    "rope_theta": 1000,
                    "use_qk_norm": True,
                    "vocab_size": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "longcat_flash_ngram",
                "attention_method": "MLA",
                "zero_expert_type": "identity",
                "hidden_size": 128,
                "ffn_hidden_size": 128,
                "moe_topk": 2,
                "expert_ffn_hidden_size": 128,
                "n_routed_experts": 2,
                "zero_expert_num": 2,
                "num_layers": 4,
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "mla_scale_q_lora": True,
                "mla_scale_kv_lora": True,
                "attention_bias": False,
            },
            {
                "model_type": "longcat_flash",
                "attention_method": "MLA",
                "zero_expert_type": "identity",
                "hidden_size": 128,
                "ffn_hidden_size": 128,
                "moe_topk": 2,
                "expert_ffn_hidden_size": 128,
                "n_routed_experts": 2,
                "zero_expert_num": 2,
                "num_layers": 4,
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "mla_scale_q_lora": True,
                "mla_scale_kv_lora": True,
                "attention_bias": False,
            },
            {
                "model_type": "longcat2",
                "attention_method": "MLA",
                "zero_expert_type": "identity",
                "hidden_size": 128,
                "ffn_hidden_size": 128,
                "moe_topk": 2,
                "expert_ffn_hidden_size": 128,
                "n_routed_experts": 2,
                "zero_expert_num": 2,
                "num_layers": 4,
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "mla_scale_q_lora": True,
                "mla_scale_kv_lora": True,
                "attention_bias": False,
                "use_longcat_dsa": True,
                "index_head_dim": 8,
                "index_n_heads": 2,
                "index_topk": 4,
                "index_init_tokens": 1,
                "index_local_tokens": 2,
                "index_k_norm_type": "rms",
                "cli_factor": 2,
                "oe_vocab_size_ratio": 2.5,
                "oe_neighbor_num": 5,
                "oe_split_num": 4,
                "eos_token_id": 2,
            },
            {
                "model_type": "mimo",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
            },
            {
                "model_type": "nemotron-nas",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "rms_norm_eps": 1e-5,
                "vocab_size": 128256,
                "block_configs": [
                    {
                        "attention": {
                            "n_heads_in_group": 8,
                            "no_op": False,
                            "replace_with_linear": False,
                        },
                        "ffn": {
                            "ffn_mult": 1.3125,
                            "no_op": False,
                            "replace_with_linear": False,
                        },
                    },
                ]
                * 4,
            },
            {
                "model_type": "nemotron_h",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "attention_bias": False,
                "mamba_num_heads": 8,
                "mamba_head_dim": 64,
                "mamba_proj_bias": False,
                "ssm_state_size": 128,
                "conv_kernel": 3,
                "n_groups": 4,
                "time_step_limit": [1.0, 2.0],
                "mlp_bias": False,
                "layer_norm_epsilon": 1e-4,
                "rms_norm_eps": 1e-5,
                "use_bias": True,
                "use_conv_bias": True,
                "residual_in_fp32": True,
                "hybrid_override_pattern": ["*", "M", "*", "M"],
            },
            {
                "model_type": "olmoe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_experts": 4,
                "num_experts_per_tok": 2,
            },
            {
                "model_type": "pixtral",
                "text_config": {
                    "model_type": "llama",
                    "hidden_size": 1024,
                    "num_hidden_layers": 4,
                    "intermediate_size": 2048,
                    "num_attention_heads": 4,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "qwen3_vl_moe",
                "text_config": {
                    "model_type": "qwen3_moe",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5,
                    "head_dim": 32,
                    "vocab_size": 1000,
                    "decoder_sparse_step": 1,
                    "mlp_only_layers": [],
                    "num_experts_per_tok": 2,
                    "num_experts": 4,
                    "moe_intermediate_size": 128,
                    "rope_theta": 1000,
                    "max_position_embeddings": 1000,
                    "tie_word_embeddings": False,
                    "norm_topk_prob": True,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "qwen3_vl",
                "text_config": {
                    "model_type": "qwen3",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                    "head_dim": 32,
                    "max_position_embeddings": 1000,
                    "tie_word_embeddings": False,
                    "rope_theta": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "sarvam_moe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "head_dim": 32,
                "vocab_size": 1000,
                "num_experts": 4,
                "num_shared_experts": 1,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "first_k_dense_replace": 1,
                "rope_theta": 1000.0,
                "max_position_embeddings": 1000,
                "tie_word_embeddings": False,
                "use_qk_norm": True,
                "moe_router_enable_expert_bias": True,
                "routed_scaling_factor": 2.5,
            },
            {
                "model_type": "seed_oss",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "head_dim": 64,
            },
            {
                "model_type": "Klear",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "attention_bias": False,
                "mlp_only_layers": [0],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 2,
                "n_shared_experts": 1,
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 4,
                "rope_theta": 1000.0,
                "max_position_embeddings": 1000,
                "norm_topk_prob": True,
            },
            {
                "model_type": "lille-130m",
                "block_size": 128,
                "num_hidden_layers": 4,
                "n_layer": 4,
                "n_head": 4,
                "n_kv_heads": 4,
                "n_embd": 128,
                "vocab_size": 1000,
                "rope_theta": 1000,
                "layer_norm_eps": 1e-5,
            },
            {
                "model_type": "granitemoehybrid",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "attention_bias": False,
                "embedding_multiplier": 1.0,
                "attention_multiplier": 1.0,
                "logits_scaling": 1.0,
                "residual_multiplier": 1.0,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "shared_intermediate_size": 128,
                "mamba_n_heads": 8,
                "mamba_d_head": 16,
                "mamba_proj_bias": False,
                "mamba_d_state": 128,
                "mamba_d_conv": 4,
                "mamba_n_groups": 1,
                "mamba_conv_bias": False,
                "layer_types": ["mamba", "attention", "mamba", "attention"],
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000.0,
            },
            {
                "model_type": "glm",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "head_dim": 32,
                "num_key_value_heads": 2,
            },
            {
                "model_type": "llama4_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "intermediate_size_mlp": 128,
                "rope_theta": 1000.0,
                "head_dim": 8,
                "tie_word_embeddings": False,
                "no_rope_layers": [0, 0, 1, 1],
                "use_qk_norm": True,
            },
            {
                "model_type": "mamba2",
                "num_heads": 8,
                "head_dim": 16,
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "state_size": 32,
                "num_hidden_layers": 4,
                "layer_norm_epsilon": 1e-4,
                "conv_kernel": 3,
                "n_groups": 4,
                "use_bias": False,
                "use_conv_bias": False,
                "tie_word_embeddings": True,
                "time_step_limit": (0.01, 10),
                "time_step_rank": "auto",
            },
            {
                "model_type": "olmo3",
                "num_heads": 8,
                "head_dim": 16,
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "rope_theta": 1000,
                "num_hidden_layers": 8,
                "rms_norm_eps": 1e-4,
                "sliding_window": 128,
                "tie_word_embeddings": True,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "aion_instruct",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 6,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "rms_norm_eps": 1e-6,
                "sliding_window": 8,
                "max_position_embeddings": 256,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "yarn",
                        "rope_theta": 32000,
                        "factor": 16.0,
                        "original_max_position_embeddings": 64,
                        "beta_fast": 32.0,
                        "beta_slow": 1.0,
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 32000,
                    },
                },
            },
            {
                "model_type": "jamba",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "attn_layer_offset": 1,
                "attn_layer_period": 2,
                "expert_layer_offset": 1,
                "expert_layer_period": 2,
                "mamba_d_conv": 4,
                "mamba_d_state": 128,
                "mamba_expand": 128,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "rms_norm_eps": 1e-5,
                "max_position_embeddings": 1000,
                "vocab_size": 1000,
            },
            {
                "model_type": "zamba2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "mamba_d_conv": 4,
                "mamba_d_state": 16,
                "mamba_expand": 2,
                "n_mamba_heads": 8,
                "mamba_ngroups": 1,
                "hybrid_layer_ids": [2, 5],
                "adapter_rank": 32,
                "num_mem_blocks": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "max_position_embeddings": 1000,
                "vocab_size": 1000,
            },
            {
                "model_type": "nanochat",
                "hidden_size": 1280,
                "num_hidden_layers": 20,
                "vocab_size": 32,
                "intermediate_size": 128,
            },
            {
                "model_type": "minimax",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "max_position_embeddings": 1000,
                "num_experts_per_tok": 2,
                "num_local_experts": 8,
                "shared_intermediate_size": 128,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-4,
                "rope_theta": 1000,
                "rotary_dim": 16,
                "vocab_size": 1000,
            },
            {
                "model_type": "bailing_moe_linear",
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "intermediate_size": 2048,
                "moe_intermediate_size": 1024,
                "num_experts_per_tok": 2,
                "num_experts": 4,
                "norm_topk_prob": True,
                "num_shared_experts": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 10_000,
                "rope_theta": 1000,
                "first_k_dense_replace": 0,
                "layer_group_size": 2,
                "group_norm_size": 1,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "bailing_hybrid",
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "n_group": 2,
                "topk_group": 1,
                "first_k_dense_replace": 1,
                "layer_group_size": 2,
                "group_norm_size": 4,
                "vocab_size": 1000,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "max_position_embeddings": 1000,
                "routed_scaling_factor": 2.5,
                "head_dim": 64,
                "kv_lora_rank": 64,
                "q_lora_rank": 96,
                "qk_rope_head_dim": 16,
                "qk_nope_head_dim": 32,
                "v_head_dim": 32,
                "rope_interleave": True,
                "partial_rotary_factor": 0.5,
                "use_qk_norm": True,
                "score_function": "sigmoid",
                "norm_topk_prob": True,
                "moe_router_enable_expert_bias": True,
            },
            {
                "model_type": "qwen3_next",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "shared_expert_intermediate_size": 128,
                "mlp_only_layers": [0],
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "qwen3_5",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": 128,
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "kimi_linear",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "head_dim": 32,
                "rope_theta": 100.0,
                "rms_norm_eps": 1e-6,
                "linear_attn_config": {
                    "num_heads": 8,
                    "head_dim": 32,
                    "kda_layers": [1],
                },
                "model_max_length": 1000,
                "num_experts": 2,
                "moe_intermediate_size": 128,
                "kv_lora_rank": 8,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
            },
            {
                "model_type": "kimi_k3",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "kimi_linear",
                    "vocab_size": 1000,
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "intermediate_size": 96,
                    "rms_norm_eps": 1e-5,
                    "hidden_act": "situ",
                    "activation_situ_beta": 4.0,
                    "activation_situ_linear_beta": 25.0,
                    "linear_attn_config": {
                        "kda_layers": [1, 2, 3],
                        "full_attn_layers": [4],
                        "num_heads": 2,
                        "head_dim": 32,
                        "short_conv_kernel_size": 4,
                        "gate_lower_bound": -5.0,
                        "use_full_rank_gate": True,
                    },
                    "num_experts": 8,
                    "moe_intermediate_size": 32,
                    "q_lora_rank": 24,
                    "kv_lora_rank": 16,
                    "qk_nope_head_dim": 16,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 16,
                    "mla_use_nope": True,
                    "mla_use_output_gate": True,
                    "num_experts_per_token": 2,
                    "num_shared_experts": 1,
                    "first_k_dense_replace": 1,
                    "routed_expert_hidden_size": 32,
                    "latent_moe_use_norm": True,
                    "attn_res_block_size": 2,
                },
            },
            {
                "model_type": "afmoe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "head_dim": 32,
                "rope_theta": 100.0,
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
            },
            {
                "model_type": "deepseek_v32",
                "vocab_size": 1024,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "n_routed_experts": 4,
                "n_group": 2,
                "topk_group": 1,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "kv_lora_rank": 4,
                "q_lora_rank": 4,
                "qk_rope_head_dim": 32,
                "v_head_dim": 16,
                "qk_nope_head_dim": 32,
                "rope_scaling": {
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "factor": 40,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": 4096,
                    "type": "yarn",
                },
            },
            {
                "model_type": "mimo_v2_flash",
                "num_experts_per_tok": 2,
                "hybrid_layer_pattern": [0, 1, 0, 1],
                "moe_layer_freq": [0, 1, 0, 1],
                "add_swa_attention_sink_bias": True,
                "add_full_attention_sink_bias": False,
                "sliding_window_size": 32,
                "vocab_size": 1000,
                "hidden_size": 512,
                "intermediate_size": 512,
                "moe_intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "n_shared_experts": 1,
                "n_routed_experts": 8,
                "routed_scaling_factor": None,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "n_group": 2,
                "topk_group": 1,
                "max_position_embeddings": 1000,
                "layernorm_epsilon": 1e-5,
                "rope_theta": 1000.0,
                "swa_rope_theta": 1000.0,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "head_dim": 128,
                "v_head_dim": 64,
                "swa_head_dim": 128,
                "swa_v_head_dim": 64,
                "partial_rotary_factor": 0.5,
                "attention_value_scale": 0.707,
            },
            {
                "model_type": "rwkv7",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "norm_eps": 1e-5,
                "head_dim": 32,
                "num_hidden_layers": 4,
                "a_low_rank_dim": 16,
                "v_low_rank_dim": 16,
                "gate_low_rank_dim": 16,
                "decay_low_rank_dim": 16,
            },
            {
                "model_type": "exaone_moe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": True,
                "sliding_window": 32,
                "max_position_embeddings": 1000,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000.0,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "is_moe_layer": [False, True, True, True],
                "tie_word_embeddings": False,
            },
            {
                "model_type": "youtu_llm",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "kv_lora_rank": 128,
                "q_lora_rank": 256,
            },
            {
                "model_type": "telechat3",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 128,
                "rope_theta": 10000.0,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "minimax_m3_vl",
                "vocab_size": 128,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "minimax_m3_vl",
                    "vocab_size": 128,
                    "hidden_size": 64,
                    "intermediate_size": 32,
                    "dense_intermediate_size": 64,
                    "shared_intermediate_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "rotary_dim": 8,
                    "num_local_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_layer_freq": [0, 0, 1, 1],
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 1000.0,
                    "max_position_embeddings": 1000,
                },
            },
            {
                "model_type": "talkie",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "head_dim": 32,
                "intermediate_size": 256,
                "rope_theta": 1000.0,
                "max_position_embeddings": 256,
            },
            {
                "model_type": "muse_glimmer",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "sliding_window": 8,
                "qk_scale_factor": 3.87,
                "rope_theta": 100.0,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
            },
            {
                # full_attention_interval == num_hidden_layers exercises both
                # a GDN (linear) cache and a KV cache in one forward.
                "model_type": "interns2_mobius",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "num_experts": 8,
                "num_experts_per_tok": 4,
                "num_blocks": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "rms_norm_eps": 1e-6,
                "vocab_size": 1000,
                "rope_theta": 1e7,
                "partial_rotary_factor": 0.25,
                "max_position_embeddings": 1000,
                "full_attention_interval": 4,
            },
        ]
        for config in test_configs:
            model_type = config["model_type"]
            with self.subTest(f"Testing {model_type}", model_type=model_type):
                arch = importlib.import_module(f"mlx_lm.models.{model_type}")
                args = arch.ModelArgs.from_dict(config)
                model = arch.Model(args)
                self.model_test_runner(
                    model,
                    args.model_type,
                    config["vocab_size"],
                    config["num_hidden_layers"],
                )

    def test_minimax_m3_vl(self):
        from mlx_lm.generate import _merge_caches
        from mlx_lm.models import minimax_m3_vl

        blk, topk = 4, 2
        budget = blk * topk
        base = {
            "model_type": "minimax_m3_vl",
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 32,
            "dense_intermediate_size": 32,
            "shared_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rotary_dim": 8,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000.0,
            "max_position_embeddings": 512,
            "mlp_layer_types": ["dense", "sparse"],
            "layer_types": ["full_attention", "minimax_m3_sparse"],
            "index_n_heads": 2,
            "index_head_dim": 8,
            "index_block_size": blk,
            "index_topk_blocks": topk,
            "index_local_blocks": 1,
        }

        def build(**overrides):
            config = {
                "model_type": "minimax_m3_vl",
                "text_config": {**base, **overrides},
            }
            return minimax_m3_vl.Model(minimax_m3_vl.ModelArgs.from_dict(config))

        model = build()
        self.assertEqual([l.is_moe for l in model.layers], [False, True])
        self.assertEqual(
            [l.self_attn.is_sparse_attn for l in model.layers], [False, True]
        )

        # The published config nests the same values.
        nested = build(
            layer_types=None,
            index_block_size=None,
            sparse_attention_config={
                "use_sparse_attention": True,
                "sparse_num_index_heads": 2,
                "sparse_index_dim": 8,
                "sparse_block_size": blk,
                "sparse_topk_blocks": topk,
                "sparse_local_block": 1,
                "sparse_attention_freq": [0, 1],
            },
        )
        self.assertEqual(
            [l.self_attn.is_sparse_attn for l in nested.layers], [False, True]
        )

        dense = build(index_block_size=None)
        model.update(dense.parameters())
        for n in (budget, budget + blk):
            x = mx.arange(n)[None] % base["vocab_size"]
            same = bool(mx.allclose(model(x), dense(x), atol=1e-5))
            self.assertEqual(same, n <= budget, f"length {n}")

        # A batched cache holds a per-row offset array and advances it in place.
        n = budget * 5
        ids = mx.arange(n)[None] % base["vocab_size"]
        want = model(ids)
        got = model(ids, cache=_merge_caches([model.make_cache()]))
        self.assertTrue(mx.allclose(got, want, atol=1e-5))

    def test_llama4_chunked_kv_cache(self):
        self._on_cpu()
        # Regression test for ChunkedKVCache.maybe_trim_front: it must trim on
        # the number of valid cached tokens, not on the padded buffer size.
        # When the chunk size is smaller than the cache allocation step, the old
        # logic dropped live tokens on the first decode step, so incremental
        # generation diverged from a single full forward pass.
        from mlx_lm.models import llama4

        args = llama4.ModelArgs.from_dict(
            {
                "model_type": "llama4",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "attention_bias": False,
                    "attention_chunk_size": 4,
                    "head_dim": 32,
                    "hidden_size": 128,
                    "interleave_moe_layer_step": 2,
                    "intermediate_size": 128,
                    "intermediate_size_mlp": 128,
                    "max_position_embeddings": 1000,
                    "model_type": "llama4",
                    "num_attention_heads": 4,
                    "num_experts_per_tok": 1,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 2,
                    "num_local_experts": 2,
                    "rms_norm_eps": 1e-4,
                    "rope_scaling": None,
                    "rope_theta": 1000,
                    "use_qk_norm": True,
                    "vocab_size": 1000,
                },
            }
        )
        model = llama4.Model(args)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        # A sequence several chunks long so the trim path runs repeatedly.
        tokens = mx.array([list(range(1, 13))])
        full = model(tokens)

        cache = make_prompt_cache(model)
        step = [model(tokens[:, :1], cache=cache)]
        for i in range(1, tokens.shape[1]):
            step.append(model(tokens[:, i : i + 1], cache=cache))
        step = mx.concatenate(step, axis=1)

        self.assertTrue(mx.allclose(full, step, atol=1e-3, rtol=1e-3))

    def test_interns2_mobius_router_topk(self):
        from mlx_lm.models.interns2_mobius import router_topk

        k = 4
        for rows, n in [(1, 8), (16, 32), (128, 64)]:
            logits = mx.random.normal(shape=(rows, n))
            # Duplicate the first columns so tied logits exercise the tie-break.
            logits = mx.concatenate([logits, logits[:, :4]], axis=-1)

            k_inds, k_scores = router_topk(logits, k, use_kernel=True)
            o_inds, o_scores = router_topk(logits, k, use_kernel=False)

            # A tie straddling the k-boundary is picked either way (both are
            # correct), so the index sets can differ; the selected *logit
            # values* and their softmax weights are the invariant.
            k_vals = mx.sort(mx.take_along_axis(logits, k_inds, axis=-1), axis=-1)
            o_vals = mx.sort(mx.take_along_axis(logits, o_inds, axis=-1), axis=-1)
            self.assertTrue(mx.allclose(k_vals, o_vals, atol=1e-6))
            self.assertTrue(
                mx.allclose(
                    mx.sort(k_scores, axis=-1), mx.sort(o_scores, axis=-1), atol=1e-6
                )
            )
            self.assertEqual(k_inds.dtype, mx.uint32)

    def test_ssm(self):
        # On the GPU, so the fused kernel is what's checked (on the CPU
        # ssm_update is ssm_attn). The ops path's float32 matmuls run as
        # tf32 there by default (MLX_ENABLE_TF32): ~1e-3 apart from the
        # kernel, hence the tolerance below.
        for batch_size in [1, 2]:
            for n_group in [1, 4]:
                num_heads = 48
                head_dim = 64
                state_dim = 128

                hidden_states = mx.random.normal(
                    shape=(batch_size, 1, num_heads, head_dim)
                )
                B = mx.random.normal(shape=(batch_size, 1, n_group, state_dim))
                C = mx.random.normal(shape=(batch_size, 1, n_group, state_dim))
                dt = mx.random.normal(shape=(batch_size, 1, num_heads))
                dt_bias = mx.random.normal(shape=(num_heads,))
                A_log = mx.random.normal(shape=(num_heads,))
                D = mx.random.normal(shape=(num_heads,))
                state = mx.random.normal(
                    shape=(batch_size, num_heads, head_dim, state_dim)
                )

                out, out_state = ssm_attn(
                    hidden_states, A_log, B, C, D, dt, dt_bias, state
                )
                out_c, out_state_c = ssm_update(
                    hidden_states, A_log, B, C, D, dt, dt_bias, state
                )
                self.assertTrue(mx.allclose(out, out_c, atol=5e-3, rtol=5e-3))
                self.assertTrue(
                    mx.allclose(out_state, out_state_c, atol=5e-3, rtol=5e-3)
                )

    def test_ssm_masked(self):
        batch_size = 1
        n_group = 1
        num_heads = 48
        head_dim = 64
        state_dim = 128
        seq_len = 4
        pad = 2

        hidden_states = mx.random.normal(
            shape=(batch_size, seq_len + pad, num_heads, head_dim)
        )
        B = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        C = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        dt = mx.random.normal(shape=(batch_size, seq_len + pad, num_heads))
        dt_bias = mx.random.normal(shape=(num_heads,))
        A_log = mx.random.normal(shape=(num_heads,))
        D = mx.random.normal(shape=(num_heads,))
        out, out_state = ssm_attn(
            hidden_states[:, pad:],
            A_log,
            B[:, pad:],
            C[:, pad:],
            D,
            dt[:, pad:],
            dt_bias,
        )
        mask = mx.array([[False] * pad + [True] * seq_len])
        out_m, out_state_m = ssm_attn(
            hidden_states, A_log, B, C, D, dt, dt_bias, mask=mask
        )
        out_m = out_m[:, pad:]
        self.assertTrue(mx.allclose(out, out_m, atol=1e-4, rtol=1e-4))
        self.assertTrue(mx.allclose(out_state, out_state_m, atol=1e-4, rtol=1e-4))

    def test_ssm_right_pad(self):
        batch_size = 1
        n_group = 1
        num_heads = 48
        head_dim = 64
        state_dim = 128
        seq_len = 4
        pad = 2

        hidden_states = mx.random.normal(
            shape=(batch_size, seq_len + pad, num_heads, head_dim)
        )
        B = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        C = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        dt = mx.random.normal(shape=(batch_size, seq_len + pad, num_heads))
        dt_bias = mx.random.normal(shape=(num_heads,))
        A_log = mx.random.normal(shape=(num_heads,))
        D = mx.random.normal(shape=(num_heads,))
        state = mx.random.normal(shape=(batch_size, num_heads, head_dim, state_dim))
        out, out_state = ssm_attn(
            hidden_states[:, :-pad],
            A_log,
            B[:, :-pad],
            C[:, :-pad],
            D,
            dt[:, :-pad],
            dt_bias,
            state,
        )
        mask = mx.array([[True] * seq_len + [False] * pad])
        lengths = mx.array([seq_len])
        out_m, out_state_m = ssm_attn(
            hidden_states,
            A_log,
            B,
            C,
            D,
            dt,
            dt_bias,
            state,
            mask=mask,
            lengths=lengths,
        )
        out_m = out_m[:, :-pad]
        self.assertTrue(mx.allclose(out, out_m, atol=1e-4, rtol=1e-4))
        self.assertTrue(mx.allclose(out_state, out_state_m, atol=1e-4, rtol=1e-4))

    def test_gated_delta(self):
        mx.random.seed(0)
        for B in [1, 2]:
            for T in [1, 2]:
                Hk = 16
                Hv = 32
                Dk = 128
                Dv = 128

                q = mx.random.normal(shape=(B, T, Hk, Dk))
                k = mx.random.normal(shape=(B, T, Hk, Dk))
                v = mx.random.normal(shape=(B, T, Hv, Dv))
                g = mx.random.uniform(shape=(B, T, Hv))
                beta = mx.random.uniform(shape=(B, T, Hv))
                state = mx.random.normal(shape=(B, Hv, Dk, Dv))

                y_op, st_op = gated_delta_ops(q, k, v, g, beta, state)
                y_c, st_c = gated_delta_kernel(q, k, v, g, beta, state)
                self.assertTrue(mx.allclose(y_op, y_c, rtol=1e-4, atol=1e-4))
                self.assertTrue(mx.allclose(st_op, st_c, rtol=1e-4, atol=1e-4))

    def test_gated_delta_lower_bound(self):
        mx.random.seed(0)
        q = mx.random.normal(shape=(1, 2, 2, 4))
        k = mx.random.normal(shape=(1, 2, 2, 4))
        v = mx.random.normal(shape=(1, 2, 2, 3))
        a = mx.random.normal(shape=(1, 2, 2, 4))
        b = mx.random.normal(shape=(1, 2, 2))
        A_log = mx.log(mx.array([1.0, 2.0]))[:, None]
        dt_bias = mx.random.normal(shape=(2, 4))
        lower_bound = -5.0

        g = mx.exp(
            lower_bound * mx.sigmoid(mx.exp(A_log) * (a.astype(mx.float32) + dt_bias))
        )
        expected, expected_state = gated_delta_ops(q, k, v, g, mx.sigmoid(b))
        output, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            use_kernel=False,
            lower_bound=lower_bound,
        )

        self.assertTrue(mx.allclose(output, expected))
        self.assertTrue(mx.allclose(state, expected_state))

    def test_gated_delta_contract(self):
        # HF reference recurrence: the helper must not apply any readout scale
        # of its own, since callers fold the Dk**-0.5 factor into q. Adding a
        # Dv**-0.5 scale at this boundary would multiply the output by 0.088
        # (Dv=128) and fail below.
        def softplus(x):
            return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

        def sigmoid(x):
            return 1.0 / (1.0 + np.exp(-x))

        def rms_norm(x, eps):
            d = x.shape[-1]
            return np.sqrt(d) * x / np.sqrt((x * x).sum(-1, keepdims=True) + d * eps)

        def hf_recurrence(q, k, v, g_log, beta):
            B, T, Hk, Dk = k.shape
            Hv, Dv = v.shape[-2:]
            rep = Hv // Hk
            q = np.repeat(q, rep, -2)
            k = np.repeat(k, rep, -2)
            state = np.zeros((B, Hv, Dk, Dv))
            out = np.zeros((B, T, Hv, Dv))
            for t in range(T):
                decay = np.exp(g_log[:, t])
                if decay.ndim == 3:
                    state *= decay[..., None]
                else:
                    state *= decay[..., None, None]
                k_t, q_t, v_t = k[:, t], q[:, t], v[:, t]
                beta_t = beta[:, t][..., None]
                mem = (state * k_t[..., None]).sum(-2)
                delta = (v_t - mem) * beta_t
                state += k_t[..., None] * delta[..., None, :]
                out[:, t] = (state * q_t[..., None]).sum(-2)
            return out

        def run_case(Hk, Hv, Dk, Dv, vector_gate, rms_eps):
            rng = np.random.default_rng(0)
            B, T = 1, 6
            q = rng.standard_normal((B, T, Hk, Dk))
            k = rng.standard_normal((B, T, Hk, Dk))
            v = rng.standard_normal((B, T, Hv, Dv))
            a = rng.standard_normal((B, T, Hv, Dk) if vector_gate else (B, T, Hv))
            b = rng.standard_normal((B, T, Hv))
            param = (Hv, Dk) if vector_gate else (Hv,)
            A_log = rng.standard_normal(param) * 0.5
            dt_bias = rng.standard_normal(param) * 0.5

            inv_scale = Dk**-0.5
            q_pp = (inv_scale**2) * rms_norm(q, rms_eps)
            k_pp = inv_scale * rms_norm(k, rms_eps)
            g_log = -np.exp(A_log) * softplus(a + dt_bias)
            ref = hf_recurrence(q_pp, k_pp, v, g_log, sigmoid(b)).astype(np.float32)

            f32 = lambda x: mx.array(x, dtype=mx.float32)
            qm = (inv_scale**2) * mx.fast.rms_norm(f32(q), None, rms_eps)
            km = inv_scale * mx.fast.rms_norm(f32(k), None, rms_eps)
            for use_kernel in (False, True):
                out, _ = gated_delta_update(
                    qm,
                    km,
                    f32(v),
                    f32(a),
                    f32(b),
                    f32(A_log),
                    f32(dt_bias),
                    use_kernel=use_kernel,
                )
                self.assertTrue(
                    mx.allclose(out, mx.array(ref), rtol=1e-4, atol=1e-4),
                    f"Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv} "
                    f"vector={vector_gate} kernel={use_kernel}",
                )

        # Qwen3-Next defaults: scalar gate
        run_case(16, 32, 128, 128, False, 1e-6)
        # qwen3_5 defaults: Dk != Dv
        run_case(16, 64, 192, 128, False, 1e-6)
        # Kimi-style vector gate
        run_case(8, 8, 128, 128, True, 1e-6 / 128)

    def test_gated_delta_precision(self):
        mx.random.seed(42)

        N_STEPS = 512
        B = 1
        Hk = 4
        Hv = 4
        Dk = 64
        Dv = 64

        A_log = mx.zeros((Hv,))
        dt_bias = mx.ones((Hv,))

        all_q = mx.random.normal(shape=(N_STEPS, B, 1, Hk, Dk)) * 0.1
        all_k = mx.random.normal(shape=(N_STEPS, B, 1, Hk, Dk)) * 0.1
        all_v = mx.random.normal(shape=(N_STEPS, B, 1, Hv, Dv)) * 0.1
        all_a = -7.0 + mx.random.normal(shape=(N_STEPS, B, 1, Hv)) * 0.3
        all_b = mx.random.normal(shape=(N_STEPS, B, 1, Hv))
        mx.eval(all_q, all_k, all_v, all_a, all_b, A_log, dt_bias)

        state_ref = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        for t in range(N_STEPS):
            y_ref, state_ref = gated_delta_update(
                all_q[t],
                all_k[t],
                all_v[t],
                all_a[t],
                all_b[t],
                A_log,
                dt_bias,
                state_ref,
                use_kernel=False,
            )
            mx.eval(y_ref, state_ref)

        for use_kernel in (False, True):
            state_lo = mx.zeros((B, Hv, Dv, Dk), dtype=mx.bfloat16)
            for t in range(N_STEPS):
                y_lo, state_lo = gated_delta_update(
                    all_q[t].astype(mx.bfloat16),
                    all_k[t].astype(mx.bfloat16),
                    all_v[t].astype(mx.bfloat16),
                    all_a[t].astype(mx.bfloat16),
                    all_b[t].astype(mx.bfloat16),
                    A_log,
                    dt_bias,
                    state_lo,
                    use_kernel=use_kernel,
                )
                mx.eval(y_lo, state_lo)

            self.assertTrue(mx.allclose(state_lo, state_ref, rtol=0.05, atol=0.01))
            self.assertTrue(mx.allclose(y_lo, y_ref, rtol=0.05, atol=0.01))

    def test_gated_delta_masked(self):
        B = 1
        T = 3
        Hk = 16
        Hv = 32
        Dk = 128
        Dv = 128

        mx.random.seed(0)
        q = mx.random.normal(shape=(B, T, Hk, Dk))
        k = mx.random.normal(shape=(B, T, Hk, Dk))
        v = mx.random.normal(shape=(B, T, Hv, Dv))
        g = mx.random.normal(shape=(B, T, Hv))
        beta = mx.random.normal(shape=(B, T, Hv))
        state = mx.random.normal(shape=(B, Hv, Dk, Dv))

        for s, e, mask in [
            (1, 3, mx.array([[False, True, True]])),
            (0, 2, mx.array([[True, True, False]])),
        ]:
            y_gt, st_gt = gated_delta_ops(
                q[:, s:e],
                k[:, s:e],
                v[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                state,
            )
            for fn in [gated_delta_ops, gated_delta_kernel]:
                y, st = fn(q, k, v, g, beta, state, mask)
                y = y[:, s:e]
                self.assertTrue(mx.allclose(y, y_gt, rtol=1e-4, atol=1e-4))
                self.assertTrue(mx.allclose(st, st_gt, rtol=1e-4, atol=1e-3))

    def _spark2_5_args(self, **overrides):
        from mlx_lm.models import spark2_5

        config = dict(
            model_type="spark2_5",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=1000,
            sliding_window=32,
            rope_parameters={
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                },
                "full_attention": {
                    "rope_theta": 5e6,
                    "partial_rotary_factor": 0.25,
                },
            },
        )
        config.update(overrides)
        return spark2_5.ModelArgs(**config)

    def test_spark2_5(self):
        from mlx_lm.models import spark2_5
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        args = self._spark2_5_args()
        model = spark2_5.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Sliding layers need a bounded cache, full layers an unbounded one.
        caches = model.make_cache()
        for layer, cache in zip(model.layers, caches):
            expected = RotatingKVCache if layer.is_sliding else KVCache
            self.assertIsInstance(cache, expected)

    def test_spark2_5_chunked_vs_oneshot_prefill(self):
        self._on_cpu()
        from mlx_lm.models import spark2_5

        # sliding_window=16 with 40 tokens makes the rotating cache wrap.
        args = self._spark2_5_args(sliding_window=16)
        model = spark2_5.Model(args)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        ids = mx.array([list(range(40))])
        oneshot_cache = make_prompt_cache(model)
        oneshot = model(ids, cache=oneshot_cache)

        chunked_cache = make_prompt_cache(model)
        c1 = model(ids[:, :20], cache=chunked_cache)
        c2 = model(ids[:, 20:], cache=chunked_cache)
        chunked = mx.concatenate([c1, c2], axis=1)

        self.assertTrue(
            mx.allclose(chunked, oneshot, rtol=1e-4, atol=1e-4),
            f"chunked/oneshot mismatch: max {mx.max(mx.abs(chunked - oneshot))}",
        )

        # The next decode step must agree however the prompt entered the cache.
        last = mx.argmax(oneshot[0, -1:, :], keepdims=True)
        from_chunked = model(last, cache=chunked_cache)
        from_oneshot = model(last, cache=oneshot_cache)
        self.assertTrue(mx.allclose(from_chunked, from_oneshot, rtol=1e-4, atol=1e-4))

    def encoder_model_test_runner(self, model, model_type, vocab_size, num_layers):
        self.assertEqual(len(model.layers), num_layers)
        self.assertEqual(model.model_type, model_type)

        for t in [mx.float32, mx.float16]:
            model.update(tree_map(lambda p: p.astype(t), model.parameters()))

            inputs = mx.array([[0, 5, 6, 2]])
            outputs = model(inputs)
            self.assertEqual(outputs.shape, (1, 4, vocab_size))
            self.assertEqual(outputs.dtype, t)

            out = model.encode(inputs, output_hidden_states=True)
            self.assertEqual(out.hidden_states.shape[0], num_layers + 1)
            self.assertEqual(out.last_hidden_state.dtype, t)

        outputs = model(mx.array([[0, 5, 6, 2], [0, 7, 8, 2]]))
        self.assertEqual(outputs.shape, (2, 4, vocab_size))

        copy.deepcopy(model)

    def test_esmc(self):
        from mlx_lm.models import esmc

        args = esmc.ModelArgs(
            model_type="esmc",
            vocab_size=64,
            hidden_size=64,
            num_attention_heads=4,
            num_hidden_layers=4,
        )
        model = esmc.Model(args)
        self.encoder_model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Pre-alignment field names, still carried by published checkpoints.
        legacy = esmc.ModelArgs.from_dict({"d_model": 64, "n_heads": 4, "n_layers": 4})
        self.assertEqual(legacy.hidden_size, args.hidden_size)
        self.assertEqual(legacy.ffn_hidden, args.ffn_hidden)
        self.assertEqual(esmc.ModelArgs(intermediate_size=128).ffn_hidden, 128)

        ids, mask = esmc.batch_encode(["AC", "A"])
        self.assertEqual(ids.tolist(), [[0, 5, 23, 2], [0, 5, 2, esmc.PAD_ID]])
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])

        # Published "port" layout, with q/k/v and gate/up fused along dim 0.
        named = model.sanitize(
            {
                "esmc.embed_tokens.weight": mx.zeros((1, 2)),
                "esmc.norm.weight": mx.zeros((2,)),
                "esmc.layers.0.input_layernorm.bias": mx.zeros((2,)),
                "esmc.layers.0.post_attention_layernorm.bias": mx.zeros((2,)),
                "esmc.layers.0.self_attn.q_norm.weight": mx.zeros((2,)),
                "esmc.layers.0.self_attn.k_norm.weight": mx.zeros((2,)),
                "esmc.layers.0.self_attn.o_proj.weight": mx.zeros((2, 2)),
                "esmc.layers.0.self_attn.q_proj.weight": mx.zeros((2, 2)),
                "esmc.layers.0.self_attn.k_proj.weight": mx.zeros((2, 2)),
                "esmc.layers.0.self_attn.v_proj.weight": mx.zeros((2, 2)),
                "esmc.layers.0.mlp.gate_proj.weight": mx.zeros((3, 2)),
                "esmc.layers.0.mlp.up_proj.weight": mx.zeros((3, 2)),
                "esmc.layers.0.mlp.down_proj.weight": mx.zeros((2, 3)),
                "lm_head.dense.bias": mx.zeros((2,)),
                "lm_head.layer_norm.bias": mx.zeros((2,)),
                "lm_head.decoder.bias": mx.zeros((1,)),
            }
        )
        b = "esmc.transformer.blocks.0."
        self.assertEqual(
            sorted(named),
            sorted(
                ["esmc.embed.weight", "esmc.transformer.norm.weight"]
                + [f"lm_head.{i}.bias" for i in (0, 2, 3)]
                + [
                    b + k
                    for k in (
                        "attn.ln_qkv.bias",
                        "ffn.ln.bias",
                        "attn.q_ln.weight",
                        "attn.k_ln.weight",
                        "attn.out_proj.weight",
                        "attn.qkv.weight",
                        "ffn.fc1.weight",
                        "ffn.fc2.weight",
                    )
                ]
            ),
        )
        self.assertEqual(named[b + "attn.qkv.weight"].shape, (6, 2))
        self.assertEqual(named[b + "ffn.fc1.weight"].shape, (6, 2))

    def test_esmc_sae(self):
        from mlx_lm.models import esmc, esmc_sae

        sae = esmc_sae.SaeLayer(d_model=64, codebook_dim=128, k=4, layer=2)
        sae.W_enc = mx.random.normal((64, 128))
        sae.W_dec = mx.random.normal((128, 64))

        features = sae(mx.random.normal((2, 5, 64)))
        self.assertEqual(features.shape, (2, 5, 128))
        self.assertTrue(mx.all(mx.sum(features > 0, axis=-1) <= sae.k))
        self.assertEqual(sae.reconstruct(features).shape, (2, 5, 64))

        model = esmc.Model(
            esmc.ModelArgs(hidden_size=64, num_attention_heads=4, num_hidden_layers=4)
        )
        model.add_sae_layers([sae])
        out = model.encode(mx.array([[0, 5, 6, 2]]))
        self.assertEqual(out.sae_outputs[2].shape, (1, 4, 128))
        # Only the SAE's own layer is collected when hidden states are not asked for.
        self.assertIsNone(out.hidden_states)

    def test_esmfold2(self):
        from mlx_lm.models import esmc, esmfold2

        n_tokens, n_atoms, d_inputs = 6, 12, 71
        config = {
            "d_pair": 8,
            "d_single": 8,
            "lm_d_model": 8,
            "lm_num_layers": 2,
            "inputs": {
                "d_inputs": d_inputs,
                "atom_encoder": {
                    "d_atom": 16,
                    "d_token": 8,
                    "n_blocks": 1,
                    "n_heads": 2,
                    "swa_window_size": 8,
                    "expansion_ratio": 2,
                    "spatial_rope_base_frequency": 20.0,
                    "n_spatial_rope_pairs_per_axis": 1,
                    "n_uid_rope_pairs": 1,
                    "uid_rope_base_frequency": 10000.0,
                },
            },
            "folding_trunk": {"n_layers": 1},
            "lm_encoder": {"n_layers": 1, "enabled": True},
            "parcae": {"coda_n_layers": 1},
            "structure_head": {
                "distogram_bins": 4,
                "diffusion_module": {
                    "c_atom": 16,
                    "c_token": 8,
                    "c_z": 8,
                    "c_s_inputs": d_inputs,
                    "sigma_data": 16.0,
                    "fourier_dim": 8,
                    "atom_num_blocks": 1,
                    "atom_num_heads": 2,
                    "token_num_blocks": 1,
                    "token_num_heads": 2,
                    "transition_multiplier": 2,
                },
            },
            "confidence_head": {
                "enabled": True,
                "distogram_bins": 4,
                "num_plddt_bins": 4,
                "num_pae_bins": 4,
                "num_pde_bins": 4,
                "folding_trunk": {"n_layers": 1},
            },
        }
        model = esmfold2.ESMFold2Model(config)
        model._esmc = esmc.Model(
            esmc.ModelArgs(hidden_size=8, num_attention_heads=2, num_hidden_layers=2)
        )
        model.eval()

        atoms_per_token = n_atoms // n_tokens
        a2t = mx.repeat(mx.arange(n_tokens), atoms_per_token)[None]
        chains = mx.array([[0] * 3 + [1] * 3])
        feats = {
            "token_index": mx.arange(n_tokens)[None],
            "residue_index": mx.arange(n_tokens)[None],
            "asym_id": chains,
            "entity_id": chains,
            "sym_id": mx.zeros((1, n_tokens), mx.int32),
            "mol_type": mx.zeros((1, n_tokens), mx.int32),
            "res_type": mx.arange(n_tokens)[None] + 4,
            "input_ids": mx.arange(n_tokens)[None] + 4,
            "token_bonds": mx.zeros((1, n_tokens, n_tokens, 1)),
            "token_attention_mask": mx.ones((1, n_tokens), mx.bool_),
            "ref_pos": mx.random.normal((1, n_atoms, 3)),
            "ref_element": mx.full((1, n_atoms), 6, mx.int32),
            "ref_charge": mx.zeros((1, n_atoms)),
            "ref_atom_name_chars": mx.ones((1, n_atoms, 4), mx.int32),
            "ref_space_uid": a2t,
            "atom_attention_mask": mx.ones((1, n_atoms), mx.bool_),
            "atom_to_token": a2t,
            "distogram_atom_idx": (mx.arange(n_tokens) * atoms_per_token)[None],
        }

        for samples in (1, 3):
            out = model.fold(
                feats,
                num_loops=1,
                num_sampling_steps=2,
                num_diffusion_samples=samples,
                return_confidence=True,
            )
            mx.eval(out)
            self.assertEqual(out["sample_atom_coords"].shape, (samples, n_atoms, 3))
            self.assertEqual(out["plddt"].shape, (samples, n_tokens))
            self.assertEqual(out["ptm"].shape, (samples,))
            self.assertEqual(out["pair_chains_iptm"].shape, (samples, 2, 2))
        self.assertEqual(out["distogram_logits"].shape, (1, n_tokens, n_tokens, 4))

        # Chunking the pair transitions must not change the trunk output.
        z0 = mx.zeros((1, n_tokens, n_tokens, config["d_pair"]))
        full = model.trunk(feats, z0=z0, num_loops=1)[0]
        model.set_chunk_size(2)
        chunked = model.trunk(feats, z0=z0, num_loops=1)[0]
        self.assertTrue(mx.allclose(full, chunked, atol=1e-4))

    def test_esmfold2_port_layout_sanitize(self):
        from mlx_lm.models.esmfold2 import sanitize_esmfold2

        tt = "structure_head.token_transformer.layers.0."
        cond = "structure_head.conditioning.single_transition_0.mlp."
        out = sanitize_esmfold2(
            {
                "input_embedder.pair_init_1.weight": mx.zeros((2, 2)),
                "parcae.log_state_decay": mx.zeros((2,)),
                "language_model.layer_weights": mx.zeros((2,)),
                "folding_trunk.layers.0.tri_mul_in.proj_gate.weight": mx.zeros((2, 2)),
                cond + "gate_up_proj.weight": mx.zeros((4, 2)),
                tt + "self_attn.q_proj.weight": mx.zeros((2, 2)),
                tt + "self_attn.k_proj.weight": mx.zeros((2, 2)),
                tt + "self_attn.v_proj.weight": mx.zeros((2, 2)),
                tt + "mlp.gate_up_proj.weight": mx.zeros((4, 2)),
            }
        )
        dm = "structure_head.diffusion_module."
        self.assertEqual(
            sorted(out),
            sorted(
                [
                    "z_init_1.weight",
                    "parcae_log_a",
                    "language_model.base_z_combine",
                    "folding_trunk.blocks.0.tri_mul_in.proj_gate.weight",
                    dm + "conditioning.s_transitions.0.a_proj.weight",
                    dm + "conditioning.s_transitions.0.b_proj.weight",
                    dm + "token_transformer.attn_blocks.0.q_proj.weight",
                    dm + "token_transformer.attn_blocks.0.kv_proj.weight",
                    dm + "token_transformer.transition_blocks.0.lin_swish.weight",
                ]
            ),
        )
        kv = dm + "token_transformer.attn_blocks.0.kv_proj.weight"
        self.assertEqual(out[kv].shape, (4, 2))
        a_proj = dm + "conditioning.s_transitions.0.a_proj.weight"
        self.assertEqual(out[a_proj].shape, (2, 2))
        # A native-layout checkpoint only loses the `._engine.` trimul level.
        engine = "folding_trunk.blocks.0.tri_mul_in._engine.proj_gate.weight"
        native = {engine: mx.zeros((2, 2))}
        self.assertEqual(
            list(sanitize_esmfold2(native)),
            ["folding_trunk.blocks.0.tri_mul_in.proj_gate.weight"],
        )

    def test_esmfold2_config_field_names(self):
        from mlx_lm.models import esmfold2

        self.assertEqual(esmfold2._get({"d_pair": 8}, "d_pair", "x"), 8)
        self.assertEqual(esmfold2._get({"x": 8}, "d_pair", "x"), 8)
        self.assertEqual(esmfold2._get({}, "d_pair", "x", 256), 256)
        with self.assertRaises(KeyError):
            esmfold2._get({}, "d_pair", "pairwise_hidden_size")


class TestVLSanitize(unittest.TestCase):
    # Newer layout
    HF_WEIGHTS = {
        "model.visual.blocks.0.attn.qkv.weight": None,
        "model.visual.merger.norm.weight": None,
        "model.language_model.embed_tokens.weight": None,
        "model.language_model.layers.0.self_attn.q_proj.weight": None,
        "model.language_model.norm.weight": None,
        "lm_head.weight": None,
    }

    # Older layout
    LEGACY_WEIGHTS = {
        "visual.blocks.0.attn.qkv.weight": None,
        "model.embed_tokens.weight": None,
        "model.layers.0.self_attn.q_proj.weight": None,
        "model.norm.weight": None,
        "lm_head.weight": None,
    }

    def _assert_sanitized(self, result):
        self.assertEqual([k for k in result if "visual" in k], [])
        self.assertEqual([k for k in result if "vision_tower" in k], [])
        self.assertIn("language_model.model.layers.0.self_attn.q_proj.weight", result)
        self.assertIn("language_model.model.embed_tokens.weight", result)
        self.assertIn("language_model.lm_head.weight", result)

    def _text_config(self, model_type, **extra):
        config = {
            "model_type": model_type,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 100,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "rope_theta": 100000.0,
            "max_position_embeddings": 4096,
        }
        config.update(extra)
        return config

    def test_qwen2_vl(self):
        from mlx_lm.models.qwen2_vl import Model, ModelArgs

        model = Model(
            ModelArgs(model_type="qwen2_vl", text_config=self._text_config("qwen2"))
        )
        for name, weights in (
            ("hf", self.HF_WEIGHTS),
            ("legacy", self.LEGACY_WEIGHTS),
        ):
            with self.subTest(layout=name):
                self._assert_sanitized(model.sanitize(dict(weights)))

    def test_qwen3_vl(self):
        from mlx_lm.models.qwen3_vl import Model, ModelArgs

        model = Model(
            ModelArgs(model_type="qwen3_vl", text_config=self._text_config("qwen3"))
        )
        for name, weights in (
            ("hf", self.HF_WEIGHTS),
            ("legacy", self.LEGACY_WEIGHTS),
        ):
            with self.subTest(layout=name):
                self._assert_sanitized(model.sanitize(dict(weights)))

    def test_qwen3_vl_moe(self):
        from mlx_lm.models.qwen3_vl_moe import Model, ModelArgs

        text_config = self._text_config(
            "qwen3_moe",
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            moe_intermediate_size=16,
            norm_topk_prob=True,
        )
        model = Model(ModelArgs(model_type="qwen3_vl_moe", text_config=text_config))
        self._assert_sanitized(model.sanitize(dict(self.HF_WEIGHTS)))


if __name__ == "__main__":
    unittest.main()
