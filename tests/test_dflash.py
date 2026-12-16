# Copyright © 2026 IPSupport LLC

import unittest

import mlx.core as mx

from mlx_lm.generate import dflash_generate_step, generate_step, stream_generate
from mlx_lm.models import dflash, llama
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import _get_classes
from tests.test_qwen3_5_mtp import VOCAB, Tokenizer, cache_state, close, make_model


def draft_config(version=2, window=None, **overrides):
    config = dict(
        model_type="qwen3",
        architectures=["DFlash2DraftModel" if version == 2 else "DFlashDraftModel"],
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=96,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters={"rope_theta": 10000, "rope_type": "default"},
        dflash_config={
            "block_size": 6,
            "target_layer_ids": [0, 2],
            "mask_token_id": VOCAB - 1,
            "conv_kernel_size": 2 if version == 2 else 0,
            "conv_group_size": 16 if version == 2 else 0,
            "selector_rank": 8 if version == 2 else 0,
            "selector_top_k": 4 if version == 2 else 0,
        },
    )
    if window:
        config.update(layer_types=["sliding_attention"] * 2, sliding_window=window)
    config.update(overrides)
    return config


def make_draft(**kw):
    mx.random.seed(1)
    Model, Args = _get_classes(draft_config(**kw))
    model = Model(Args.from_dict(draft_config(**kw)))
    mx.eval(model.parameters())
    return model


def greedy_plain(model, prompt, n):
    out = []
    for t, _ in generate_step(prompt, model, sampler=make_sampler(0.0)):
        out.append(t)
        if len(out) == n:
            return out


class Oracle:
    """Proposes the true next tokens of `sequence`, wrong where `wrong`
    says: drives accepted, partly accepted and rejected blocks. `prompt`:
    the tokens before `sequence` (cached and new); `context`: how many of
    them the drafter sees (its positions count from the first of those)."""

    def __init__(self, draft, sequence, prompt, wrong, context=None):
        self.sequence, self.wrong = sequence, wrong
        self.base = prompt - (prompt if context is None else context)
        self.prompt = prompt
        self.real = draft.propose

    def __call__(self, block, context, cache):
        real = self.real(block, context, cache)
        # After propose the drafter's offset is the anchor's position.
        start = cache[0].offset + self.base - self.prompt + 1
        out = []
        for i in range(block.shape[1] - 1):
            p = start + i
            t = self.sequence[p] if 0 <= p < len(self.sequence) else 0
            out.append((t + 1) % VOCAB if self.wrong(p) else t)
        return mx.array([out], mx.uint32) + 0 * real


class TestDFlash(unittest.TestCase):
    def test_loads_as_dflash(self):
        Model, Args = _get_classes(draft_config())
        self.assertIs(Model, dflash.Model)
        args = Args.from_dict(draft_config())
        self.assertEqual(args.version, 2)
        self.assertEqual(args.target_layer_ids, (0, 2))
        self.assertEqual(Args.from_dict(draft_config(version=1)).version, 1)

    def test_greedy_output_matches_plain(self):
        for moe in (False, True):
            for version, window in ((2, None), (2, 5), (1, None)):
                model = make_model(moe=moe)
                prompt = mx.array([3, 7, 11, 2, 9, 4, 1, 8])
                ref = greedy_plain(model, prompt, 24)
                draft = make_draft(version=version, window=window)
                for name, wrong in (
                    ("right", lambda p: False),
                    ("some wrong", lambda p: p % 4 == 2),
                    ("wrong", lambda p: True),
                ):
                    draft.propose = Oracle(
                        draft,
                        ref,
                        len(prompt),
                        wrong,
                        min(len(prompt), (window or 99) - 1),
                    )
                    steps = list(
                        dflash_generate_step(
                            prompt, model, draft, max_tokens=24, adaptive=False
                        )
                    )
                    self.assertEqual(
                        [t for t, _, _ in steps], ref, f"moe {moe} v{version} {name}"
                    )
                    drafted = sum(d for _, _, d in steps)
                    if name == "right":
                        self.assertGreater(drafted, 15)
                    elif name == "wrong":
                        self.assertEqual(drafted, 0)
                del draft.propose
                # The drafter's own (random) proposals: same output.
                got = [
                    t
                    for t, _, _ in dflash_generate_step(
                        prompt, model, draft, max_tokens=24
                    )
                ]
                self.assertEqual(got, ref)

    def test_cache_matches_emitted_tokens_wherever_generation_stops(self):
        model = make_model()
        prompt = mx.array([5, 9, 2, 7, 3])
        ref = greedy_plain(model, prompt, 20)
        draft = make_draft()
        draft.propose = Oracle(draft, ref, len(prompt), lambda p: p % 5 == 3)
        for n in (1, 2, 3, 6, 11, 17):
            cache = model.make_cache()
            out = []
            for t, _, _ in dflash_generate_step(
                prompt, model, draft, max_tokens=50, adaptive=False, prompt_cache=cache
            ):
                out.append(t)
                if len(out) == n:
                    break
            self.assertEqual(out, ref[:n])
            fresh = model.make_cache()
            model(mx.concatenate([prompt, mx.array(out)])[None], cache=fresh)
            for a, b in zip(cache_state(cache), cache_state(fresh)):
                self.assertTrue(close(a, b), f"stopped after {n}")

    def test_second_turn_on_a_reused_cache(self):
        # The second turn's drafter context has only the new tokens.
        model = make_model()
        first = mx.array([3, 7, 11, 2, 9])
        draft = make_draft()
        cache = model.make_cache()
        out = [
            t
            for t, _, _ in dflash_generate_step(
                first, model, draft, max_tokens=8, prompt_cache=cache
            )
        ]
        second = mx.array([5, 1, 6])
        # The cache holds first + out (the last token fed): continue from it.
        cached = len(first) + len(out)
        ref = greedy_plain(model, mx.concatenate([first, mx.array(out), second]), 16)
        draft.propose = Oracle(
            draft, ref, cached + len(second), lambda p: p % 4 == 3, len(second)
        )
        got = [
            t
            for t, _, _ in dflash_generate_step(
                second, model, draft, max_tokens=16, prompt_cache=cache, adaptive=False
            )
        ]
        self.assertEqual(got, ref)

    def test_attention_only_target_trims(self):
        mx.random.seed(0)
        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=3,
            intermediate_size=96,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=VOCAB,
        )
        model = llama.Model(args)
        mx.eval(model.parameters())
        prompt = mx.array([1, 2, 3, 4, 5, 6])
        ref = greedy_plain(model, prompt, 20)
        draft = make_draft()
        draft.propose = Oracle(draft, ref, len(prompt), lambda p: p % 3 == 1)
        got = [
            t
            for t, _, _ in dflash_generate_step(
                prompt, model, draft, max_tokens=20, adaptive=False
            )
        ]
        self.assertEqual(got, ref)

    def test_stream_generate_uses_the_drafter(self):
        model = make_model()
        prompt = mx.array([3, 7, 11, 2])
        ref = greedy_plain(model, prompt, 12)
        draft = make_draft()
        draft.propose = Oracle(draft, ref, len(prompt), lambda p: False)
        out = list(
            stream_generate(
                model, Tokenizer(), prompt, max_tokens=12, draft_model=draft
            )
        )
        self.assertEqual([r.token for r in out], ref)
        self.assertTrue(any(r.from_draft for r in out))


class TestAttached(unittest.TestCase):
    def test_drafter_on_the_model(self):
        # How the server serves it: the drafter rides on the model.
        model = make_model()
        prompt = mx.array([3, 7, 11, 2])
        ref = greedy_plain(model, prompt, 12)
        draft = make_draft()
        draft.propose = Oracle(draft, ref, len(prompt), lambda p: False)
        object.__setattr__(model, "dflash_drafter", draft)
        out = list(stream_generate(model, Tokenizer(), prompt, max_tokens=12))
        self.assertEqual([r.token for r in out], ref)
        self.assertTrue(any(r.from_draft for r in out))
        # Zero drafts asked for: plain decoding.
        out = list(
            stream_generate(
                model, Tokenizer(), prompt, max_tokens=12, num_draft_tokens=0
            )
        )
        self.assertEqual([r.token for r in out], ref)
        self.assertFalse(any(r.from_draft for r in out))


if __name__ == "__main__":
    unittest.main()
