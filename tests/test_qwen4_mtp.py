# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.generate import generate_step, mtp_generate_step
from mlx_lm.models import qwen4_exp
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen4_exp import checkpoint

VOCAB = 256

TEXT = dict(
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=VOCAB,
    rms_norm_eps=1e-6,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=2,
    hc_lowrank=16,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    # Small: the indexer picks blocks after a few tokens.
    indexer_budget=8,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    ple_embed_dim=64,
    ple_layer_ids=[1],
    eos_token_id=1,
    mtp_num_hidden_layers=1,
    rope_parameters={
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
    },
)
VISION = dict(
    depth=1,
    hidden_size=32,
    intermediate_size=64,
    num_heads=2,
    out_hidden_size=64,
    num_position_embeddings=64,
)


def make_model(vision=False, **overrides):
    mx.random.seed(0)
    config = {"model_type": "qwen4_exp", "text_config": {**TEXT, **overrides}}
    if vision:
        config["vision_config"] = VISION
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(**config))
    model.eval()
    mx.eval(model.parameters())
    return model


def offset(cache):
    return next(
        i.offset
        for c in cache
        for i in getattr(c, "caches", ())
        if isinstance(i, KVCache)
    )


def cache_state(cache):
    out = []
    for c in cache:
        for inner in getattr(c, "caches", (c,)):
            if isinstance(inner, KVCache):
                n = inner.offset
                out += [inner.keys[..., :n, :], inner.values[..., :n, :]]
            elif isinstance(inner, ArraysCache):
                out += [a for a in inner.cache if a is not None]
    return out


def close(a, b):
    return mx.allclose(a, b, rtol=1e-3, atol=1e-4)


def greedy_plain(model, prompt, n, **kwargs):
    gen = generate_step(prompt, model, max_tokens=n, **kwargs)
    return [int(t) for t, _ in gen]


class OracleHead:
    """Drafts the true next tokens, except where `wrong(position)` says to
    draft a wrong one: accepted, partly accepted and rejected iterations."""

    def __init__(self, model, sequence, wrong):
        self.model = model
        self.sequence = sequence
        self.wrong = wrong
        self.real_step = model.mtp_step
        self.real_backbone = model.backbone
        self.chain = 0
        self.cache = None

    def backbone(self, inputs, cache=None, ssm_sink=None):
        self.chain = 0
        self.cache = cache
        return self.real_backbone(inputs, cache=cache, ssm_sink=ssm_sink)

    def mtp_step(self, hidden, tokens, mtp_cache):
        logits, h = self.real_step(hidden, tokens, mtp_cache)
        position = offset(self.cache) + 1 + self.chain
        self.chain += 1
        if position >= len(self.sequence):
            return logits, h
        token = self.sequence[position]
        if self.wrong(position):
            token = (token + 1) % VOCAB
        return mx.full(logits.shape, -1e4).at[..., token].add(2e4), h

    def install(self):
        self.model.backbone = self.backbone
        self.model.mtp_step = self.mtp_step


class TestQwen4MTP(unittest.TestCase):
    def test_head_loads_only_with_its_weights(self):
        model = make_model()
        weights = dict(tree_flatten(model.parameters()))
        self.assertTrue(any(k.startswith("mtp.") for k in weights))

        fresh = make_model()
        stripped = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
        fresh.load_weights(list(fresh.sanitize(stripped).items()))
        self.assertIsNone(fresh.mtp)

        again = make_model()
        again.load_weights(list(again.sanitize(dict(weights)).items()))
        self.assertIsNotNone(again.mtp)

    def test_raw_head_names_and_norms(self):
        """An HF checkpoint: fused experts, block inject, zero-centered norms."""
        model = make_model()
        weights = dict(tree_flatten(model.parameters()))
        raw = {
            "model.language_model.embed_tokens.weight": weights.pop(
                "model.embed_tokens.weight"
            )
        }
        for k, v in weights.items():
            if not k.startswith("mtp."):
                continue
            if k.endswith("switch_mlp.gate_proj.weight"):
                up = weights[k.replace("gate_proj", "up_proj")]
                raw[
                    k.replace("switch_mlp.gate_proj.weight", "experts.gate_up_proj")
                ] = mx.concatenate([v, up], axis=1)
            elif k.endswith("switch_mlp.down_proj.weight"):
                raw[k.replace("switch_mlp.down_proj.weight", "experts.down_proj")] = v
            elif ".switch_mlp.up_proj." in k:
                continue
            elif "_hyper_connection.input_mix_weight_down" in k:
                lowrank = TEXT["hc_lowrank"]
                p = k[: -len("input_mix_weight_down.weight")]
                raw[k] = v[:lowrank]
                raw[p + "block_inject_weight.weight"] = v[lowrank:]
            elif k.endswith(checkpoint._FOLD_ONE):
                raw[k] = v - 1
            else:
                raw[k] = v
        out = make_model().sanitize(raw)
        for k, v in weights.items():
            if k.startswith("mtp."):
                self.assertTrue(mx.allclose(out[k], v, atol=1e-6), k)

    def check_rollback(self, model, prompt, block, set_state=None):
        for keep in range(block.shape[1] + 1):
            cache = model.make_cache()
            if set_state:
                set_state(cache)
            model.backbone(prompt[None], cache=cache)
            sink = []
            model.backbone(block, cache=cache, ssm_sink=sink)
            model.rollback_speculative_cache(cache, sink, keep, block.shape[1])

            ref = model.make_cache()
            if set_state:
                set_state(ref)
            model.backbone(prompt[None], cache=ref)
            if keep:
                model.backbone(block[:, :keep], cache=ref)
            a, b = cache_state(cache), cache_state(ref)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assertTrue(close(x, y), f"keep={keep}")

    def test_rollback_matches_a_fresh_forward(self):
        model = make_model()
        prompt = mx.random.randint(0, VOCAB, (11,))
        self.check_rollback(model, prompt, mx.random.randint(0, VOCAB, (1, 4)))

    def test_rollback_of_the_image_positions(self):
        """Text after an image takes its positions from a state that rolls
        back too."""
        model = make_model(vision=True)
        block = model.model.block

        def set_state(cache):
            state = cache[model.model.first_attention].caches[2]
            state[0] = mx.arange(3 * (block - 1)).reshape(1, block - 1, 3)

        prompt = mx.random.randint(0, VOCAB, (11,))
        self.check_rollback(
            model, prompt, mx.random.randint(0, VOCAB, (1, 4)), set_state
        )

    def test_matches_plain_greedy_decoding(self):
        prompt = mx.random.randint(0, VOCAB, (9,))
        n = 20
        plain = greedy_plain(make_model(), prompt, n)
        sequence = prompt.tolist() + plain
        for k in (1, 2, 3):
            for wrong in (lambda p: False, lambda p: p % 3 == 0, lambda p: True):
                m = make_model()
                OracleHead(m, sequence, wrong).install()
                out = [
                    t
                    for t, _, _ in mtp_generate_step(
                        prompt, m, num_draft_tokens=k, max_tokens=n
                    )
                ]
                self.assertEqual(out, plain, f"k={k}")

    def test_own_head_matches_plain_greedy_decoding(self):
        model = make_model()
        prompt = mx.random.randint(0, VOCAB, (9,))
        plain = greedy_plain(model, prompt, 16)
        for k in (1, 3):
            out = [
                t
                for t, _, _ in mtp_generate_step(
                    prompt, model, num_draft_tokens=k, max_tokens=16
                )
            ]
            self.assertEqual(out, plain)

    def test_cache_holds_the_emitted_tokens_wherever_generation_stops(self):
        model = make_model()
        prompt = mx.random.randint(0, VOCAB, (9,))
        plain = greedy_plain(model, prompt, 14)
        sequence = prompt.tolist() + plain
        for n in range(1, 14):
            m = make_model()
            OracleHead(m, sequence, lambda p: p % 4 == 0).install()
            cache = m.make_cache()
            out = [
                t
                for t, _, _ in mtp_generate_step(
                    prompt, m, num_draft_tokens=3, max_tokens=n, prompt_cache=cache
                )
            ]
            self.assertEqual(out, plain[:n])
            ref = model.make_cache()
            model.backbone(mx.array(sequence[: len(prompt) + n])[None], cache=ref)
            for a, b in zip(cache_state(cache), cache_state(ref)):
                self.assertTrue(close(a, b), f"n={n}")

    def test_chunked_prefill_matches_one_shot(self):
        model = make_model()
        prompt = mx.random.randint(0, VOCAB, (23,))
        plain = greedy_plain(model, prompt, 8)
        out = [
            t
            for t, _, _ in mtp_generate_step(
                prompt, model, max_tokens=8, prefill_step_size=5
            )
        ]
        self.assertEqual(out, plain)

    def test_kv_bits_does_not_stop_the_drafts(self):
        """Qwen4's caches don't quantize: kv_bits must not leave every
        iteration without drafts."""
        prompt = mx.random.randint(0, VOCAB, (9,))
        plain = greedy_plain(make_model(), prompt, 12)
        m = make_model()
        OracleHead(m, prompt.tolist() + plain, lambda p: False).install()
        got = list(
            mtp_generate_step(
                prompt,
                m,
                num_draft_tokens=2,
                adaptive=False,
                max_tokens=12,
                kv_bits=8,
                quantized_kv_start=0,
            )
        )
        self.assertEqual([t for t, _, _ in got], plain)
        self.assertTrue(any(d for _, _, d in got))


class TestDraftsOff(unittest.TestCase):
    def test_zero_drafts_is_plain_decoding(self):
        from mlx_lm.generate import stream_generate
        from tests.test_qwen3_5_mtp import Tokenizer

        model = make_model()
        prompt = mx.array([5, 9, 2, 7, 3, 11])
        ref = greedy_plain(model, prompt, 10)
        out = stream_generate(
            model, Tokenizer(), prompt, max_tokens=10, num_draft_tokens=0
        )
        self.assertEqual([r.token for r in out], ref)


if __name__ == "__main__":
    unittest.main()
