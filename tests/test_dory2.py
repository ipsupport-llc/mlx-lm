# Copyright © 2026 Apple Inc.

import math
import re
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from mlx_lm.models import dory2

TYPES = (
    ["linear_attention", "mlp", "full_attention"]
    + ["linear_attention", "mlp", "full_attention", "mlp"]
    + ["linear_attention", "full_attention", "mlp"]
)
TINY = dict(
    model_type="dory2",
    vocab_size=48,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=len(TYPES),
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    linear_num_value_heads=4,
    linear_value_head_dim=16,
    linear_num_key_heads=2,
    linear_key_head_dim=32,
    linear_conv_kernel_dim=4,
    linear_num_householder=3,
    n_input_layers=3,
    n_recurrent_layers=4,
    n_output_layers=3,
    n_recurrent_loops=2,
    loop_conditioning_hidden_size=16,
    loop_conditioning_max_loops=4,
    loop_adapter_rank=8,
    loop_input_mixing=True,
    layer_types=TYPES,
)


def make_model(**over):
    mx.random.seed(0)
    model = dory2.Model(dory2.ModelArgs(**{**TINY, **over}))
    # Random small values everywhere, so every path changes the output.
    params = tree_map(
        lambda p: 0.2 * mx.random.normal(p.shape) + (1.0 if p.ndim == 1 else 0.0),
        model.parameters(),
    )
    model.update(params)
    model.update(
        {
            "model": {
                "layers": [
                    (
                        {"mixer": {"A_log": mx.random.normal((4,)) * 0.5}}
                        if t == "linear_attention"
                        else {}
                    )
                    for t in TYPES
                ]
            }
        }
    )
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------- reference
# Written from the vLLM description of the layer, one token and one Householder
# step at a time, with no shared code.


def ref_rms(x, w, eps):
    return x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + eps) * w


def ref_linear(lin, x):
    y = x @ lin.weight.T
    return y + lin.bias if "bias" in lin else y


def ref_gdp(mix, x, a):
    T = x.shape[0]
    m, hv, dv, hk, dk = mix.m, mix.hv, mix.dv, mix.hk, mix.dk
    vd, kd = m * hv * dv, hk * dk
    mixed = mx.concatenate(
        [
            ref_linear(mix.v_proj, x),
            ref_linear(mix.k_proj, x),
            ref_linear(mix.q_proj, x),
        ],
        -1,
    )
    K = mix.conv_kernel_size
    w = mix.conv1d.weight[:, :, 0]  # (C, K)
    pad = mx.concatenate([mx.zeros((K - 1, mixed.shape[1])), mixed])
    conv = mx.stack([mx.sum(pad[t : t + K] * w.T, 0) for t in range(T)])
    conv = conv * mx.sigmoid(conv)
    S = mx.zeros((hv, dv, dk))
    outs = []
    A = mx.exp(mix.A_log)
    for t in range(T):
        vs = conv[t, :vd].reshape(m, hv, dv)
        ks = conv[t, vd : vd + m * kd].reshape(m, hk, dk)
        q = conv[t, vd + m * kd :].reshape(hk, dk)
        ks = ks / mx.sqrt(mx.sum(ks * ks, -1, keepdims=True) + 1e-6)
        q = q / mx.sqrt(mx.sum(q * q, -1, keepdims=True) + 1e-6) / math.sqrt(dk)
        rep = hv // hk
        ks, q = mx.repeat(ks, rep, axis=1), mx.repeat(q, rep, axis=0)
        av = ref_linear(mix.a_proj, x[t]) + mix.dt_bias
        g = mx.exp(-A * mx.logaddexp(av, 0.0))
        beta = mx.sigmoid(ref_linear(mix.b_proj, x[t])).reshape(m, hv)
        S = S * g[:, None, None]
        for j in range(m):
            k = ks[j]  # (hv, dk)
            pred = mx.sum(S * k[:, None, :], -1)  # (hv, dv)
            S = S + beta[j][:, None, None] * (vs[j] - pred)[:, :, None] * k[:, None, :]
        outs.append(mx.sum(S * q[:, None, :], -1).reshape(-1))
    o = mx.stack(outs)
    z = ref_linear(mix.z_proj, x)
    y = o * z * mx.sigmoid(z)
    y = ref_rms(y.reshape(T, hk, -1), 1.0, mix.eps).reshape(T, -1) * mix.norm.weight
    return ref_linear(mix.out_proj, y)


def ref_attn(mix, x):
    T = x.shape[0]
    d = mix.head_dim
    q = ref_linear(mix.q_proj, x).reshape(T, -1, d).transpose(1, 0, 2)
    k = ref_linear(mix.k_proj, x).reshape(T, -1, d).transpose(1, 0, 2)
    v = ref_linear(mix.v_proj, x).reshape(T, -1, d).transpose(1, 0, 2)
    rep = q.shape[0] // k.shape[0]
    k, v = mx.repeat(k, rep, 0), mx.repeat(v, rep, 0)
    s = q @ k.transpose(0, 2, 1) / math.sqrt(d)
    s = s + mx.triu(mx.full((T, T), -1e9), 1)
    o = mx.softmax(s, -1) @ v
    return ref_linear(mix.o_proj, o.transpose(1, 0, 2).reshape(T, -1))


def ref_cond(m, progress, budget):
    lc = m.loop_conditioner
    half = lc.cond_dim // 2
    f = mx.exp(-math.log(100.0) * mx.arange(half) / half)
    emb = lambda v: mx.concatenate([mx.cos(100 * v * f), mx.sin(100 * v * f)])
    c = ref_linear(lc.mlp[0], mx.concatenate([emb(progress), emb(budget)]))
    return ref_linear(lc.mlp[2], c * mx.sigmoid(c))


def ref_layer(layer, x, c):
    h = ref_rms(x, layer.norm.weight, layer.norm.eps)
    gate = None
    if c is not None:
        lc = layer.loop_conditioning
        h = (1 + ref_linear(lc.gamma_head, c)) * h + ref_linear(lc.beta_head, c)
        down = h @ lc.down_proj.weight.T
        h = h + (ref_linear(lc.adapter_gate, c) * down) @ lc.up_proj.weight.T
        gate = 1 + ref_linear(lc.gate_head, c)
    if layer.layer_type == "mlp":
        h = mx.maximum(h @ layer.mixer.up_proj.weight.T, 0) ** 2
        h = h @ layer.mixer.down_proj.weight.T
    elif layer.layer_type == "full_attention":
        h = ref_attn(layer.mixer, h)
    else:
        h = ref_gdp(layer.mixer, h, None)
    if gate is not None:
        h = h * gate
    return x + h


def ref_forward(model, tokens, n):
    a, m = model.args, model.model
    h = m.embed_tokens.weight[tokens]
    lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
    for i in range(lo):
        h = ref_layer(m.layers[i], h, None)
    input_h = state = h
    budget = min(n, a.loop_conditioning_max_loops) / a.loop_conditioning_max_loops
    seam = m.loop_seam
    for t in range(n):
        c = ref_cond(m, (t + 1) / n, budget)
        loop_input = state + input_h
        x = loop_input
        if t > 0:
            x = (1 + ref_linear(seam.entry_gamma, c)) * ref_rms(
                loop_input, seam.entry_norm.weight, seam.entry_norm.eps
            ) + ref_linear(seam.entry_beta, c)
            x = x + ref_linear(seam.input_mix, c) * input_h
        for i in range(lo, hi):
            x = ref_layer(m.layers[i], x, c)
        su = m.state_update
        beta = mx.sigmoid(ref_linear(su.proj, loop_input)) * mx.logaddexp(
            su.base_alpha_raw, 0.0
        )
        new_state = state + beta * (x - state)
        gate = (1.0 if t == 0 else 0.0) + ref_linear(seam.exit_gate, c)
        state = state + gate * (new_state - state)
    c = ref_cond(m, 1.0, budget)
    h = state
    for i in range(hi, a.num_hidden_layers):
        h = ref_layer(m.layers[i], h, c)
    h = ref_rms(h, m.norm_f.weight, m.norm_f.eps)
    return h @ model.lm_head.weight.T


class TestDory2(unittest.TestCase):
    # Exact checks run on the CPU: on GPUs with TF32 matmuls the fp32 reference
    # is only good to ~1e-2.
    def setUp(self):
        self._device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.tokens = mx.array([[3, 17, 5, 40, 9, 22, 1, 33, 8, 12, 27]])

    def tearDown(self):
        mx.set_default_device(self._device)

    def test_matches_reference_each_loop_count(self):
        model = make_model()
        for n in (1, 2, 3, 4):
            model.set_recurrent_loops(n)
            out = model(self.tokens)[0]
            ref = ref_forward(model, self.tokens[0], n)
            err = mx.abs(out - ref).max().item() / mx.abs(ref).max().item()
            self.assertLess(err, 2e-4, f"loops={n}")

    def test_kernel_matches_ops(self):
        if not mx.metal.is_available():
            self.skipTest("Metal kernel only")
        mx.set_default_device(mx.gpu)
        model = make_model()
        out = model(self.tokens)
        model.train()
        ops = model(self.tokens)
        err = mx.abs(out - ops).max().item() / mx.abs(ops).max().item()
        self.assertLess(err, 2e-2)

    def check_decode(self, **over):
        model = make_model(**over)
        full = model(self.tokens)
        cache = model.make_cache()
        steps = [model(self.tokens[:, :4], cache=cache)]
        for t in range(4, self.tokens.shape[1]):
            steps.append(model(self.tokens[:, t : t + 1], cache=cache))
        inc = mx.concatenate(steps, axis=1)
        self.assertLess(mx.abs(full - inc).max().item(), 1e-3)

    def test_decode_matches_prefill_per_loop(self):
        for n in (1, 3):
            self.check_decode(n_recurrent_loops=n)

    def test_last_loop_prefill_and_cache(self):
        # One prefill gives the per-loop result; the shared cache keeps the last
        # loop's keys and values. Decode then reads only those (by design).
        per = make_model(n_recurrent_loops=3)
        last = make_model(n_recurrent_loops=3, recurrent_kv_cache_mode="last_loop")
        c_per, c_last = per.make_cache(), last.make_cache()
        out_per = per(self.tokens, cache=c_per)
        out_last = last(self.tokens, cache=c_last)
        self.assertLess(mx.abs(out_per - out_last).max().item(), 1e-4)
        i = TYPES.index("full_attention", 3)
        k_per = c_per[per._cache_plan()[0][(i, 2)]].state[0]
        k_last = c_last[last._cache_plan()[0][(i, 2)]].state[0]
        self.assertEqual(k_last.shape, k_per.shape)
        self.assertLess(mx.abs(k_per - k_last).max().item(), 1e-5)
        step = last(self.tokens[:, :1], cache=c_last)
        self.assertEqual(c_last[last._cache_plan()[0][(i, 0)]].offset, 12)
        self.assertFalse(mx.isnan(step).any().item())

    def test_cache_layout(self):
        model = make_model(n_recurrent_loops=3)
        # input and output blocks: 2 each; recurrent block: gdp + attn per loop
        self.assertEqual(len(model.make_cache()), 4 + 6)
        model = make_model(n_recurrent_loops=3, recurrent_kv_cache_mode="last_loop")
        self.assertEqual(len(model.make_cache()), 4 + 3 + 1)

    def test_checkpoint_tensor_names(self):
        # Names in nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, layer numbers removed.
        linear = lambda n: {f"{n}.weight", f"{n}.bias"}
        lc, seam = "model.layers.N.loop_conditioning", "model.loop_seam"
        mixer = "q k v o z a b out up down".split()
        want = {f"model.layers.N.mixer.{n}_proj.weight" for n in mixer}
        want |= {f"model.layers.N.mixer.{n}" for n in ("A_log", "dt_bias")}
        want |= {f"model.layers.N.mixer.{n}.weight" for n in ("conv1d", "norm")}
        want |= {f"{lc}.up_proj.weight", f"{lc}.down_proj.weight"}
        for n in ("gamma_head", "beta_head", "gate_head", "adapter_gate"):
            want |= linear(f"{lc}.{n}")
        for n in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
            want |= linear(f"{seam}.{n}")
        want |= linear("model.loop_conditioner.mlp.0")
        want |= linear("model.loop_conditioner.mlp.2")
        want |= linear("model.state_update.proj")
        want |= {
            "model.layers.N.norm.weight",
            f"{seam}.entry_norm.weight",
            "model.state_update.base_alpha_raw",
            "model.embed_tokens.weight",
            "model.norm_f.weight",
            "lm_head.weight",
        }
        have = {
            re.sub(r"layers\.\d+\.", "layers.N.", k)
            for k, _ in tree_flatten(make_model().parameters())
        }
        self.assertEqual(have, want)

    def test_sanitize_conv_and_quant_predicate(self):
        model = make_model()
        w = mx.zeros((model.layers[0].mixer.conv_dim, 1, 4))
        out = model.sanitize({"model.layers.0.mixer.conv1d.weight": w})
        self.assertEqual(out["model.layers.0.mixer.conv1d.weight"].shape[1:], (4, 1))
        pred = model.quant_predicate
        self.assertFalse(pred("model.layers.5.loop_conditioning.gamma_head", None))
        self.assertFalse(pred("model.state_update.proj", None))
        self.assertTrue(pred("model.layers.5.mixer.up_proj", None))
        nn.quantize(
            model,
            group_size=32,
            bits=8,
            class_predicate=lambda p, m: hasattr(m, "to_quantized")
            and m.weight.shape[-1] % 32 == 0
            and pred(p, m),
        )
        out = model(self.tokens)
        self.assertEqual(out.shape, (1, self.tokens.shape[1], TINY["vocab_size"]))


if __name__ == "__main__":
    unittest.main()
