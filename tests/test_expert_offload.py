# Copyright © 2026 IPSupport LLC

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.expert_offload import OffloadedSwitchGLU
from mlx_lm.models import qwen3_moe
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def _tiny_moe(path):
    config = {
        "model_type": "qwen3_moe",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "moe_intermediate_size": 64,
        "rms_norm_eps": 1e-5,
        "vocab_size": 100,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "tie_word_embeddings": False,
        "max_position_embeddings": 256,
        "norm_topk_prob": True,
        "rope_theta": 10000.0,
    }
    mx.random.seed(0)
    model = qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(config))
    nn.quantize(model, group_size=32, bits=4)
    config["quantization"] = {"group_size": 32, "bits": 4}
    mx.save_safetensors(
        str(path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (path / "config.json").write_text(json.dumps(config))


def _run(model, prompt, steps):
    cache = make_prompt_cache(model)
    logits = model(prompt, cache=cache)
    outs = [logits[:, -1]]
    y = mx.argmax(logits[:, -1], axis=-1)
    for _ in range(steps):
        logits = model(y[:, None], cache=cache)
        outs.append(logits[:, -1])
        y = mx.argmax(logits[:, -1], axis=-1)
    return mx.stack(outs)


class TestExpertOffload(unittest.TestCase):
    def test_same_logits_as_in_memory(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            _tiny_moe(path)
            prompt = mx.array([[1, 5, 9, 13, 2, 7, 3, 11, 4, 6]])
            ref, _ = load_model(path)
            expected = _run(ref, prompt, 6)
            for share in (1.0, 0.25):
                model, _ = load_model(path, model_config={"experts_on_disk": share})
                layers = [
                    m
                    for _, m in sorted(model.named_modules(), key=lambda r: r[0])
                    if isinstance(m, OffloadedSwitchGLU)
                ]
                self.assertEqual(len(layers), 2)
                got = _run(model, prompt, 6)
                self.assertTrue(
                    mx.allclose(got, expected, atol=1e-3, rtol=1e-3).item(),
                    f"share {share}",
                )
                # Never more experts kept than the share allows.
                budget = model._expert_budget
                for m in layers:
                    s = m._expert_store
                    self.assertEqual(s.capacity, max(1, round(8 * share)))
                    self.assertLessEqual(len(s.slot_of) + len(s.pending), s.capacity)
                self.assertLessEqual(
                    budget.used, max(budget.cap, layers[0]._expert_store.nbytes * 2)
                )
                # The first layer reads the second's experts ahead.
                self.assertIsNotNone(getattr(layers[0], "_read_ahead", None))
                self.assertGreater(layers[1]._expert_store.stats["read_ahead"], 0)


def layers_nbytes(model):
    return sum(s.nbytes for s in model._expert_budget.stores)


class TestBudget(unittest.TestCase):
    def test_auto_and_pressure(self):
        from mlx_lm import expert_offload, memory_status

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            _tiny_moe(path)
            prompt = mx.array([[1, 5, 9, 13, 2, 7, 3, 11, 4, 6]])
            ref, _ = load_model(path)
            expected = _run(ref, prompt, 4)
            # Plenty free: the model loads as it is.
            model, _ = load_model(path, model_config={"experts_on_disk": "auto"})
            self.assertFalse(hasattr(model, "_expert_budget"))
            # Little free: half of the experts fit.
            budget_cls = expert_offload._Budget
            old_free, old_floor = memory_status.spare_bytes, budget_cls.FLOOR
            budget_cls.FLOOR = 0
            memory_status.spare_bytes = lambda: budget_cls.RESERVE + 73728
            # MLX's buffer cache counts as free: empty it first.
            mx.clear_cache()
            try:
                model, _ = load_model(path, model_config={"experts_on_disk": "auto"})
                budget = model._expert_budget
                self.assertTrue(budget.auto)
                self.assertLess(budget.cap, budget.total)
                got = _run(model, prompt, 4)
            finally:
                memory_status.spare_bytes = old_free
                budget_cls.FLOOR = old_floor
            self.assertTrue(mx.allclose(got, expected, atol=1e-3, rtol=1e-3).item())
            # Memory pressure: the cache gives back a quarter at each check.
            used = budget.used
            budget.FLOOR = 0
            budget.auto = True
            # Not right after the last resize, and below a step's own need.
            budget.resized, budget.min_slots = 0.0, 1
            old = memory_status.pressure
            memory_status.pressure = lambda: memory_status.WARN
            try:
                budget.checked = 0
                budget.fit()
            finally:
                memory_status.pressure = old
            self.assertLess(budget.used, used)
            self.assertLessEqual(
                budget.used, max(int(used * 0.75), 2 * layers_nbytes(model))
            )
            self.assertTrue(
                mx.allclose(
                    _run(model, prompt, 4), expected, atol=1e-3, rtol=1e-3
                ).item()
            )


class TestResize(unittest.TestCase):
    def test_resize_with_reads_in_flight(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            _tiny_moe(path)
            prompt = mx.array([[1, 5, 9, 13, 2, 7, 3, 11, 4, 6]])
            ref, _ = load_model(path)
            expected = _run(ref, prompt, 6)
            model, _ = load_model(path, model_config={"experts_on_disk": 0.5})
            stores = model._expert_budget.stores
            _run(model, prompt, 2)
            # Reads ahead pending, then fewer slots, then more.
            for s in stores:
                s.request(range(8), ahead=True)
            for n in (2, 1, 6):
                for s in stores:
                    s.resize(n)
                    self.assertEqual(s.capacity, n)
                    self.assertFalse(s.pending)
                    self.assertLessEqual(len(s.slot_of), n)
            got = _run(model, prompt, 6)
            self.assertTrue(mx.allclose(got, expected, atol=1e-3, rtol=1e-3).item())


class TestIndependentPasses(unittest.TestCase):
    def test_lazy_passes_do_not_share_slots(self):
        # Passes whose inputs don't depend on each other, evaluated at the
        # end: a slot read into by a later pass must not change an earlier one.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            _tiny_moe(path)
            ref, _ = load_model(path)
            model, _ = load_model(path, model_config={"experts_on_disk": 0.25})
            mx.random.seed(1)
            tokens = [mx.random.randint(0, 100, (1, 1)) for _ in range(12)]

            def passes(m):
                outs = []
                for t in tokens:
                    outs.append(m(t, cache=make_prompt_cache(m)))
                mx.eval(outs)
                return mx.concatenate(outs)

            self.assertTrue(
                mx.allclose(passes(model), passes(ref), atol=1e-3, rtol=1e-3).item()
            )


class TestLayersMoe(unittest.TestCase):
    def test_qwen4_switch_glu(self):
        # Qwen4's package uses mlx_lm.layers.moe's own SwitchGLU.
        from mlx_lm.expert_offload import offload_experts
        from tests.test_qwen4_mtp import make_model

        def quantized():
            model = make_model()
            nn.quantize(
                model,
                group_size=32,
                bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized")
                and m.weight.shape[-1] % 32 == 0,
            )
            mx.eval(model.parameters())
            return model

        with tempfile.TemporaryDirectory() as d:
            ref = quantized()
            mx.save_safetensors(
                str(Path(d) / "model.safetensors"), dict(tree_flatten(ref.parameters()))
            )
            model = quantized()
            self.assertEqual(
                offload_experts(model, d, 0.5), 5
            )  # 4 layers and the MTP head
            prompt = mx.array([[5, 9, 2, 7, 3, 11, 4, 8]])
            self.assertTrue(
                mx.allclose(model(prompt), ref(prompt), atol=1e-4, rtol=1e-4).item()
            )


class TestSwitchMLP(unittest.TestCase):
    ARGS = dict(
        model_type="nemotron_h",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=4,
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        mamba_num_heads=4,
        mamba_head_dim=16,
        mamba_proj_bias=False,
        ssm_state_size=64,
        conv_kernel=3,
        n_groups=2,
        time_step_limit=(0.0, float("inf")),
        mlp_bias=False,
        layer_norm_epsilon=1e-4,
        use_bias=True,
        use_conv_bias=True,
        hybrid_override_pattern=["M", "E", "*", "E"],
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        n_group=1,
        n_routed_experts=8,
        n_shared_experts=1,
        topk_group=1,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )

    @staticmethod
    def _model(args, mixed):
        from mlx_lm.models import nemotron_h

        mx.random.seed(0)
        model = nemotron_h.Model(nemotron_h.ModelArgs(**args))
        # A zero router sends every token to the same experts.
        for _, m in model.named_modules():
            if isinstance(m, nemotron_h.MoEGate):
                m.weight = mx.random.normal(m.weight.shape)
                m.e_score_correction_bias = (
                    mx.random.normal(m.e_score_correction_bias.shape) * 0.1
                )

        def predicate(path, m):
            if not (hasattr(m, "to_quantized") and m.weight.shape[-1] % 32 == 0):
                return False
            if mixed and path.endswith("fc1"):
                return {"group_size": 32, "bits": 8}
            if mixed and path.endswith("fc2"):
                return {"group_size": 32, "bits": 3}
            return {"group_size": 32, "bits": 4}

        nn.quantize(model, class_predicate=predicate)
        mx.eval(model.parameters())
        return model

    def test_nemotron_h_fc1_fc2(self):
        # Nemotron-H's experts are a SwitchMLP: fc1 and fc2, no gate.
        from mlx_lm.expert_offload import offload_experts

        cases = [
            ("plain", {}, False),
            ("mixed bits", {}, True),
            ("latent", {"moe_latent_size": 32}, False),
        ]
        for name, extra, mixed in cases:
            args = dict(self.ARGS, **extra)
            with tempfile.TemporaryDirectory() as d:
                ref = self._model(args, mixed)
                mx.save_safetensors(
                    str(Path(d) / "model.safetensors"),
                    dict(tree_flatten(ref.parameters())),
                )
                # 40 tokens: the sorted path, and more experts than 2 slots.
                prompt = mx.array([[(i * 7) % 60 + 1 for i in range(40)]])
                expected = _run(ref, prompt, 6)
                for share in (1.0, 0.25):
                    model = self._model(args, mixed)
                    self.assertEqual(offload_experts(model, d, share), 2)
                    got = _run(model, prompt, 6)
                    self.assertTrue(
                        mx.allclose(got, expected, atol=1e-4, rtol=1e-4).item(),
                        f"{name}, share {share}",
                    )
                    if share == 0.25:
                        stats = Counter()
                        for s in model._expert_budget.stores:
                            stats.update(s.stats)
                        self.assertGreater(stats["read_unslotted"], 0, name)
                        self.assertGreater(stats["read_on_demand"], 2, name)
                        if "moe_latent_size" not in extra:
                            self.assertGreater(stats["read_ahead"], 0, name)


class TestBudgetLayers(unittest.TestCase):
    def test_layers_with_fewer_experts_settle(self):
        # Puzzle checkpoints: a layer can have fewer experts than the slots
        # the budget allows. It holds them all, and the budget then stops
        # resizing.
        from mlx_lm import expert_offload, memory_status

        class Store:
            def __init__(self, experts, capacity):
                self.experts, self.capacity, self.nbytes = experts, capacity, 1
                self.resizes = 0

            def resize(self, n):
                self.capacity = min(n, self.experts)
                self.resizes += 1

        budget = expert_offload._Budget(0, auto=True)
        budget.stores = [Store(4, 2), Store(16, 2)]
        budget.total = 20
        budget.FLOOR = 0
        old = memory_status.pressure, memory_status.spare_bytes
        memory_status.pressure = lambda: memory_status.NORMAL
        memory_status.spare_bytes = lambda: 1 << 40
        try:
            for _ in range(3):
                budget.checked = budget.resized = 0.0
                budget.fit()
        finally:
            memory_status.pressure, memory_status.spare_bytes = old
        self.assertEqual([s.capacity for s in budget.stores], [4, 10])
        self.assertEqual([s.resizes for s in budget.stores], [1, 1])


class TestMemoryStatus(unittest.TestCase):
    def test_counters(self):
        import sys

        from mlx_lm import memory_status

        if sys.platform != "darwin":
            self.assertIsNone(memory_status.available_bytes())
            return
        free, total = memory_status.available_bytes(), memory_status.total_bytes()
        self.assertGreater(free, 0)
        self.assertLess(free, total)
        self.assertIn(memory_status.pressure(), (1, 2, 4))

    def test_swap_that_cannot_grow(self):
        import sys

        from mlx_lm import memory_status

        if sys.platform != "darwin":
            self.assertIsNone(memory_status.swap_room_bytes())
            return
        self.assertGreater(memory_status.swap_room_bytes(), 0)
        old_level, old_room = memory_status._sysctl_int, memory_status.swap_room_bytes
        try:
            # Pressed, and less disk than a swap file: critical, no load.
            memory_status._sysctl_int = lambda name: (
                memory_status.WARN
                if name == "kern.memorystatus_vm_pressure_level"
                else old_level(name)
            )
            memory_status.swap_room_bytes = lambda: 1 << 30
            self.assertEqual(memory_status.pressure(), memory_status.CRITICAL)
            self.assertIn("1.0 GB", memory_status.swap_exhausted())
            with self.assertRaises(MemoryError):
                load_model(Path("/nonexistent"))
            # Plenty of disk: only the kernel's own level.
            memory_status.swap_room_bytes = lambda: 50 << 30
            self.assertEqual(memory_status.pressure(), memory_status.WARN)
            self.assertIsNone(memory_status.swap_exhausted())
        finally:
            memory_status._sysctl_int = old_level
            memory_status.swap_room_bytes = old_room


class TestFilePrefix(unittest.TestCase):
    def test_names(self):
        from mlx_lm.expert_offload import _file_prefix

        index = {
            "model.language_model.layers.3.experts.switch_glu.gate_proj.weight": 0,
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": 0,
            "mtp.layers.0.mlp.switch_mlp.gate_proj.weight": 0,
            "backbone.layers.1.mixer.switch_mlp.fc1.weight": 0,
        }
        # Wrapper names in another order.
        self.assertEqual(
            _file_prefix("language_model.model.layers.3.experts.switch_glu", index),
            "model.language_model.layers.3.experts.switch_glu",
        )
        # An MTP head's layer 0 is not the model's.
        self.assertEqual(
            _file_prefix("model.layers.0.mlp.switch_mlp", index),
            "model.layers.0.mlp.switch_mlp",
        )
        self.assertEqual(
            _file_prefix("mtp.layers.0.mlp.switch_mlp", index),
            "mtp.layers.0.mlp.switch_mlp",
        )
        self.assertIsNone(_file_prefix("other.layers.0.mlp.switch_mlp", index))
        # A SwitchMLP is found by its first projection, fc1.
        self.assertEqual(
            _file_prefix("backbone.layers.1.mixer.switch_mlp", index, "fc1"),
            "backbone.layers.1.mixer.switch_mlp",
        )
        self.assertIsNone(_file_prefix("backbone.layers.1.mixer.switch_mlp", index))
        # A repeated name is not the same as one.
        self.assertIsNone(_file_prefix("model.model.layers.0.mlp.switch_mlp", index))


if __name__ == "__main__":
    unittest.main()
