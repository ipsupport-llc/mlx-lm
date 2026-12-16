# Copyright © 2026 IPSupport LLC

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.layer_offload import _pick
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def _tiny_dense(path, quantize=True):
    config = {
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 6,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 100,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
    }
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs.from_dict(config))
    if quantize:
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


class TestLayerOffload(unittest.TestCase):
    def test_same_logits_as_in_memory(self):
        prompt = mx.array([[1, 5, 9, 13, 2, 7, 3, 11, 4, 6]])
        for quantize in (True, False):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)
                _tiny_dense(path, quantize)
                ref, _ = load_model(path)
                expected = _run(ref, prompt, 6)
                for share in (0.5, 0.0):
                    model, _ = load_model(path, model_config={"layers_on_disk": share})
                    stream = model._layer_stream
                    self.assertEqual(len(stream.order), 3 if share == 0.5 else 6)

                    # Streamed layers hold no weights between calls.
                    def resting():
                        for layer in stream.order:
                            held = dict(tree_flatten(layer._layer_placeholders))
                            for k, v in tree_flatten(layer.parameters()):
                                self.assertIs(v, held[k])

                    resting()
                    got = _run(model, prompt, 6)
                    self.assertTrue(
                        mx.allclose(got, expected, atol=1e-4, rtol=1e-4).item(),
                        f"share {share} quantized {quantize}",
                    )
                    self.assertGreaterEqual(stream.reads, 7 * len(stream.order))
                    resting()

    def test_pick(self):
        self.assertEqual(_pick(10, 0), [])
        self.assertEqual(_pick(10, 5), [1, 3, 5, 7, 9])
        self.assertEqual(_pick(4, 9), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
