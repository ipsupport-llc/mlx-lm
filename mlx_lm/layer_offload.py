# Copyright © 2026 IPSupport LLC

"""Decoder layers left on disk: run a model larger than GPU memory.

Some of the model's layers stay in memory; the others are read from the
checkpoint each time they run and let go after. The layers on disk are
spread out, so the next one is read while the GPU runs those in between.
Reads bypass the OS file cache: a token reads them all in turn, more than
a cache can hold, and filling it would push other apps out of memory.

``share`` is the part of the layers kept in memory, or "auto": as many as
the GPU memory limit and the free memory allow.
"""

import ctypes
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .expert_offload import _DTYPES, _Reader, _tensor_index

# Big tensors are read in parts of this size, in parallel.
_PART = 16 << 20
# Kept free for the KV cache, activations and the rest of the system.
_RESERVE = 2 << 30


def _layer_list(model):
    """The model's longest list of decoder layers ("...layers"), heaviest
    first if two are as long (a vision tower's layers are lighter)."""
    best, best_key = None, None
    for name, m in model.named_modules():
        layers = getattr(m, "layers", None)
        if not isinstance(layers, list) or len(layers) < 2:
            continue
        if not all(isinstance(l, nn.Module) for l in layers):
            continue
        size = sum(v.nbytes for _, v in tree_flatten(m.parameters()))
        key = (len(layers), size)
        if best_key is None or key > best_key:
            prefix = f"{name}.layers" if name else "layers"
            best, best_key = (prefix, layers), key
    return best


def _file_names(prefix, i, layer, index):
    """Checkpoint key for each of layer i's parameters, or None if one is
    missing. Names before "layers." may differ in order or wrapping."""
    tails = {}
    for k in index:
        j = k.find(f"layers.{i}.")
        if j >= 0:
            tails.setdefault(k[j + len(f"layers.{i}.") :], []).append(k)
    out = {}
    for path, _ in tree_flatten(layer.parameters()):
        keys = tails.get(path, [])
        if len(keys) != 1:
            return None
        out[path] = keys[0]
    return out


class _LayerStream:
    """Reads the layers on disk in turn, one or two ahead, straight into a
    few layer-sized arrays used in turn (memory is shared with the GPU: no
    copy, no new arrays)."""

    def __init__(self, reader, depth=2):
        self.reader = reader
        self.parts = ThreadPoolExecutor(8)
        self.depth = depth
        self.order = []  # streamed layers, in run order
        self.rings = {}  # layer shape -> free buffers {path: (array, address)}
        self.held = {}  # position -> (buffer, Future of the read)
        self.lock = threading.Lock()
        self.reads = 0

    def add_buffers(self, layer, count):
        sig = layer._layer_sig
        if sig in self.rings:
            return
        ring = []
        for _ in range(count):
            buf = {}
            for path, (_f, _off, _n, dt, shape) in layer._layer_files.items():
                a = mx.zeros(shape, dtype=_DTYPES[dt][1])
                mx.eval(a)
                buf[path] = (a, _address(a))
            ring.append(buf)
        self.rings[sig] = ring

    def _fill(self, layer, buf):
        jobs = []
        for path, (f, off, n, _dt, _shape) in layer._layer_files.items():
            base = buf[path][1]
            for a in range(0, n, _PART):
                m = min(_PART, n - a)
                dst = (ctypes.c_char * m).from_address(base + a)
                jobs.append(
                    self.parts.submit(
                        self.reader.read_into, f, off + a, memoryview(dst).cast("B")
                    )
                )
        for j in jobs:
            j.result()

    def request(self, pos):
        with self.lock:
            if pos in self.held:
                return True
            layer = self.order[pos]
            ring = self.rings[layer._layer_sig]
            if not ring:
                return False
            buf = ring.pop()
            self.held[pos] = (buf, self.reader.pool.submit(self._fill, layer, buf))
            self.reads += 1
            return True

    def take(self, pos):
        """Layer `pos`'s weights as arrays; starts reading the next ones."""
        if not self.request(pos):
            # Buffers held by reads ahead that are not next: give one back.
            with self.lock:
                sig = self.order[pos]._layer_sig
                far = max(
                    (p for p in self.held if self.order[p]._layer_sig == sig),
                    key=lambda p: (p - pos) % len(self.order),
                )
                buf, f = self.held.pop(far)
            f.result()
            self.release(far, buf)
            self.request(pos)
        with self.lock:
            buf, future = self.held[pos]
        for d in range(1, self.depth + 1):
            self.request((pos + d) % len(self.order))
        future.result()
        return buf

    def release(self, pos, buf):
        with self.lock:
            if self.held.get(pos, (None,))[0] is buf:
                del self.held[pos]
            self.rings[self.order[pos]._layer_sig].append(buf)


def _address(a):
    return ctypes.addressof(ctypes.c_char.from_buffer(memoryview(a)))


def _arrays(tree):
    return [v for _, v in tree_flatten(tree) if isinstance(v, mx.array)]


class _StreamedLayer:
    """Mixed into a layer's class: its weights come from disk for each call."""

    def __call__(self, *args, **kwargs):
        stream, pos = self._layer_stream, self._layer_pos
        buf = stream.take(pos)
        self.update(tree_unflatten([(p, a) for p, (a, _) in buf.items()]))
        try:
            out = super().__call__(*args, **kwargs)
            # Run the layer now, its cache updates too (passed by name or
            # not): its buffer is read into again after this.
            states = [
                getattr(a, "state", None)
                for a in (*args, *kwargs.values())
                if not isinstance(a, mx.array) and hasattr(a, "state")
            ]
            mx.eval(_arrays(out) + _arrays(states))
        finally:
            self.update(self._layer_placeholders)
            stream.release(pos, buf)
        return out


def _placeholders(layer):
    """Arrays of the parameters' shapes and types that take no memory."""
    out = []
    for path, v in tree_flatten(layer.parameters()):
        out.append(
            (path, mx.broadcast_to(mx.zeros((1,) * v.ndim, dtype=v.dtype), v.shape))
        )
    return tree_unflatten(out)


def _streamed_class(cls):
    return type(f"Streamed{cls.__name__}", (_StreamedLayer, cls), {})


def _pick(n_layers, n_stream):
    """n_stream layer numbers spread evenly over n_layers."""
    if n_stream <= 0:
        return []
    n_stream = min(n_stream, n_layers)
    return sorted(
        {
            min(n_layers - 1, int((k + 0.5) * n_layers / n_stream))
            for k in range(n_stream)
        }
    )


def offload_layers(model, model_path, share):
    """Leave part of `model`'s decoder layers on disk, read for each call.
    Before its parameters are evaluated. Returns how many layers it applies
    to."""
    from .expert_offload import OffloadedSwitchGLU

    if any(isinstance(m, OffloadedSwitchGLU) for _, m in model.named_modules()):
        logging.info("Layers on disk: not used, the experts are on disk already")
        return 0
    found = _layer_list(model)
    if found is None:
        logging.warning("Layers on disk: no list of layers found")
        return 0
    prefix, layers = found
    index = _tensor_index(model_path)
    sizes = [sum(v.nbytes for _, v in tree_flatten(l.parameters())) for l in layers]
    layer_bytes = sum(sizes)
    every = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    if str(share).lower() == "auto":
        from . import memory_status

        limit = mx.device_info().get("max_recommended_working_set_size") or every
        room = limit - (every - layer_bytes) - _RESERVE - 3 * max(sizes)
        free = memory_status.spare_bytes()
        if free is not None:
            # Also room for the layers read from disk in the file cache.
            room = min(room, free - (every - layer_bytes) - _RESERVE - 3 * max(sizes))
        keep = max(0, room) / max(1, layer_bytes)
    else:
        keep = float(share)
    keep = min(1.0, max(0.0, keep))
    n_stream = math.ceil(len(layers) * (1 - keep) - 1e-9)
    chosen = _pick(len(layers), n_stream)
    if not chosen:
        logging.info("Layers on disk: all layers fit in memory")
        return 0
    # Each token reads all of them in turn: a file cache can't hold that
    # cycle and would only push other apps out of memory.
    stream = _LayerStream(_Reader(page_cache=False))
    done = []
    for i in chosen:
        layer = layers[i]
        names = _file_names(prefix, i, layer, index)
        if names is None:
            continue
        files = {}
        for path, v in tree_flatten(layer.parameters()):
            f, off, n, dt, shape = index[names[path]]
            if dt not in _DTYPES or tuple(shape) != tuple(v.shape):
                files = None
                break
            files[path] = (f, off, n, dt, shape)
        if not files:
            continue
        object.__setattr__(layer, "_layer_files", files)
        object.__setattr__(
            layer,
            "_layer_sig",
            tuple(sorted((p, tuple(s[4]), s[3]) for p, s in files.items())),
        )
        object.__setattr__(layer, "_layer_stream", stream)
        holder = _placeholders(layer)
        object.__setattr__(layer, "_layer_placeholders", holder)
        layer.update(holder)
        layer.__class__ = _streamed_class(type(layer))
        object.__setattr__(layer, "_layer_pos", len(done))
        done.append(i)
    stream.order = [layers[i] for i in done]
    for layer in stream.order:
        stream.add_buffers(layer, stream.depth + 1)
    if done:
        stream.request(0)
        streamed = sum(sizes[i] for i in done)
        logging.info(
            f"Layers on disk: {len(done)} of {len(layers)} layers "
            f"({streamed / 2**30:.1f} GB) read from disk for each use"
        )
    object.__setattr__(model, "_layer_stream", stream)
    return len(done)
