# Copyright © 2026 IPSupport LLC

"""Routed experts left on disk: run a MoE model that doesn't fit memory.

Each offloaded ``SwitchGLU`` (or ``SwitchMLP``: Nemotron-H's fc1/fc2
experts) keeps `capacity` of its experts in slot arrays
it computes from with ``gather_qmm``, least recently used out first (one
LRU per layer: layers run in a fixed cycle). A step waits for the router
and reads the experts it needs and doesn't have with ``pread`` straight
into free or evicted slots: memory is shared with the GPU, so there is no
copy and no new array. Stacked experts are one contiguous slice per tensor.
A prompt that needs more experts than the slots hold runs on a stack of
just those.

While a layer waits for its router, the next layer's router is applied to
the same input, and the experts it picks are read ahead in the background;
they enter the LRU as least recent. A wrong guess costs only a read. Reads
go through the OS file cache when what stays on disk fits in it.

``share`` is the part of the experts kept in memory, or "auto": as many as
the GPU limit and the memory free without taking any from other apps
allow, checked again while the model runs (fewer under memory pressure);
a model that fits loads as it is.
"""

import ctypes
import fcntl
import glob
import json
import logging
import os
import struct
import sys
import threading
import time
import weakref
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .models import switch_layers

_F_NOCACHE = 48
_DTYPES = {
    "U32": (np.uint32, mx.uint32),
    "U8": (np.uint8, mx.uint8),
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, mx.float16),
    "F32": (np.float32, mx.float32),
}
_GLU = ("gate_proj", "up_proj", "down_proj")
_MLP = ("fc1", "fc2")


def _parts(projections):
    return [(p, k) for p in projections for k in ("weight", "scales", "biases")]


# Calls with at most this many tokens read the next layer's guess ahead.
_DECODE_TOKENS = 4


def _tensor_index(model_path):
    """Tensor name -> (file, absolute offset, bytes, dtype, shape)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        for name, t in header.items():
            a, b = t["data_offsets"]
            out[name] = (f, 8 + n + a, b - a, t["dtype"], t["shape"])
    return out


def _file_prefix(module_path, index, first="gate_proj"):
    """The checkpoint's name for a module: the same "layers.N...." tail and
    the same names before it in any order ("language_model.model" is
    "model.language_model" on disk). `first`: the module's first
    projection. None if not exactly one matches."""
    i = module_path.find("layers.")
    if i < 0:
        return None
    tail = module_path[i:]
    head = Counter(filter(None, module_path[:i].split(".")))
    found = []
    for k in index:
        if not k.endswith(f".{first}.weight"):
            continue
        prefix = k[: -len(f".{first}.weight")]
        j = prefix.find("layers.")
        if (
            j >= 0
            and prefix[j:] == tail
            and Counter(filter(None, prefix[:j].split("."))) == head
        ):
            found.append(prefix)
    return found[0] if len(found) == 1 else None


def _close(pool, fds):
    pool.shutdown(wait=True)
    for fd in fds.values():
        os.close(fd)


class _Reader:
    """pread from a pool, a file descriptor per file. Closed with the model.
    With ``page_cache=False`` (macOS) reads bypass the OS file cache."""

    def __init__(self, threads=16, page_cache=True):
        self.pool = ThreadPoolExecutor(threads)
        self.page_cache = page_cache
        self.fds = {}
        self.lock = threading.Lock()
        weakref.finalize(self, _close, self.pool, self.fds)

    def fd(self, f):
        with self.lock:
            if f not in self.fds:
                fd = os.open(f, os.O_RDONLY)
                if sys.platform == "darwin" and not self.page_cache:
                    fcntl.fcntl(fd, _F_NOCACHE, 1)
                self.fds[f] = fd
            return self.fds[f]

    def read_into(self, f, off, view):
        fd, done, n = self.fd(f), 0, len(view)
        while done < n:
            got = os.preadv(fd, [view[done:]], off + done)
            if got <= 0:
                raise OSError(f"Short read from {f} at {off + done}")
            done += got

    def read(self, f, off, n):
        buf = np.empty(n, dtype=np.uint8)
        self.read_into(f, off, memoryview(buf))
        return buf


class _Budget:
    """Memory for every offloaded layer's expert slots, in bytes, shared out
    as the same number of slots per layer (layers run in a fixed cycle: one
    LRU over all of them would drop the next layer's experts first). With
    `auto` it follows the memory the GPU limit and the system leave free,
    checked again while the model runs; under memory pressure it shrinks."""

    # Kept free for the KV cache, activations and the rest of the system.
    RESERVE = 2 << 30
    # Never less, even under pressure: below it every step reads it all.
    FLOOR = 256 << 20
    CHECK_SECONDS = 0.5
    SHRINK_SECONDS = 5.0
    GROW_SECONDS = 30.0

    def __init__(self, cap, auto=False):
        self.cap = cap
        self.auto = auto
        self.total = 0  # all offloaded experts, bytes
        self.stores = []
        self.leader = None  # the store that checks memory: the first layer's
        self.checked = 0.0
        self.resized = time.monotonic()
        # Never fewer slots than a decoding step uses (set at the first one).
        self.min_slots = 1
        # The rest of the weights: not loaded yet when the model loads.
        self.rest = 0

    @property
    def used(self):
        return sum(s.capacity * s.nbytes for s in self.stores)

    def slots(self):
        """Slots per layer the cap allows."""
        per_slot = sum(s.nbytes for s in self.stores) or 1
        return max(1, int(self.cap // per_slot))

    def fit(self):
        """In auto mode: set the cap from the memory free now, and resize
        the layers' slots if it changed by much."""
        if not self.auto:
            return
        now = time.monotonic()
        if now - self.checked < self.CHECK_SECONDS:
            return
        self.checked = now
        from . import memory_status

        used = self.used
        level = memory_status.pressure() or 0
        pressed = level >= memory_status.WARN
        if pressed:
            mx.clear_cache()
        limit = mx.device_info().get("max_recommended_working_set_size") or 0
        loaded = max(0, mx.get_active_memory() - used)
        # The rest of the weights, loaded or still to load.
        to_load = max(0, self.rest - loaded)
        room = limit - max(loaded, self.rest) - self.RESERVE if limit else self.total
        free = memory_status.spare_bytes()
        if free is not None:
            # MLX's own buffer cache is ours to give back.
            free += mx.get_cache_memory()
            room = min(room, used + free - to_load - self.RESERVE)
        if level >= memory_status.CRITICAL:
            room = 0
        elif pressed:
            room = min(room, int(used * 0.75))
        self.cap = min(max(room, self.FLOOR), self.total)
        if not self.stores:
            return
        # Resizing copies every layer's slots: only for a real change, and
        # growing not often (free memory moves with the file cache).
        # Layers can have different expert counts (Puzzle checkpoints): each
        # holds at most its own.
        n = max(self.slots(), self.min_slots)
        targets = [min(n, s.experts) for s in self.stores]
        want = max(targets)
        current = max(s.capacity for s in self.stores)
        since = now - self.resized
        shrink = want < current and (
            (pressed and since >= self.SHRINK_SECONDS) or want <= current * 0.85
        )
        grow = want >= current * 1.25 and since >= self.GROW_SECONDS
        if shrink or grow:
            for s, t in zip(self.stores, targets):
                if t != s.capacity:
                    s.resize(t)
            # The old slots go back to the system, not to MLX's buffer cache.
            mx.clear_cache()
            self.resized = now
            logging.info(f"Experts on disk: {n} expert slots per layer (was {current})")


def _address(a):
    return ctypes.addressof(ctypes.c_char.from_buffer(memoryview(a)))


class _ExpertStore:
    """One SwitchGLU's experts on disk, up to `capacity` of them in slot
    arrays the layer computes from. A miss is read straight into a free or
    least recently used slot: memory is shared with the GPU, so there is no
    copy and no new array."""

    def __init__(self, glu, slices, experts, reader, capacity):
        self.glu = glu
        self.slices = slices
        self.experts = experts
        self.reader = reader
        self.nbytes = sum(s[2] for s in slices.values())  # one expert
        self.capacity = 0
        self.slot_of = OrderedDict()  # expert -> slot, least recent first
        self.pending = {}  # expert -> (slot, Future of the read)
        self.free = []
        self.bufs = {}
        self.addrs = {}
        self.stats = Counter()
        self.reads = 0
        self.inflight = None  # the last output computed from the slots
        self.lock = threading.Lock()
        self.slot_lock = threading.Lock()
        self.resize(capacity)

    def resize(self, capacity):
        """New slot arrays of `capacity`, keeping the most recent experts."""
        capacity = max(1, min(capacity, self.experts))
        with self.slot_lock:
            for e, (_slot, f, _) in list(self.pending.items()):
                try:
                    f.result()
                except Exception:
                    del self.pending[e]
            self._settle()
            self._drain()
            keep = list(self.slot_of.items())[-capacity:]
            bufs, addrs = {}, {}
            for key, (_f, _off, _stride, dt, shape) in self.slices.items():
                b = mx.zeros((capacity, *shape), dtype=_DTYPES[dt][1])
                mx.eval(b)
                bufs[key], addrs[key] = b, _address(b)
            for i, (_e, old) in enumerate(keep):
                for key, (_f, _off, stride, _dt, _shape) in self.slices.items():
                    ctypes.memmove(
                        addrs[key] + i * stride, self.addrs[key] + old * stride, stride
                    )
            self.bufs, self.addrs, self.capacity = bufs, addrs, capacity
            self.slot_of = OrderedDict((e, i) for i, (e, _) in enumerate(keep))
            self.free = list(range(len(keep), capacity))
            for (p, k), b in bufs.items():
                setattr(getattr(self.glu, p), k, b)

    def _drain(self):
        """Wait for the GPU work still reading the slots before one is
        overwritten (an output started with async_eval)."""
        if self.inflight is not None:
            mx.eval(self.inflight)
            self.inflight = None

    def _write(self, e, slot):
        for key, (f, off, stride, _dt, _shape) in self.slices.items():
            dst = (ctypes.c_char * stride).from_address(self.addrs[key] + slot * stride)
            self.reader.read_into(f, off + e * stride, memoryview(dst).cast("B"))

    def _take_slot(self, keep, ahead):
        if self.free:
            return self.free.pop()
        for e in self.slot_of:  # least recent first
            if e not in keep:
                self._drain()
                return self.slot_of.pop(e)
        if ahead:
            return None
        # A guess still being read gives way to an expert this step needs.
        for e, (slot, f, guessed) in list(self.pending.items()):
            if guessed and e not in keep:
                if not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass
                del self.pending[e]
                self.stats["guess_dropped"] += 1
                return slot
        return None

    def request(self, experts, keep=(), ahead=False):
        """Start reading the experts not in a slot nor being read. Never
        evicts one in `keep`."""
        with self.slot_lock:
            for e in experts:
                if e in self.slot_of or e in self.pending:
                    continue
                slot = self._take_slot(keep, ahead)
                if slot is None:
                    break
                self.pending[e] = (
                    slot,
                    self.reader.pool.submit(self._write, e, slot),
                    ahead,
                )
                self.stats["read_ahead" if ahead else "read_on_demand"] += 1
                self.reads += 1

    def _settle(self, only=None):
        """Finished reads into the slot map: wait for `only`'s, take any
        that are done. Guesses go in as least recent."""
        for e in list(self.pending):
            slot, f, ahead = self.pending[e]
            if (only is not None and e in only) or f.done():
                f.result()
                del self.pending[e]
                self.slot_of[e] = slot
                if ahead:
                    self.slot_of.move_to_end(e, last=False)

    def slots(self, used):
        """`used` in slots (len(used) <= capacity): their slot numbers."""
        keep = set(used)
        self.request(used, keep)
        with self.slot_lock:
            self._settle(keep)
            for e in used:
                self.slot_of.move_to_end(e)
            return {e: self.slot_of[e] for e in used}

    def arrays(self, used):
        """`used` as a stack of their own (more than the slots hold): those
        in slots copied from there, the others read in parallel."""
        with self.slot_lock:
            self._settle()
            have = {e: self.slot_of[e] for e in used if e in self.slot_of}
            out, jobs = {}, []
            for key, (f, off, stride, dt, shape) in self.slices.items():
                a = mx.zeros((len(used), *shape), dtype=_DTYPES[dt][1])
                mx.eval(a)
                base = _address(a)
                for i, e in enumerate(used):
                    if e in have:
                        ctypes.memmove(
                            base + i * stride,
                            self.addrs[key] + have[e] * stride,
                            stride,
                        )
                    else:
                        dst = (ctypes.c_char * stride).from_address(base + i * stride)
                        view = memoryview(dst).cast("B")
                        jobs.append(
                            self.reader.pool.submit(
                                self.reader.read_into, f, off + e * stride, view
                            )
                        )
                out[key] = a
        for j in jobs:
            j.result()
        self.stats["read_unslotted"] += len(used) - len(have)
        return out


def _switch_classes():
    """The expert modules' classes with their projections, and the
    QuantizedSwitchLinear classes: models.switch_layers and layers.moe
    (newer model packages) each have their own."""
    kinds = [(switch_layers.SwitchGLU, _GLU), (switch_layers.SwitchMLP, _MLP)]
    linears = [switch_layers.QuantizedSwitchLinear]
    try:
        from .layers import moe

        kinds.append((moe.SwitchGLU, _GLU))
        if hasattr(moe, "SwitchMLP"):
            kinds.append((moe.SwitchMLP, _MLP))
        linears.append(moe.QuantizedSwitchLinear)
    except ImportError:
        pass
    return kinds, tuple(linears)


_OFFLOADED = {}


def _offloaded_class(cls):
    if cls not in _OFFLOADED:
        _OFFLOADED[cls] = type(
            f"Offloaded{cls.__name__}", (OffloadedSwitchGLU, cls), {}
        )
    return _OFFLOADED[cls]


class OffloadedSwitchGLU:
    """Mixed into a SwitchGLU's class: its experts are read from disk as
    they're needed."""

    def __call__(self, x, indices):
        with self._expert_store.lock:
            return self._call(x, indices)

    def _call(self, x, indices):
        store = self._expert_store
        if store is store._budget.leader:
            store._budget.fit()
        ahead = getattr(self, "_read_ahead", None)
        guess = None
        if ahead is not None and indices.size <= _DECODE_TOKENS * indices.shape[-1]:
            guess = ahead[0](x, indices.shape[-1])
        mx.eval(indices) if guess is None else mx.eval(indices, guess)
        idx = np.array(indices)  # what the router chose: needed to read
        used = sorted(set(idx.reshape(-1).tolist()))
        if guess is not None:
            budget = store._budget
            budget.min_slots = max(
                budget.min_slots, min(store.experts, 2 * idx.shape[-1])
            )
        if len(used) <= store.capacity:
            store.request(used, set(used))
            if guess is not None:
                ahead[1].request(set(np.array(guess).reshape(-1).tolist()), ahead=True)
            slot = store.slots(used)
            lut = np.zeros(store.experts, dtype=np.uint32)
            lut[list(slot)] = list(slot.values())
            y = super().__call__(x, mx.array(lut[idx]))
            # Start it now: the GPU runs it while the next layer is built.
            mx.async_eval(y)
            store.inflight = y
            return y
        # A prompt that uses more experts than the slots hold.
        arrays = store.arrays(used)
        for (p, k), v in arrays.items():
            setattr(getattr(self, p), k, v)
        pos = np.zeros(store.experts, dtype=np.uint32)
        pos[used] = np.arange(len(used), dtype=np.uint32)
        try:
            y = super().__call__(x, mx.array(pos[idx]))
            mx.eval(y)
        finally:
            for (p, k), b in store.bufs.items():
                setattr(getattr(self, p), k, b)
        return y


_INT_TYPES = (mx.uint32, mx.int32, mx.uint64, mx.int64)


def _guesser(holder):
    """A function (x, k) -> the k experts `holder`'s router would pick for
    x, or None. A router that returns indices gives them; one that returns
    logits is ranked as its model does (sigmoid plus a score bias, if any)."""
    gate = getattr(holder, "gate", None)
    if not isinstance(gate, nn.Module):
        gate = getattr(holder, "router", None)
    if not isinstance(gate, nn.Module):
        return None
    bias = None
    for owner in (holder, gate):
        for name in ("e_score_correction_bias", "expert_bias"):
            if isinstance(getattr(owner, name, None), mx.array):
                bias = getattr(owner, name)

    unusable = []

    def guess(x, k):
        if unusable:
            return None
        try:
            out = gate(x)
        except ValueError:
            # The experts' input isn't the router's (a latent projection):
            # no guesses from this router.
            unusable.append(True)
            return None
        if isinstance(out, (tuple, list)):
            return next((o for o in out if o.dtype in _INT_TYPES), None)
        s = out.astype(mx.float32)
        if bias is not None:
            s = mx.sigmoid(s) + bias
        return mx.argpartition(-s, kth=k - 1, axis=-1)[..., :k]

    return guess


def _link_read_ahead(model, offloaded):
    """Give each offloaded layer the next layer's router guess and store.
    Layers are grouped by the names before "layers." (an MTP head is apart)."""
    modules = dict(model.named_modules())
    groups = {}
    for name, m in offloaded:
        i = name.find("layers.")
        n = name[i + len("layers.") :].split(".", 1)[0]
        if i < 0 or not n.isdigit():
            continue
        groups.setdefault(name[:i], []).append((int(n), name, m))
    linked = 0
    for layers in groups.values():
        layers.sort(key=lambda r: r[0])
        for (_, _, m), (_, name, nxt) in zip(layers, layers[1:]):
            guess = None
            parent = name
            for _ in range(2):
                parent = parent.rsplit(".", 1)[0]
                if parent in modules:
                    guess = _guesser(modules[parent])
                if guess is not None:
                    break
            if guess is not None:
                object.__setattr__(m, "_read_ahead", (guess, nxt._expert_store))
                linked += 1
    return linked


def offload_experts(model, model_path, share, read_ahead=True, page_cache=True):
    """Leave `model`'s routed experts on disk and keep `share` of them in
    memory, or with share "auto" as many as the free memory allows (none
    left on disk if all fit). Before its parameters are evaluated: the
    experts' stacked arrays are never read. Returns how many layers it
    applies to."""
    index = _tensor_index(model_path)
    auto = str(share).lower() == "auto"
    kinds, linear_classes = _switch_classes()
    found = []
    for name, m in model.named_modules():
        if isinstance(m, OffloadedSwitchGLU):
            continue
        projections = next((p for cls, p in kinds if isinstance(m, cls)), None)
        if projections is None:
            continue
        if not all(
            isinstance(getattr(m, p, None), linear_classes) for p in projections
        ):
            continue
        if any(
            getattr(getattr(m, p), "global_scale", None) is not None
            for p in projections
        ):
            continue  # per-expert nvfp4 scales: not handled here
        if any("bias" in getattr(m, p) for p in projections):
            continue  # experts with a linear bias: kept in memory
        prefix = _file_prefix(name, index, projections[0])
        if prefix is None:
            continue
        slices = {}
        experts = None
        for p, k in _parts(projections):
            key = f"{prefix}.{p}.{k}"
            if key not in index:
                continue
            f, off, nbytes, dt, shape = index[key]
            if dt not in _DTYPES or shape[0] == 0:
                slices = None
                break
            experts = shape[0]
            slices[(p, k)] = (f, off, nbytes // shape[0], dt, shape[1:])
        if not slices:
            continue
        found.append((name, m, slices, experts))

    budget = _Budget(0, auto=auto)
    per_slot = sum(sum(s[2] for s in r[2].values()) for r in found)
    budget.total = sum(r[3] * sum(s[2] for s in r[2].values()) for r in found)
    every = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    budget.rest = max(0, every - budget.total)
    if auto:
        budget.fit()
        if found and budget.cap >= budget.total:
            logging.info("Experts on disk: the model fits the free memory, all kept")
            return 0
    else:
        budget.cap = int(budget.total * float(share))
    slots = max(1, int(budget.cap // max(1, per_slot)))
    if page_cache and auto:
        # The file cache helps only if what stays on disk fits in it.
        from . import memory_status

        spare = memory_status.spare_bytes()
        on_disk = budget.total - slots * per_slot
        page_cache = spare is None or on_disk <= spare // 2

    reader = _Reader(page_cache=page_cache)
    offloaded = []
    for name, m, slices, experts in found:
        store = _ExpertStore(m, slices, experts, reader, slots)
        store._budget = budget
        budget.stores.append(store)
        m.__class__ = _offloaded_class(type(m))
        object.__setattr__(m, "_expert_store", store)
        offloaded.append((name, m))
    done = len(offloaded)

    def order(name):
        i = name.find("layers.")
        n = name[i + len("layers.") :].split(".", 1)[0] if i >= 0 else ""
        return ("mtp" in name, int(n) if n.isdigit() else 0)

    if offloaded:
        budget.leader = min(offloaded, key=lambda r: order(r[0]))[1]._expert_store
    linked = _link_read_ahead(model, offloaded) if read_ahead else 0
    object.__setattr__(model, "_expert_budget", budget)
    if done:
        how = "as free memory allows" if auto else f"{float(share):.0%}"
        logging.info(
            f"Experts on disk: {done} MoE layers, {slots} expert slots each "
            f"({how}: {budget.used / 2**30:.1f} GB), "
            f"{linked} read ahead by router guess, "
            f"reads {'through' if page_cache else 'past'} the file cache"
        )
    else:
        logging.warning(
            "Experts on disk: no MoE layer found that can be read from the checkpoint"
        )
    return done
