# Copyright © 2026 IPSupport LLC

"""How much memory the system can give now, and how hard it is pressed.

On macOS from the kernel's own counters (``host_statistics64``, the
``kern.memorystatus_vm_pressure_level`` sysctl). Elsewhere: nothing known
(None), and callers keep their fixed sizes.
"""

import ctypes
import ctypes.util
import os
import sys

NORMAL, WARN, CRITICAL = 1, 2, 4

# Below this much free disk space macOS can't add swap files (1 GB each):
# a pressed system then has nowhere to page out to and stalls.
LOW_SWAP_ROOM = 3 << 30
_SWAP_VOLUME = "/System/Volumes/VM"

_HOST_VM_INFO64 = 4


class _VMStats64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


_libc = None


def _lib():
    global _libc
    if _libc is None and sys.platform == "darwin":
        _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        _libc.mach_host_self.restype = ctypes.c_uint32
    return _libc


def _sysctl_int(name):
    lib = _lib()
    if lib is None:
        return None
    value = ctypes.c_int64(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if (
        lib.sysctlbyname(
            name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0
        )
        != 0
    ):
        return None
    return (
        value.value
        if size.value == 8
        else ctypes.c_int32(value.value & 0xFFFFFFFF).value
    )


def _vm_stats():
    lib = _lib()
    if lib is None:
        return None
    stats = _VMStats64()
    count = ctypes.c_uint32(ctypes.sizeof(stats) // 4)
    if (
        lib.host_statistics64(
            lib.mach_host_self(),
            _HOST_VM_INFO64,
            ctypes.byref(stats),
            ctypes.byref(count),
        )
        != 0
    ):
        return None
    return stats


def available_bytes():
    """Bytes the system can give without taking any from other apps: free
    pages, file cache and purgeable memory, and never more than its own
    estimate (``kern.memorystatus_level``, the percentage
    ``memory_pressure`` prints, which also counts other apps' memory it
    could compress). None if not known."""
    stats, page = _vm_stats(), _sysctl_int("hw.pagesize")
    if stats is None or not page:
        return None
    pages = (
        stats.free_count
        + stats.speculative_count
        + stats.purgeable_count
        + stats.external_page_count
    )
    free = pages * page
    level, total = _sysctl_int("kern.memorystatus_level"), total_bytes()
    if level is not None and 0 <= level <= 100 and total:
        free = min(free, total * level // 100)
    return free


def spare_bytes():
    """What a model may still take: the available memory less a twentieth
    of all memory. None if not known."""
    free, total = available_bytes(), total_bytes()
    if free is None or not total:
        return None
    return max(0, free - total // 20)


def total_bytes():
    return _sysctl_int("hw.memsize")


class _SwapUsage(ctypes.Structure):
    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_bool),
    ]


def _swap_avail():
    """Unused space in the swap files there are now (vm.swapusage)."""
    lib = _lib()
    if lib is None:
        return None
    usage = _SwapUsage()
    size = ctypes.c_size_t(ctypes.sizeof(usage))
    if (
        lib.sysctlbyname(
            b"vm.swapusage", ctypes.byref(usage), ctypes.byref(size), None, 0
        )
        != 0
    ):
        return None
    return usage.xsu_avail


def swap_room_bytes():
    """What swap can still take: the unused part of its files and the free
    disk space new ones can go in (APFS purgeable space not counted: it
    may not be freed in time). None if not known."""
    if sys.platform != "darwin":
        return None
    for path in (_SWAP_VOLUME, "/"):
        try:
            st = os.statvfs(path)
        except OSError:
            continue
        return st.f_bavail * st.f_frsize + (_swap_avail() or 0)
    return None


def pressure():
    """NORMAL, WARN or CRITICAL, or None if not known. Pressed with too
    little disk left for swap counts as CRITICAL: nothing more can be
    paged out."""
    level = _sysctl_int("kern.memorystatus_vm_pressure_level")
    if level not in (NORMAL, WARN, CRITICAL):
        return None
    if level == WARN:
        room = swap_room_bytes()
        if room is not None and room < LOW_SWAP_ROOM:
            return CRITICAL
    return level


def swap_exhausted():
    """The system is pressed and swap can't grow: loading a model now can
    stall the whole machine. A message saying so, or None."""
    level = pressure()
    room = swap_room_bytes()
    if level != CRITICAL or room is None or room >= LOW_SWAP_ROOM:
        return None
    return (
        f"Memory is under pressure and swap has only {room / 2**30:.1f} GB "
        "left on the disk: not loading a model now. Free up disk space or "
        "memory and try again."
    )
