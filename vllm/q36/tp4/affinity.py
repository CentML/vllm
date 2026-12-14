# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

def _cpulist(text: str) -> set[int]:
    out: set[int] = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out

def _numa_of_device(dev: int) -> int:
    p = torch.cuda.get_device_properties(dev)
    bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    f = Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
    try:
        return max(int(f.read_text()), 0)
    except (OSError, ValueError):
        return 0

def rank_cpus(rank: int, world: int, allowed: set[int] | None = None) -> set[int]:

    allowed = set(os.sched_getaffinity(0)) if allowed is None else set(allowed)
    node_of: dict[int, int] = {}
    for path in glob.glob("/sys/devices/system/node/node*/cpulist"):
        node = int(Path(path).parent.name[4:])
        for c in _cpulist(Path(path).read_text()) & allowed:
            node_of[c] = node
    cores: dict[frozenset, frozenset] = {}
    for c in sorted(allowed):
        try:
            sib = frozenset(_cpulist(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text()))
        except OSError:
            sib = frozenset([c])
        cores[sib] = frozenset(sib & allowed)
    by_node: dict[int, list[frozenset]] = {}
    for core in sorted(set(cores.values()), key=min):
        by_node.setdefault(node_of.get(min(core), 0), []).append(core)
    nodes = [_numa_of_device(d) for d in range(world)]
    mine = [d for d in range(world) if nodes[d] == nodes[rank]]
    free = by_node.get(nodes[rank], [])
    if not free or rank not in mine:
        return set()
    per, extra = divmod(len(free), len(mine))
    k = mine.index(rank)
    lo = k * per + min(k, extra)
    take = free[lo:lo + per + (1 if k < extra else 0)]
    return set().union(*take) if take else set()

def pin_rank(rank: int, world: int) -> set[int] | None:

    try:
        cpus = rank_cpus(rank, world)
        if not cpus:
            logger.warning("q36 TP4 rank CPU pinning (VLLM_Q36_TP4_RANK_CPUS): no CPU share for rank %d; not pinned", rank)
            return None
        n = 0
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
                n += 1
            except OSError:
                pass
        os.sched_setaffinity(0, cpus)
        logger.info("q36 TP4 rank %d pinned to %d CPUs on NUMA node %d (%s), %d threads (VLLM_Q36_TP4_RANK_CPUS)", rank,
                    len(cpus), _numa_of_device(rank), _render(cpus), n)
        from vllm.q36 import flags_r6_small as _r6s

        if _r6s.RANK_NUMA_MIGRATE:
            migrate_to_node(_numa_of_device(rank), rank)
        return cpus
    except Exception as e:  # noqa: BLE001 - placement is best effort
        logger.warning("q36 TP4 rank CPU pinning failed: %r; not pinned", e)
        return None

def migrate_to_node(node: int, rank: int) -> int | None:

    import ctypes
    import platform

    try:
        nodes = sorted(int(Path(p).name[4:]) for p in glob.glob("/sys/devices/system/node/node[0-9]*"))
        if len(nodes) < 2 or node not in nodes:
            return 0
        maxnode = max(nodes) + 2
        words = (maxnode + 63) // 64
        old = (ctypes.c_ulong * words)()
        new = (ctypes.c_ulong * words)()
        for n in nodes:
            if n != node:
                old[n // 64] |= 1 << (n % 64)
        new[node // 64] |= 1 << (node % 64)
        nr = {"aarch64": 238, "x86_64": 256}.get(platform.machine())
        if nr is None:
            return None
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        import time as _time

        t0 = _time.monotonic()
        r = libc.syscall(ctypes.c_long(nr), ctypes.c_long(0), ctypes.c_ulong(maxnode), old, new)
        dt = _time.monotonic() - t0
        if r < 0:
            logger.warning("q36 TP4 rank %d NUMA migrate to node %d failed: errno %d", rank, node, ctypes.get_errno())
            return None
        logger.info("q36 TP4 rank %d memory migrated to NUMA node %d in %.2f s, %d pages not moved "
                    "(VLLM_Q36_R6_SMALL_RANK_NUMA_MIGRATE)", rank, node, dt, r)
        return int(r)
    except Exception as e:  # noqa: BLE001 - placement is best effort
        logger.warning("q36 TP4 rank %d NUMA migrate failed: %r", rank, e)
        return None

def _render(cpus: set[int]) -> str:
    out, s = [], sorted(cpus)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(f"{s[i]}-{s[j]}" if j > i else str(s[i]))
        i = j + 1
    return ",".join(out)
