# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Iterator

import torch

from vllm.q36.flags_launch_graph import STREAM_PRIORITY

ROLES = ("main", "side", "prefill", "copy")

def priority_range() -> tuple[int, int]:

    lo, hi = torch.cuda.Stream.priority_range()
    return lo, hi

def role_priority(role: str) -> int:
    if role not in ROLES:
        raise ValueError(f"unknown stream role {role!r} (one of {ROLES})")
    if not STREAM_PRIORITY:
        return 0
    lo, hi = priority_range()
    return hi if role in ("prefill", "copy") else 0

_streams: dict[tuple[int, str, int], torch.cuda.Stream] = {}
_lock = threading.Lock()

def get_stream(role: str, device: int | None = None, tag: int = 0) -> torch.cuda.Stream:

    if role == "main":
        return torch.cuda.current_stream(device)
    dev = torch.cuda.current_device() if device is None else device
    key = (dev, role, tag)
    with _lock:
        s = _streams.get(key)
        if s is None:
            with torch.cuda.device(dev):
                s = torch.cuda.Stream(priority=role_priority(role))
            _streams[key] = s
        return s

class SideStream:

    def __init__(self, role: str = "side", device: int | None = None, tag: int = 0):
        self.stream = get_stream(role, device, tag)
        self._fork = torch.cuda.Event()
        self._join = torch.cuda.Event()
        self.open = False

    @contextlib.contextmanager
    def fork(self) -> Iterator[torch.cuda.Stream]:

        main = torch.cuda.current_stream()
        self._fork.record(main)
        self.stream.wait_event(self._fork)
        self.open = True
        with torch.cuda.stream(self.stream):
            yield self.stream

    def join(self) -> bool:

        if not self.open:
            return False
        self._join.record(self.stream)
        torch.cuda.current_stream().wait_event(self._join)
        self.open = False
        return True

@functools.cache
def per_thread_side(role: str = "side", tag: int = 0) -> SideStream:

    return SideStream(role, tag=tag)
