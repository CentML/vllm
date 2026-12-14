# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import time

import torch

from vllm.q36.flags_host_runtime import SPIN_WAIT, SPIN_WAIT_US
from vllm.q36.host_runtime import ensure_ops

_SLEEP_US = 0

@functools.cache
def enabled() -> bool:

    on = bool(SPIN_WAIT)
    if on:
        ensure_ops()
    return on

@functools.cache
def _spin_us() -> int:
    us = int(SPIN_WAIT_US.get())
    return us if us > 0 else -1

def make_event() -> torch.Event:

    return torch.Event(enable_timing=False, blocking=False)

def handle(event: torch.Event | torch.cuda.Event) -> int:

    h = getattr(event, "event_id", None)
    return int(h if h is not None else event.cuda_event)

SEQ = 0
LAST_END = 0.0
LAST_US = 0

def wait(event: torch.Event | torch.cuda.Event, spin_us: int | None = None) -> int:

    global SEQ, LAST_END, LAST_US
    us = torch.ops.q36_ops.host_event_wait(
        handle(event), _spin_us() if spin_us is None else int(spin_us), _SLEEP_US
    )
    LAST_END = time.monotonic()
    LAST_US = us
    SEQ += 1
    return us
