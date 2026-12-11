# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import queue
import time
from collections import Counter
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_ALPHA = 0.2
_MIN_PERIOD_SAMPLES = 8
_MIN_LAUNCH_SAMPLES = 4
_MIN_HOLD_S = 100e-6
_BLOCKING_US = 20
_CALIBRATE_EVERY = 8
_STATS_LOG_S = 30.0

def bucket(decoders: int) -> int:

    if decoders <= 8:
        return decoders
    if decoders <= 64:
        return (decoders + 3) // 4 * 4
    return (decoders + 15) // 16 * 16

def classify(so: Any) -> tuple[bool, int, int]:

    nst = so.num_scheduled_tokens
    spec = so.scheduled_spec_decode_tokens or {}
    if getattr(so, "num_spec_tokens_to_schedule", 0) > 0 or spec:
        dec = [r for r in nst if r in spec]
    else:
        dec = [r for r, t in nst.items() if t == 1]
    dec_tokens = sum(nst[r] for r in dec)
    pf = so.total_num_scheduled_tokens - dec_tokens
    return pf > 0, len(dec), pf

class _Ema:
    __slots__ = ("v", "n")

    def __init__(self) -> None:
        self.v = 0.0
        self.n = 0

    def add(self, x: float) -> None:
        self.v = x if self.n == 0 else self.v + _ALPHA * (x - self.v)
        self.n += 1

class LateSchedule:
    def __init__(self, core: Any, enabled: bool, margin_us: int, safety_pct: int) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        self.core = core
        self.enabled = enabled
        self.margin = max(margin_us, 0) * 1e-6
        self.safety = min(max(safety_pct, 10), 100) / 100.0
        self.add_type = EngineCoreRequestType.ADD
        self.period: dict[int, _Ema] = {}
        self.launch_mixed = _Ema()
        self.launch_decode = _Ema()
        self.steps: dict[int, tuple[bool, int, bool]] = {}
        self.last_ready: tuple[float, bool] | None = None
        self.hold_next = False
        self.eligible = 0
        self.stats: Counter = Counter()
        self.held_s = 0.0
        self._logged_at = time.monotonic()

    def before_schedule(self, batch_queue: Any) -> None:

        self.hold_next = False
        if not self.enabled or len(batch_queue) != 1:
            return
        core = self.core
        if core._deferred_inputs or not core.input_queue.empty() or len(core.scheduler.waiting) > 0:
            return
        self.eligible += 1
        if self.eligible % _CALIBRATE_EVERY == 0:
            self.stats["calibration"] += 1
            return
        lr = self.last_ready
        so = batch_queue[0][1]
        info = self.steps.get(id(so))
        if lr is None or not lr[1] or info is None:
            self.stats["no_reference"] += 1
            return
        per = self._period(info[1])
        if per is None or self.launch_mixed.n < _MIN_LAUNCH_SAMPLES:
            self.stats["no_estimate"] += 1
            return
        deadline = lr[0] + self.safety * per - (2.0 - self.safety) * self.launch_mixed.v - self.margin
        t0 = time.monotonic()
        if deadline - t0 < _MIN_HOLD_S:
            self.stats["short"] += 1
            return
        self.hold_next = True
        self.stats["held"] += 1
        q = core.input_queue
        try:
            req = q.get(timeout=deadline - t0)
        except queue.Empty:
            req = None
        if req is not None:
            core._handle_client_request(*req)
            self.stats["caught_add" if req[0] == self.add_type else "caught_other"] += 1
        self.held_s += time.monotonic() - t0

    def on_launched(self, so: Any, t_sched0: float, t_exec: float, t_sample: float) -> None:

        mixed, dec, _ = classify(so)
        self.steps[id(so)] = (mixed, dec, self.hold_next)
        self.hold_next = False
        if mixed:
            self.launch_mixed.add(t_exec - t_sched0)
        else:
            self.launch_decode.add(t_sample - t_sched0)

    def on_ready(self, so: Any, seq0: int) -> None:

        from vllm.q36.host_runtime import event_wait

        info = self.steps.pop(id(so), None)
        if event_wait.SEQ == seq0:

            self.last_ready = None
            return
        t_ready, blocked = event_wait.LAST_END, event_wait.LAST_US >= _BLOCKING_US
        lr = self.last_ready
        if info is not None and blocked and lr is not None and lr[1] and not info[0] and not info[2]:
            self.period.setdefault(bucket(info[1]), _Ema()).add(t_ready - lr[0])
        self.last_ready = (t_ready, blocked)
        if t_ready - self._logged_at >= _STATS_LOG_S:
            self._logged_at = t_ready
            logger.info("q36 late schedule: %s", self.summary())

    def _period(self, decoders: int) -> float | None:
        b = bucket(max(decoders, 1))
        e = self.period.get(b)
        if e is not None and e.n >= _MIN_PERIOD_SAMPLES:
            return e.v

        lower = [k for k, v in self.period.items() if k < b and v.n >= _MIN_PERIOD_SAMPLES]
        return self.period[max(lower)].v if lower else None

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            **dict(self.stats),
            "held_ms_total": round(1e3 * self.held_s, 1),
            "launch_mixed_ms": round(1e3 * self.launch_mixed.v, 3),
            "launch_decode_ms": round(1e3 * self.launch_decode.v, 3),
            "period_ms": {b: round(1e3 * e.v, 3) for b, e in sorted(self.period.items()) if e.n >= 2},
        }

def maybe_install(core: Any) -> LateSchedule | None:

    import os

    from vllm.q36.flags_host_runtime import LATE_SCHEDULE, LATE_SCHEDULE_MARGIN_US, LATE_SCHEDULE_SAFETY_PCT
    from vllm.q36.host_runtime import event_wait

    on = bool(LATE_SCHEDULE)
    if not on and not os.environ.get("Q36_TTFT_CTL"):
        return None
    if getattr(core, "batch_queue_size", 1) != 2 or getattr(core, "batch_queue", None) is None:
        logger.warning("q36 late schedule: needs async scheduling with a batch queue of 2; off")
        return None
    if not event_wait.enabled():
        logger.warning("q36 late schedule: needs VLLM_Q36_SPIN_WAIT (result-event timing); off")
        return None
    margin = int(LATE_SCHEDULE_MARGIN_US.get()) or 500
    safety = int(LATE_SCHEDULE_SAFETY_PCT.get()) or 85
    ls = LateSchedule(core, on, margin, safety)
    logger.info("q36 late schedule: installed (%s, margin %d us, safety %d%%)", "on" if on else "off (runtime switch)",
                margin, safety)
    return ls
