# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import queue
import time
from collections import Counter, deque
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

FWD_T = 0.0

def _take_input(core: Any, req: tuple) -> None:

    from vllm.v1.engine.core import _INPUTS_HANDLED_DURING_STEP

    if req[0] in _INPUTS_HANDLED_DURING_STEP:
        core._handle_client_request(*req)
    else:
        core._deferred_inputs.append(req)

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
            _take_input(core, req)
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
        if getattr(self, "pf_q", 0.0):
            b = bucket(max(decoders, 1))
            pq = self.per_q.get(b)
            if pq is not None and len(pq[0]) >= _MIN_PERIOD_SAMPLES:
                return pq[1]
            lower = [k for k, v in self.per_q.items() if k < b and len(v[0]) >= _MIN_PERIOD_SAMPLES]
            return self.per_q[max(lower)][1] if lower else None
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

_ERR_WINDOW = 512
_ERR_MIN = 32
_ERR_REFRESH = 16
_LAUNCH_CLIP = 1.5

_PF_EDGES = (256, 512, 1024, 2048, 4096, 8192)
_PF_WINDOW = 256
_PF_REFRESH = 16

_PER_WINDOW = 64
_PER_Q = 0.2

def pf_bucket(tokens: int) -> int:

    for i, e in enumerate(_PF_EDGES):
        if tokens <= e:
            return i
    return len(_PF_EDGES)

class _Errs:

    __slots__ = ("buf", "q", "val", "fresh")

    def __init__(self, q: float) -> None:
        self.buf: deque = deque(maxlen=_ERR_WINDOW)
        self.q = q
        self.val = 0.0
        self.fresh = 0

    def add(self, x: float) -> None:
        self.buf.append(x)
        self.fresh += 1
        if self.fresh >= _ERR_REFRESH or len(self.buf) == _ERR_MIN:
            self.fresh = 0
            s = sorted(self.buf)
            self.val = max(0.0, s[min(len(s) - 1, int(self.q * len(s)))])

    def ready(self) -> bool:
        return len(self.buf) >= _ERR_MIN

class LateAdmit(LateSchedule):

    def __init__(self, core: Any, margin_us: int, quantile_pct: int, tail_us: int, pf_pct: int = 0) -> None:
        super().__init__(core, True, margin_us, 100)

        self.pf_q = min(max(pf_pct, 1), 100) / 100.0 if pf_pct > 0 else 0.0
        self.launch_bp: dict[tuple[int, int], _Ema] = {}
        self.recent_pf: deque = deque(maxlen=_PF_WINDOW)
        self.pf_star = len(_PF_EDGES)
        self._pf_fresh = 0
        self.ready_mixed = True
        self.per_q: dict[int, list] = {}
        q = min(max(quantile_pct, 50), 100) / 100.0
        self.tail0 = None if tail_us < 0 else tail_us * 1e-6
        self.per_err = _Errs(q)
        self.launch_err = _Errs(q)
        self.launch_b: dict[int, _Ema] = {}
        self.exec_end: dict[int, float] = {}
        sched = core.scheduler
        self.max_running = getattr(sched, "max_num_running_reqs", None)
        self.interval = getattr(sched, "_q36_prefill_interval", None)

        from vllm.q36.flags_r6t_ttft import ADMIT_FWD

        self.fwd = bool(ADMIT_FWD)
        self.fwd_rest = _Ema()

    def _launch_pf(self, decoders: int) -> float | None:

        db = bucket(max(decoders, 1))
        for pb in range(self.pf_star, -1, -1):
            e = self.launch_bp.get((db, pb))
            if e is not None and e.n >= _MIN_LAUNCH_SAMPLES:
                return e.v
        return self._launch(decoders)

    def _pf_note(self, pf: int) -> None:
        if pf > _PF_EDGES[-1]:

            return
        self.recent_pf.append(pf)
        self._pf_fresh += 1
        if self._pf_fresh >= _PF_REFRESH or len(self.recent_pf) == _MIN_LAUNCH_SAMPLES:
            self._pf_fresh = 0
            xs = sorted(self.recent_pf)
            self.pf_star = pf_bucket(xs[min(len(xs) - 1, int(self.pf_q * len(xs)))])

    def _launch(self, decoders: int) -> float | None:
        e = self.launch_b.get(bucket(max(decoders, 1)))
        if e is not None and e.n >= _MIN_LAUNCH_SAMPLES:
            return e.v
        return self.launch_mixed.v if self.launch_mixed.n >= _MIN_LAUNCH_SAMPLES else None

    def may_admit(self) -> bool:

        sched = self.core.scheduler
        running = sched.running
        if self.max_running is not None and len(running) >= self.max_running:
            self.stats["full"] += 1
            return False
        if self.interval is not None and self.interval.would_defer(sum(not r.is_prefill_chunk for r in running)):
            self.stats["interval"] += 1
            return False
        return True

    def before_schedule(self, batch_queue: Any) -> None:
        self.hold_next = False
        if not self.enabled or len(batch_queue) != 1:
            return
        core = self.core
        if core._deferred_inputs or not core.input_queue.empty() or len(core.scheduler.waiting) > 0:
            return
        if not self.may_admit():
            return
        self.eligible += 1
        if self.eligible % _CALIBRATE_EVERY == 0:
            self.stats["calibration"] += 1
            return
        lr = self.last_ready
        info = self.steps.get(id(batch_queue[0][1]))
        if lr is None or not lr[1] or info is None:
            self.stats["no_reference"] += 1
            return
        mixed, dec, _ = info
        per = self._period(dec)
        launch = self._launch_pf(dec) if self.pf_q else self._launch(dec)
        if per is None or launch is None or not self.per_err.ready() or not self.launch_err.ready():
            self.stats["no_estimate"] += 1
            return
        tail = 0.0 if (mixed or self.tail0 is None) else self.tail0 + 2e-6 * dec
        deadline = lr[0] + per + tail - launch - self.per_err.val - self.launch_err.val - self.margin
        self._hold(deadline)

    def _hold(self, deadline: float) -> None:
        core = self.core
        t0 = time.monotonic()
        if deadline - t0 < _MIN_HOLD_S:
            self.stats["short"] += 1
            return
        self.hold_next = True
        self.stats["held"] += 1
        try:
            req = core.input_queue.get(timeout=deadline - t0)
        except queue.Empty:
            req = None
        if req is not None:
            _take_input(core, req)
            self.stats["caught_add" if req[0] == self.add_type else "caught_other"] += 1
        self.held_s += time.monotonic() - t0

    def on_launched(self, so: Any, t_sched0: float, t_exec: float, t_sample: float) -> None:
        mixed, dec, pf = classify(so)
        if mixed and self.fwd:

            tf = FWD_T
            if t_sched0 < tf <= t_exec:
                self.fwd_rest.add(t_exec - tf)
                t_exec = tf
            else:
                self.stats["fwd_missing"] += 1
        if mixed:
            x = t_exec - t_sched0
            if self.pf_q:
                pred = self._launch_pf(dec)
                if pred is not None and pf_bucket(pf) <= self.pf_star:
                    self.launch_err.add(x - pred)
                e = self.launch_bp.setdefault((bucket(max(dec, 1)), pf_bucket(pf)), _Ema())
                e.add(min(x, _LAUNCH_CLIP * e.v) if e.n >= _MIN_LAUNCH_SAMPLES else x)
                self._pf_note(pf)
            else:
                pred = self._launch(dec)
                if pred is not None:
                    self.launch_err.add(x - pred)
            e = self.launch_b.setdefault(bucket(max(dec, 1)), _Ema())

            e.add(min(x, _LAUNCH_CLIP * e.v) if e.n >= _MIN_LAUNCH_SAMPLES else x)

        self.exec_end[id(so)] = t_sample if self.pf_q else t_exec
        super().on_launched(so, t_sched0, t_exec, t_sample)

    def on_ready(self, so: Any, seq0: int) -> None:

        from vllm.q36.host_runtime import event_wait

        info = self.steps.pop(id(so), None)
        t_exec = self.exec_end.pop(id(so), None)
        if event_wait.SEQ == seq0:
            self.last_ready = None
            return
        t_ready, blocked = event_wait.LAST_END, event_wait.LAST_US >= _BLOCKING_US
        lr = self.last_ready
        if (
            info is not None
            and blocked
            and lr is not None
            and lr[1]
            and not info[0]
            and not info[2]
            and t_exec is not None
            and t_exec <= lr[0]

            and not (self.pf_q and self.ready_mixed)
        ):
            x = t_ready - lr[0]
            pred = self._period(info[1])
            if pred is not None:
                self.per_err.add(pred - x)
            self.period.setdefault(bucket(info[1]), _Ema()).add(x)
            if self.pf_q:
                pq = self.per_q.setdefault(bucket(info[1]), [deque(maxlen=_PER_WINDOW), 0.0, 0])
                pq[0].append(x)
                pq[2] += 1
                if pq[2] >= 8 or len(pq[0]) <= _MIN_PERIOD_SAMPLES:
                    pq[2] = 0
                    xs = sorted(pq[0])
                    pq[1] = xs[int(_PER_Q * (len(xs) - 1))]
        self.last_ready = (t_ready, blocked)
        self.ready_mixed = info is None or bool(info[0])
        if t_ready - self._logged_at >= _STATS_LOG_S:
            self._logged_at = t_ready
            logger.info("q36 late admission: %s", self.summary())

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out["mode"] = "late_admit"
        if self.fwd:
            out["fwd_rest_ms"] = round(1e3 * self.fwd_rest.v, 3)
        out["err_period_ms"] = round(1e3 * self.per_err.val, 3)
        out["err_launch_ms"] = round(1e3 * self.launch_err.val, 3)
        out["launch_mixed_by_rows_ms"] = {
            b: round(1e3 * e.v, 3) for b, e in sorted(self.launch_b.items()) if e.n >= _MIN_LAUNCH_SAMPLES
        }
        if self.pf_q:
            out["pf_star_tokens"] = _PF_EDGES[self.pf_star] if self.pf_star < len(_PF_EDGES) else -1
            out["launch_mixed_by_rows_pf_ms"] = {
                f"{b}/{_PF_EDGES[p] if p < len(_PF_EDGES) else 'eager'}": round(1e3 * e.v, 3)
                for (b, p), e in sorted(self.launch_bp.items()) if e.n >= _MIN_LAUNCH_SAMPLES
            }
        return out

def maybe_install(core: Any) -> LateSchedule | None:

    import os

    from vllm.q36.flags_host_runtime import (
        LATE_ADMIT,
        LATE_ADMIT_MARGIN_US,
        LATE_ADMIT_QUANTILE_PCT,
        LATE_ADMIT_TAIL_US,
        LATE_SCHEDULE,
        LATE_SCHEDULE_MARGIN_US,
        LATE_SCHEDULE_SAFETY_PCT,
    )
    from vllm.q36.host_runtime import event_wait

    admit = bool(LATE_ADMIT)
    on = bool(LATE_SCHEDULE)
    if not admit and not on and not os.environ.get("Q36_TTFT_CTL"):
        return None
    if getattr(core, "batch_queue_size", 1) != 2 or getattr(core, "batch_queue", None) is None:
        logger.warning("q36 late schedule: needs async scheduling with a batch queue of 2; off")
        return None
    if not event_wait.enabled():
        logger.warning("q36 late schedule: needs VLLM_Q36_SPIN_WAIT (result-event timing); off")
        return None
    if admit:
        margin = int(LATE_ADMIT_MARGIN_US.get()) or 300
        quantile = int(LATE_ADMIT_QUANTILE_PCT.get()) or 90
        tail = int(LATE_ADMIT_TAIL_US.get()) or 400
        from vllm.q36 import flags_w3_mixed_host as W3

        pf_pct = (int(W3.LATE_ADMIT_PF_PCT.get()) or 90) if W3.LATE_ADMIT_PF else 0
        la = LateAdmit(core, margin, quantile, tail, pf_pct)
        logger.info("q36 late admission: installed (margin %d us, error quantile %d%%, tail %s us + 2 us/row, launch "
                    "estimate by prefill bucket: %s)", margin, quantile, tail if tail >= 0 else "no",
                    f"{pf_pct}% of admissions" if pf_pct else "off")
        return la
    margin = int(LATE_SCHEDULE_MARGIN_US.get()) or 500
    safety = int(LATE_SCHEDULE_SAFETY_PCT.get()) or 85
    ls = LateSchedule(core, on, margin, safety)
    logger.info("q36 late schedule: installed (%s, margin %d us, safety %d%%)", "on" if on else "off (runtime switch)",
                margin, safety)
    return ls
