# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import collections
import os
import time
from typing import Any

from vllm.logger import init_logger
from vllm.q36.flags_host_runtime import STEP_TRACE

logger = init_logger(__name__)

_COLS = ("step", "t_us", "sched_us", "exec_us", "sample_us", "wait_us", "update_us", "wall_us", "reqs",
         "decode_reqs", "prefill_tokens", "tokens", "gpu_span_us", "gpu_gap_us")

class StepTrace:
    def __init__(self, core: Any, path: str) -> None:
        import torch

        self.torch = torch
        self.core = core
        self.f = open(path, "w", buffering=1 << 16)  # noqa: SIM115
        self.f.write(",".join(_COLS) + "\n")
        self.t0 = time.perf_counter_ns()
        self.step = 0
        self.cur: dict[str, Any] | None = None
        self.pending: collections.deque = collections.deque()
        self.prev_end = None
        self.rows = 0
        self._wrap(core.scheduler, "schedule", "sched_us", on_return=self._on_schedule)
        self._wrap(core.model_executor, "execute_model", "exec_us")
        self._wrap(core.model_executor, "sample_tokens", "sample_us")
        self._wrap(core, "_wait_for_output", "wait_us")
        self._wrap(core.scheduler, "update_from_output", "update_us")
        orig_step = core.step_fn
        trace = self

        def step_fn(*a, **kw):
            trace._begin()
            try:
                return orig_step(*a, **kw)
            finally:
                trace._end()

        core.step_fn = step_fn
        self.runner = None
        worker = getattr(getattr(core.model_executor, "driver_worker", None), "worker", None)
        runner = getattr(worker, "model_runner", None)
        if runner is not None and hasattr(runner, "execute_model") and hasattr(runner, "sample_tokens"):
            self.runner = runner
            self._wrap(runner, "execute_model", None, pre=self._ev_start)
            self._wrap(runner, "sample_tokens", None, post=self._ev_end)
        atexit.register(self.close)
        logger.info("q36 step trace -> %s (GPU columns: %s)", path, "yes" if self.runner else "no")

    def _wrap(self, obj, name, key, on_return=None, pre=None, post=None):
        orig = getattr(obj, name)
        tr = self

        def w(*a, **kw):
            if pre is not None:
                pre()
            t = time.perf_counter_ns()
            try:
                r = orig(*a, **kw)
            finally:
                if key is not None and tr.cur is not None:
                    tr.cur[key] = tr.cur.get(key, 0) + time.perf_counter_ns() - t
            if post is not None:
                post()
            if on_return is not None:
                on_return(r)
            return r

        setattr(obj, name, w)

    def _ev(self, key):
        if self.cur is None:
            return
        ev = self.torch.cuda.Event(enable_timing=True)
        ev.record()
        self.cur[key] = ev

    def _ev_start(self):
        self._ev("_s")

    def _ev_end(self):
        self._ev("_e")

    def _on_schedule(self, so):
        if self.cur is None:
            return
        n = so.num_scheduled_tokens
        self.cur["reqs"] = len(n)
        self.cur["decode_reqs"] = sum(1 for v in n.values() if v <= 8)
        self.cur["prefill_tokens"] = sum(v for v in n.values() if v > 8)
        self.cur["tokens"] = so.total_num_scheduled_tokens

    def _begin(self):
        self.cur = {"_t": time.perf_counter_ns()}

    def _end(self):
        cur, self.cur = self.cur, None
        if cur is None:
            return
        cur["wall_us"] = time.perf_counter_ns() - cur["_t"]
        if cur.get("tokens", 0) == 0 and "_s" not in cur:

            if self.pending:
                prev = self.pending[-1]
                for k in ("sched_us", "exec_us", "sample_us", "wait_us", "update_us", "wall_us"):
                    prev[k] = prev.get(k, 0) + cur.get(k, 0)
            return
        cur["step"] = self.step
        self.step += 1
        self.pending.append(cur)
        self._drain(force=False)

    def _drain(self, force: bool):

        while len(self.pending) > (0 if force else 1):
            r = self.pending[0]
            s, e = r.get("_s"), r.get("_e")
            if s is not None and e is not None:
                if not force and not e.query():
                    break
                if force:
                    e.synchronize()
                r["gpu_span_us"] = s.elapsed_time(e) * 1e3
                if self.prev_end is not None:
                    r["gpu_gap_us"] = self.prev_end.elapsed_time(s) * 1e3
                self.prev_end = e
            else:
                self.prev_end = None
            self.pending.popleft()
            self._write(r)

    def _write(self, r):
        vals = []
        for c in _COLS:
            if c == "t_us":
                vals.append(f"{(r['_t'] - self.t0) / 1e3:.1f}")
            elif c.endswith("_us") and c not in ("gpu_span_us", "gpu_gap_us"):
                vals.append(f"{r.get(c, 0) / 1e3:.1f}")
            elif c in ("gpu_span_us", "gpu_gap_us"):
                v = r.get(c)
                vals.append("" if v is None else f"{v:.1f}")
            else:
                vals.append(str(r.get(c, 0)))
        self.f.write(",".join(vals) + "\n")
        self.rows += 1
        if self.rows % 256 == 0:
            self.f.flush()

    def close(self):
        try:
            self._drain(force=True)
            self.f.flush()
        except Exception:  # noqa: BLE001 - best effort at exit
            pass

def maybe_install(core: Any) -> StepTrace | None:

    path = STEP_TRACE.get()
    if not path:
        return None
    if "{pid}" in path:
        path = path.replace("{pid}", str(os.getpid()))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return StepTrace(core, path)
