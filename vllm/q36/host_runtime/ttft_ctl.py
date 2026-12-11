# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "Q36_TTFT_CTL"
_POLL_S = 0.5

class TtftCtl:
    def __init__(self, core: Any, path: str) -> None:
        self.core = core
        self.path = path
        self.mtime = 0.0
        self.next_poll = 0.0
        self.state: dict[str, str] = {}
        self.early_orig: bool | None = None
        orig = core.step_fn
        ctl = self

        def step_fn(*a, **kw):
            now = time.monotonic()
            if now >= ctl.next_poll:
                ctl.next_poll = now + _POLL_S
                ctl.poll()
            return orig(*a, **kw)

        core.step_fn = step_fn

    def poll(self) -> None:
        try:
            m = os.stat(self.path).st_mtime
        except OSError:
            return
        if m == self.mtime:
            return
        self.mtime = m
        try:
            with open(self.path) as f:
                kv = dict(
                    line.split("=", 1) for line in (s.strip() for s in f) if line and not line.startswith("#")
                    and "=" in line
                )
        except OSError:
            return
        changed = {k.strip(): v.strip() for k, v in kv.items() if self.state.get(k.strip()) != v.strip()}
        if not changed:
            return
        applied = []
        for k, v in changed.items():
            try:
                if k == "early":
                    on = v not in ("0", "", "off", "false")
                    conn = self._kv_connector()
                    if conn is not None:
                        from vllm.q36.launch_graph.whole_step import early_result_stock_steps

                        if self.early_orig is None:
                            self.early_orig = bool(getattr(conn, "requires_step_completion", False)
                                                   or getattr(conn, "_q36_early_cleared", False))
                        if on:
                            early_result_stock_steps(conn)
                        elif self.early_orig:
                            conn.requires_step_completion = True
                        applied.append(f"early={int(not getattr(conn, 'requires_step_completion', False))}")
                elif k == "late":
                    ls = getattr(self.core, "_q36_late", None)
                    if ls is not None:
                        ls.enabled = v not in ("0", "", "off", "false")
                        applied.append(f"late={int(ls.enabled)}")
                elif k == "switch_us":
                    us = int(v)
                    sys.setswitchinterval((us if us > 0 else 5000) * 1e-6)
                    applied.append(f"switch_us={us}")
                elif k == "handoff":
                    h = getattr(self.core, "_q36_ingress_handoff", None)
                    if h is not None:
                        h.enabled = v not in ("0", "", "off", "false")
                        applied.append(f"handoff={int(h.enabled)}")
                self.state[k] = v
            except (ValueError, TypeError) as e:
                logger.warning("q36 ttft ctl: bad %s=%s (%s)", k, v, e)
        if applied:
            line = f"{time.time():.6f} {os.getpid()} {' '.join(applied)}"
            logger.info("q36 ttft ctl: %s", line)
            try:
                with open(self.path + ".applied", "a") as f:
                    f.write(line + "\n")
            except OSError:
                pass

    def _kv_connector(self) -> Any:
        worker = getattr(getattr(self.core.model_executor, "driver_worker", None), "worker", None)
        runner = getattr(worker, "model_runner", None)
        return getattr(runner, "kv_connector", None)

def maybe_install(core: Any) -> TtftCtl | None:
    path = os.environ.get(ENV, "").strip()
    if not path:
        return None
    ctl = TtftCtl(core, path)
    logger.info("q36 ttft ctl: watching %s", path)
    return ctl
