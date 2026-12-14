# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

class OutputHandoff:
    def __init__(self, core: Any, timeout_us: int, enabled: bool = True) -> None:
        self.enabled = enabled
        self.timeout = max(timeout_us, 1) * 1e-6
        self.cond = threading.Condition(threading.Lock())
        self.sent_id = 0
        self.target = 0
        self.last_put = 0
        self.cur: Any = None
        self.waits = 0
        self.timeouts = 0
        self._install(core)

    def _install(self, core: Any) -> None:
        h = self

        orig_step = core.step_fn

        def step_fn(*a, **kw):
            outputs, executed = orig_step(*a, **kw)

            h.target = id(next(reversed(outputs.values()))) if outputs else 0
            return outputs, executed

        core.step_fn = step_fn

        orig_post = core.post_step

        def post_step(model_executed: bool) -> None:
            target = h.target
            h.target = 0

            if target and target == h.last_put and h.enabled:
                with h.cond:
                    if h.sent_id != target:
                        h.waits += 1
                        if not h.cond.wait_for(lambda: h.sent_id == target, h.timeout):
                            h.timeouts += 1
            orig_post(model_executed)

        core.post_step = post_step

        q = core.output_queue
        orig_put = q.put_nowait

        def put_nowait(item):
            if isinstance(item, tuple):
                h.last_put = id(item[1])
            return orig_put(item)

        q.put_nowait = put_nowait
        orig_get = q.get

        def get(*a, **kw):
            item = orig_get(*a, **kw)
            h.cur = item
            return item

        q.get = get

        orig_send = core._send_msg_tracking_payload

        def _send_msg_tracking_payload(*a, **kw):
            out = orig_send(*a, **kw)
            item = h.cur
            if isinstance(item, tuple):
                with h.cond:
                    h.sent_id = id(item[1])
                    h.cond.notify_all()
            return out

        core._send_msg_tracking_payload = _send_msg_tracking_payload

def install(core: Any, timeout_us: int, enabled: bool = True) -> OutputHandoff:
    h = OutputHandoff(core, timeout_us, enabled)
    logger.info("q36 ingress: output hand-off after each step's outputs (cap %d us)%s", timeout_us,
                "" if enabled else ", off until switched on at runtime (Q36_TTFT_CTL)")
    return h
