# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import os
import time
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "Q36_VERIFIED_PROBE"

class VerifiedProbe:
    def __init__(self, runner: Any, path: str) -> None:
        from vllm.v1.worker.gpu import async_utils

        self.f = open(path, "w", buffering=1 << 16)  # noqa: SIM115
        self.f.write("kind,reqs,tokens,fork_us,copy0_us,ready_us,end_us,tail_us\n")
        atexit.register(self.f.close)
        orig_sample = runner.sample_tokens
        probe = self

        def sample_tokens(*a, **kw):
            ws = getattr(runner, "q36_ws", None)
            if ws is not None and ws.pending is not None:
                kind, ib = "ws", ws.pending.input_batch
            else:
                ems = runner.execute_model_state
                ib = ems.input_batch if ems is not None else None
                kind = "mixed" if ib is not None and ib.has_prefill else "decode"
            out = orig_sample(*a, **kw)
            if out is not None and hasattr(out, "copy_event") and ib is not None:
                ev = torch.cuda.Event()
                ev.record()
                out._q36_probe = (kind, ib.num_reqs, ib.num_tokens, ev)
            return out

        runner.sample_tokens = sample_tokens
        if os.environ.get("Q36_VERIFIED_PROBE_COPY_PRIO"):
            lo, hi = torch.cuda.Stream.priority_range()
            runner.output_copy_stream = torch.cuda.Stream(priority=hi)
            logger.info("q36 verified probe: output copy stream at priority %d", hi)
        orig_init = async_utils.AsyncOutput.__init__
        orig_copy = async_utils.async_copy_to_np
        first: list = []

        seen: set = set()

        def copy_np(x):
            key = (tuple(x.shape), tuple(x.stride()), x.dtype, x.is_contiguous())
            if key not in seen and len(seen) < 32:
                seen.add(key)
                logger.info("q36 verified probe: D2H copy %s", key)

            if first and first[0] is None:
                ev = torch.cuda.Event()
                ev.record()
                first[0] = ev
            return orig_copy(x)

        async_utils.async_copy_to_np = copy_np

        def init(out, *a, **kw):
            ev = torch.cuda.Event()
            ev.record(kw["main_stream"] if "main_stream" in kw else a[3])
            first[:] = [None]
            try:
                orig_init(out, *a, **kw)
            finally:
                out._q36_c0 = first[0] if first else None
                first[:] = []
            out._q36_fork = ev

        async_utils.AsyncOutput.__init__ = init
        orig_get = async_utils.AsyncOutput.get_output

        def get_output(out):
            p = getattr(out, "_q36_probe", None)
            if p is not None:
                out._q36_probe = None
                kind, reqs, tokens, end = p
                fork = getattr(out, "_q36_fork", None) if kind != "ws" else None
                c0 = getattr(out, "_q36_c0", None) if kind != "ws" else None
                evs = [fork, c0, out.copy_event, end]
                done = [-1.0 if e is None else None for e in evs]
                t0 = time.perf_counter()
                first = True
                while any(d is None for d in done):
                    for i, e in enumerate(evs):
                        if done[i] is None and e.query():
                            done[i] = 0.0 if first else 1e6 * (time.perf_counter() - t0)
                    first = False
                    if any(d is None for d in done):
                        time.sleep(0)
                f_us, c_us, r, e = done
                probe.f.write(f"{kind},{reqs},{tokens},{f_us:.1f},{c_us:.1f},{r:.1f},{e:.1f},{e - r:.1f}\n")
            return orig_get(out)

        async_utils.AsyncOutput.get_output = get_output

def maybe_install(core: Any) -> VerifiedProbe | None:
    path = os.environ.get(ENV, "").strip()
    if not path:
        return None
    worker = getattr(getattr(core.model_executor, "driver_worker", None), "worker", None)
    runner = getattr(worker, "model_runner", None)
    if runner is None or not hasattr(runner, "sample_tokens"):
        logger.warning("q36 verified probe: no in-process model runner; off")
        return None
    path = path.replace("{pid}", str(os.getpid()))
    logger.info("q36 verified probe -> %s", path)
    return VerifiedProbe(runner, path)
