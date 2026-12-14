# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_DIR = "Q36_INGEST_TRACE_DIR"
_REQ_COLS = (
    "req",
    "ext",
    "arrival",
    "rx",
    "pp0",
    "pp1",
    "add",
    "add1",
    "sched",
    "sched_step",
    "out",
    "out_step",
    "launch",
    "get",
    "sent",
    "prompt",
    "cached",
    "nhash",
    "chunks",
)
_EGRESS_COLS = ("step", "u1", "get", "sent", "outputs")
_FIN_COLS = ("req", "ext", "step", "u1")
_STEP_COLS = ("step", "s0", "s1", "e1", "x1", "w0", "w1", "u1", "reqs", "new", "tokens", "pf_tokens")
_DECODE_MAX_TOKENS = 8
_FLUSH_ROWS = 512
_FLUSH_S = 5.0

def _us(t: float) -> int:
    return int(t * 1e6)

class _Req:
    __slots__ = (
        "ext",
        "arrival",
        "rx",
        "pp0",
        "pp1",
        "add",
        "add1",
        "sched",
        "sched_step",
        "out",
        "out_step",
        "launch",
        "get",
        "prompt",
        "cached",
        "nhash",
        "chunks",
    )

    def __init__(self) -> None:
        self.ext = ""
        self.arrival = 0.0
        self.rx = 0.0
        self.pp0 = 0.0
        self.pp1 = 0.0
        self.add = 0.0
        self.add1 = 0.0
        self.sched = 0.0
        self.sched_step = -1
        self.out = 0.0
        self.out_step = -1
        self.launch = 0.0
        self.get = 0.0
        self.prompt = 0
        self.cached = -1
        self.nhash = -1
        self.chunks = 0

class IngressTrace:

    def __init__(self, core: Any, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.tag = cvd.replace(",", "_") if cvd else f"pid{os.getpid()}"
        self.dir = out_dir
        self.lock = threading.Lock()
        self.rf = open(os.path.join(out_dir, f"reqs-{self.tag}.csv"), "w", buffering=1 << 18)  # noqa: SIM115
        self.rf.write(",".join(_REQ_COLS) + "\n")
        self.sf = open(os.path.join(out_dir, f"steps-{self.tag}.csv"), "w", buffering=1 << 18)  # noqa: SIM115
        self.sf.write(",".join(_STEP_COLS) + "\n")
        self.ef = open(os.path.join(out_dir, f"egress-{self.tag}.csv"), "w", buffering=1 << 18)  # noqa: SIM115
        self.ef.write(",".join(_EGRESS_COLS) + "\n")
        self.ff = open(os.path.join(out_dir, f"fin-{self.tag}.csv"), "w", buffering=1 << 18)  # noqa: SIM115
        self.ff.write(",".join(_FIN_COLS) + "\n")
        with open(os.path.join(out_dir, f"meta-{self.tag}.json"), "w") as f:
            json.dump(
                {
                    "egress_cols": _EGRESS_COLS,
                    "fin_cols": _FIN_COLS,
                    "pid": os.getpid(),
                    "tag": self.tag,
                    "start_unix": time.time(),
                    "req_cols": _REQ_COLS,
                    "step_cols": _STEP_COLS,
                },
                f,
            )
        self.rows = 0
        self.last_flush = time.monotonic()
        self.reqs: dict[str, _Req] = {}
        self.awaiting_first: set[str] = set()

        self.eco_meta: dict[int, tuple] = {}
        self.out_pending: tuple | None = None
        self.ext_of: dict[str, str] = {}
        self.local = threading.local()
        self.step = 0
        self.so_rows: dict[int, list] = {}
        self.last_so_row: list | None = None
        self.wait = (0.0, 0.0)
        self.closed = False
        self._install(core)
        atexit.register(self.close)
        logger.info("q36 ingress trace -> %s (tag %s)", out_dir, self.tag)

    def _install(self, core: Any) -> None:
        tr = self
        clock = time.time

        def on_recv() -> None:
            tr.local.rx = clock()

        core._q36_ingress_on_recv = on_recv

        orig_pp = core.preprocess_add_request

        def preprocess_add_request(request):
            t0 = clock()
            out = orig_pp(request)
            t1 = clock()
            r = _Req()
            r.ext = request.external_req_id or ""
            r.arrival = float(request.arrival_time or 0.0)
            r.rx = getattr(tr.local, "rx", 0.0)
            r.pp0, r.pp1 = t0, t1
            p = request.prompt_token_ids
            r.prompt = len(p) if p is not None else 0
            bh = request.block_hashes
            r.nhash = len(bh) if bh is not None else -1
            tr.reqs[request.request_id] = r
            tr.ext_of[request.request_id] = r.ext
            return out

        core.preprocess_add_request = preprocess_add_request

        orig_add = core.add_request

        def add_request(request, request_wave: int = 0):
            r = tr.reqs.get(request.request_id)
            if r is None:
                return orig_add(request, request_wave)
            r.add = clock()
            tr.awaiting_first.add(request.request_id)
            try:
                return orig_add(request, request_wave)
            finally:
                r.add1 = clock()

        core.add_request = add_request

        sched = core.scheduler
        orig_schedule = sched.schedule

        def schedule(*a, **kw):
            s0 = clock()
            so = orig_schedule(*a, **kw)
            s1 = clock()
            n = so.total_num_scheduled_tokens
            if n > 0:
                step = tr.step
                tr.step += 1
                new = so.scheduled_new_reqs
                pf = 0
                for nr in new:
                    r = tr.reqs.get(nr.req_id)
                    if r is not None and r.sched == 0.0:
                        r.sched = s1
                        r.sched_step = step
                        r.cached = nr.num_computed_tokens
                if len(so.num_scheduled_tokens) != 0:
                    for rid, k in so.num_scheduled_tokens.items():
                        if k > _DECODE_MAX_TOKENS or rid in tr.awaiting_first:
                            pf += k
                            r = tr.reqs.get(rid)
                            if r is not None and r.out == 0.0:
                                r.chunks += 1
                row = [step, s0, s1, 0.0, 0.0, 0.0, 0.0, 0.0, len(so.num_scheduled_tokens), len(new), n, pf]
                tr.so_rows[id(so)] = row
                tr.last_so_row = row
            else:
                tr.last_so_row = None
            return so

        sched.schedule = schedule

        ex = core.model_executor
        orig_exec = ex.execute_model

        def execute_model(*a, **kw):
            out = orig_exec(*a, **kw)
            row = tr.last_so_row
            if row is not None:
                row[3] = clock()
            return out

        ex.execute_model = execute_model
        orig_sample = ex.sample_tokens

        def sample_tokens(*a, **kw):
            out = orig_sample(*a, **kw)
            row = tr.last_so_row
            if row is not None:
                row[4] = clock()
            return out

        ex.sample_tokens = sample_tokens

        orig_wait = core._wait_for_output

        def _wait_for_output(future):
            w0 = clock()
            try:
                return orig_wait(future)
            finally:
                tr.wait = (w0, clock())

        core._wait_for_output = _wait_for_output

        orig_update = sched.update_from_output

        def update_from_output(so, model_output):
            outs = orig_update(so, model_output)
            u1 = clock()
            row = tr.so_rows.pop(id(so), None)
            if row is not None:
                row[5], row[6] = tr.wait
                row[7] = u1
                tr._write_step(row)
            tr.wait = (0.0, 0.0)
            if outs:
                aw = tr.awaiting_first
                step = row[0] if row is not None else -1
                launch = (row[4] or row[3]) if row is not None else 0.0
                fin = None
                for eco in outs.values():
                    ids = None
                    for o in eco.outputs:
                        rid = o.request_id
                        if rid in aw and o.new_token_ids:
                            aw.discard(rid)
                            r = tr.reqs.get(rid)
                            if r is not None:
                                r.out, r.out_step, r.launch = u1, step, launch
                                if ids is None:
                                    ids = []
                                ids.append(rid)
                        if o.finish_reason is not None:
                            aw.discard(rid)
                            if fin is None:
                                fin = []
                            fin.append(f"{rid},{tr.ext_of.pop(rid, '')},{step},{_us(u1)}\n")
                    tr.eco_meta[id(eco)] = (step, u1, ids, len(eco.outputs))
                if fin is not None:
                    tr._write(tr.ff, fin)
            return outs

        sched.update_from_output = update_from_output

        q = core.output_queue
        orig_get = q.get

        def get(*a, **kw):
            item = orig_get(*a, **kw)
            if tr.eco_meta and isinstance(item, tuple):
                meta = tr.eco_meta.pop(id(item[1]), None)
                if meta is not None:
                    tr.out_pending = (meta, clock())
            return item

        q.get = get
        orig_send = core._send_msg_tracking_payload

        def _send_msg_tracking_payload(*a, **kw):
            out = orig_send(*a, **kw)
            pend = tr.out_pending
            if pend is not None:
                tr.out_pending = None
                sent = clock()
                (step, u1, ids, n), g = pend
                tr._write(tr.ef, [f"{step},{_us(u1)},{_us(g)},{_us(sent)},{n}\n"])
                if ids is not None:
                    for rid in ids:
                        r = tr.reqs.get(rid)
                        if r is not None:
                            r.get = g
                    tr._write_reqs(ids, sent)
            return out

        core._send_msg_tracking_payload = _send_msg_tracking_payload

    def _write_step(self, row: list) -> None:
        line = (
            f"{row[0]},{_us(row[1])},{_us(row[2])},{_us(row[3])},{_us(row[4])},{_us(row[5])},{_us(row[6])},"
            f"{_us(row[7])},{row[8]},{row[9]},{row[10]},{row[11]}\n"
        )
        with self.lock:
            if not self.closed:
                self.sf.write(line)
                self._count()

    def _write(self, f, lines: list[str]) -> None:
        with self.lock:
            if not self.closed:
                f.write("".join(lines))
                self._count(len(lines))

    def _write_reqs(self, ids: list[str], sent: float) -> None:
        lines = []
        for rid in ids:
            r = self.reqs.pop(rid, None)
            if r is None:
                continue
            lines.append(
                f"{rid},{r.ext},{_us(r.arrival)},{_us(r.rx)},{_us(r.pp0)},{_us(r.pp1)},{_us(r.add)},"
                f"{_us(r.add1)},{_us(r.sched)},{r.sched_step},{_us(r.out)},{r.out_step},{_us(r.launch)},{_us(r.get)},"
                f"{_us(sent)},{r.prompt},{r.cached},{r.nhash},{r.chunks}\n"
            )
        if lines:
            with self.lock:
                if not self.closed:
                    self.rf.write("".join(lines))
                    self._count(len(lines))

    def _count(self, n: int = 1) -> None:
        self.rows += n
        if self.rows >= _FLUSH_ROWS or time.monotonic() - self.last_flush > _FLUSH_S:
            self.rows = 0
            self.last_flush = time.monotonic()
            for f in (self.rf, self.sf, self.ef, self.ff):
                f.flush()

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for f in (self.rf, self.sf, self.ef, self.ff):
                try:
                    f.flush()
                    f.close()
                except Exception:  # noqa: BLE001
                    pass

def maybe_install(core: Any) -> IngressTrace | None:
    d = os.environ.get(ENV_DIR, "")
    if not d:
        return None
    return IngressTrace(core, d)
