# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import os
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_PARTS = ("s_hit", "s_alloc", "s_new", "s_cached", "s_after", "x_finish", "x_add", "x_upd", "x_bt", "x_gather",
          "x_kfe", "x_disp", "x_mprep", "x_pre", "x_slot", "x_gplan", "x_attn", "x_stage")
_COLS = ("t0", "sched", *_PARTS[:5], "gap_se", "exec", *_PARTS[5:], "to_fwd", "fwd", "sample", "reqs", "new",
         "pf_tokens", "dec")

class LaunchTrace:
    def __init__(self, core: Any, path: str) -> None:
        self.core = core
        self.f = open(path, "w", buffering=1 << 16)  # noqa: SIM115
        self.f.write(",".join(_COLS) + "\n")
        self.t0 = time.monotonic()
        self.cur: dict[str, float] | None = None
        self.rows = 0
        self.skipped = 0
        self.path = path
        self.prof: Any = None
        self.profs: list = []
        self.mixed_seen = 0
        self.prof_win: tuple[int, int] | None = None
        pw = os.environ.get("Q36_LAUNCH_PROFILE", "")
        if pw:
            a, b = (int(x) for x in pw.split(","))
            self.prof_win = (a, a + b)
        sched = core.scheduler
        self._wrap(sched, "schedule", None, pre=self._sched_pre, post=self._sched_post)
        kvm = getattr(sched, "kv_cache_manager", None)
        if kvm is not None:
            self._wrap(kvm, "get_computed_blocks", "s_hit")
            self._wrap(kvm, "allocate_slots", "s_alloc")
        self._wrap(sched, "_make_cached_request_data", "s_cached")
        uw = os.environ.get("Q36_UPDATE_PROFILE", "")
        if uw:
            self._wrap_update_profile(sched, *(int(x) for x in uw.split(",")))
        self._wrap(sched, "_update_after_schedule", "s_after")
        try:
            from vllm.v1.core.sched import output as so_mod

            orig = so_mod.NewRequestData.from_request
            tr = self

            def from_request(*a, **kw):
                t = time.monotonic()
                try:
                    return orig(*a, **kw)
                finally:
                    tr._add("s_new", time.monotonic() - t)

            so_mod.NewRequestData.from_request = staticmethod(from_request)
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 launch trace: NewRequestData.from_request not wrapped (%s)", e)
        ex = core.model_executor
        self._wrap(ex, "execute_model", "exec", pre=self._exec_pre, post=self._exec_post)
        self._wrap(ex, "sample_tokens", "sample")
        worker = getattr(getattr(ex, "driver_worker", None), "worker", None)
        runner = getattr(worker, "model_runner", None)
        self.runner = runner
        if runner is not None:
            import vllm.v1.worker.gpu.model_runner as mr

            for name, key in (("finish_requests", "x_finish"), ("free_states", "x_finish"), ("add_requests", "x_add"),
                              ("update_requests", "x_upd"), ("gather_batch_req_state", "x_gather")):
                self._wrap(runner, name, key)
            bt = getattr(runner, "block_tables", None)
            if bt is not None:
                self._wrap(bt, "apply_staged_writes", "x_bt")
            ms = getattr(runner, "model_state", None)
            if ms is not None:
                self._wrap(ms, "preprocess_state", "x_pre")
                self._wrap(ms, "prepare_attn", "x_attn")
            self._wrap(mr, "dispatch_cg_and_sync_dp", "x_disp")
            self._wrap(mr, "build_slot_mappings_by_layer", "x_slot")
            st = getattr(runner, "step_timing", None)
            if st is not None:
                self._wrap(st, "forward_start", None, pre=self._fwd_start)
            for modname, cls, meth, key in (
                ("vllm.q36.mixed_step.w3", "AdmissionWrites", "apply", "x_bt"),
                ("vllm.q36.mixed_step.prep", "FusedMixedPrep", "prepare", "x_mprep"),
                ("vllm.q36.mixed_graphs.gdn", "GraphGdn", "plan", "x_gplan"),
                ("vllm.q36.mixed_graphs.gdn", "GraphGdn", "stage_lean", "x_stage"),
                ("vllm.q36.mixed_graphs.gdn", "GraphGdn", "stage", "x_stage"),
            ):
                try:
                    import importlib

                    self._wrap(getattr(importlib.import_module(modname), cls), meth, key)
                except Exception as e:  # noqa: BLE001
                    logger.warning("q36 launch trace: %s.%s.%s not wrapped (%s)", modname, cls, meth, e)
            try:
                from vllm.q36.mixed_step import w3

                self._wrap(w3, "kf_submit_early", "x_kfe")
            except Exception as e:  # noqa: BLE001
                logger.warning("q36 launch trace: kf_submit_early not wrapped (%s)", e)
        atexit.register(self.close)
        logger.info("q36 launch trace -> %s (runner parts: %s)", path, "yes" if runner is not None else "no")

    def _wrap_update_profile(self, sched: Any, start: int, count: int) -> None:
        import cProfile
        import pstats

        orig = sched.update_from_output
        state = {"n": 0, "profs": []}
        tr = self

        def update_from_output(*a, **kw):
            n = state["n"]
            state["n"] = n + 1
            if not (start <= n < start + count):
                return orig(*a, **kw)
            p = cProfile.Profile()
            p.enable()
            try:
                return orig(*a, **kw)
            finally:
                p.disable()
                state["profs"].append(p)
                if len(state["profs"]) == count:
                    try:
                        st = pstats.Stats(state["profs"][0])
                        for q in state["profs"][1:]:
                            st.add(q)
                        out = tr.path.replace("launch-", "uprof-").replace(".csv", ".pstats")
                        st.dump_stats(out)
                        logger.info("q36 launch trace: profile of %d updates -> %s", count, out)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("q36 launch trace: update profile dump failed (%s)", e)
                    state["profs"] = []

        sched.update_from_output = update_from_output

    def _add(self, key: str, dt: float) -> None:
        cur = self.cur
        if cur is not None:
            cur[key] = cur.get(key, 0.0) + dt

    def _wrap(self, obj: Any, name: str, key: str | None, pre=None, post=None) -> None:
        orig = getattr(obj, name, None)
        if orig is None:
            return
        tr = self

        def w(*a, **kw):
            t = time.monotonic()
            if pre is not None:
                pre(t)
            try:
                out = orig(*a, **kw)
            finally:
                t1 = time.monotonic()
                if key is not None:
                    tr._add(key, t1 - t)
            if post is not None:
                post(t, t1, out)
            return out

        setattr(obj, name, w)

    def _sched_pre(self, t: float) -> None:
        self._flush()
        self.cur = {"_t0": t}
        pw = self.prof_win
        if pw is not None and pw[0] <= self.mixed_seen < pw[1]:
            import cProfile

            self.prof = cProfile.Profile()
            self.prof.enable()

    def _prof_stop(self, keep: bool) -> None:
        p = self.prof
        if p is None:
            return
        p.disable()
        self.prof = None
        if keep:
            self.profs.append(p)
            pw = self.prof_win
            if pw is not None and len(self.profs) >= pw[1] - pw[0]:
                self._prof_dump()

    def _prof_dump(self) -> None:
        import pstats

        try:
            st = pstats.Stats(self.profs[0])
            for p in self.profs[1:]:
                st.add(p)
            out = self.path.replace("launch-", "prof-").replace(".csv", ".pstats")
            st.dump_stats(out)
            logger.info("q36 launch trace: profile of %d mixed launches -> %s", len(self.profs), out)
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 launch trace: profile dump failed (%s)", e)
        self.profs = []
        self.prof_win = None

    def _sched_post(self, t: float, t1: float, so: Any) -> None:
        cur = self.cur
        if cur is None:
            return
        cur["sched"] = t1 - t
        cur["_s1"] = t1
        try:
            nst = so.num_scheduled_tokens
            spec = so.scheduled_spec_decode_tokens or {}
            dec = [r for r in nst if r in spec] if spec else [r for r, n in nst.items() if n == 1]
            dt = sum(nst[r] for r in dec)
            cur["reqs"] = len(nst)
            cur["new"] = len(so.scheduled_new_reqs)
            cur["pf_tokens"] = so.total_num_scheduled_tokens - dt
            cur["dec"] = len(dec)
        except Exception:  # noqa: BLE001
            cur["pf_tokens"] = 0
        mixed = 0 < cur["pf_tokens"] <= 8192
        if mixed:
            self.mixed_seen += 1
        elif self.prof is not None:
            self._prof_stop(False)

    def _exec_pre(self, t: float) -> None:
        cur = self.cur
        if cur is not None and "_s1" in cur:
            cur["gap_se"] = t - cur["_s1"]
            cur["_e0"] = t

    def _exec_post(self, t: float, t1: float, out: Any) -> None:
        cur = self.cur
        if cur is not None:
            cur["_e1"] = t1
        if self.prof is not None:
            self._prof_stop(False)

    def _fwd_start(self, t: float) -> None:
        cur = self.cur
        if cur is not None and "_f" not in cur:
            cur["_f"] = t
        if self.prof is not None:
            self._prof_stop(True)

    def _flush(self) -> None:
        cur = self.cur
        self.cur = None
        if cur is None or not cur.get("pf_tokens") or "_e1" not in cur:
            if cur is not None:
                self.skipped += 1
            return
        e0, e1, f = cur["_e0"], cur["_e1"], cur.get("_f")
        if f is not None and e0 <= f <= e1:
            cur["to_fwd"], cur["fwd"] = f - e0, e1 - f
        vals = [f"{1e6 * (cur['_t0'] - self.t0):.0f}"]
        for c in _COLS[1:]:
            if c in ("reqs", "new", "pf_tokens", "dec"):
                vals.append(str(int(cur.get(c, 0))))
            else:
                v = cur.get(c)
                vals.append("" if v is None else f"{1e6 * v:.1f}")
        self.f.write(",".join(vals) + "\n")
        self.rows += 1

    def close(self) -> None:
        try:
            self.f.flush()
            self.f.close()
        except Exception:  # noqa: BLE001
            pass

def maybe_install(core: Any) -> LaunchTrace | None:
    d = os.environ.get("Q36_LAUNCH_TRACE_DIR", "")
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "") or f"pid{os.getpid()}"
    tag = tag.replace(",", "_").replace("/", "_")
    try:
        return LaunchTrace(core, os.path.join(d, f"launch-{tag}.csv"))
    except Exception as e:  # noqa: BLE001
        logger.warning("q36 launch trace: not installed (%s)", e)
        return None
