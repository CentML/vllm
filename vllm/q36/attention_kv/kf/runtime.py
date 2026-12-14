# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from vllm.q36 import flags_attention_kv as F
from vllm.logger import init_logger

logger = init_logger(__name__)

from vllm.q36.flags_r6_prefill import R6_PREFILL_LAYER_LEAN as _R6_LL_FLAG  # noqa: E402

_R6_LAYER_LEAN = bool(_R6_LL_FLAG)

HQ, HKV, HDIM, PAGE, MAXP = 16, 2, 256, 128, 2057
PLAN_F, MRG_F = 12, 8
_RING = 4
_CAP_WORK = 32768
_CAP_MRG = 32768
_CNT_INTS = 16384

_UNIT_BMM1 = 0.0625

from vllm.q36 import flags_w3_mixed_host as _W3  # noqa: E402

PLAN_EARLY = bool(_W3.KF_EARLY)

SEARCH = "full"
LOG_EVERY = int(os.environ.get("Q36_KF_LOG_EVERY", "0"))
_TRACE = os.environ.get("Q36_KF_TRACE", "")
_POISON = os.environ.get("Q36_KF_POISON", "")

@dataclass
class KfPrefillPlan:

    variant: int
    precise_variant: int
    nwork: int
    nslot: int
    plan: torch.Tensor
    bins: torch.Tensor
    mrg: torch.Tensor
    mbin: torch.Tensor
    po: torch.Tensor
    pml: torch.Tensor
    block_tables: torch.Tensor

    query_lens: list[int]
    seq_lens: list[int]

def search_grids(kmod: Any, preset: str) -> tuple[tuple, tuple, tuple, bool]:

    if preset == "full":
        return (
            tuple(kmod._KGRID),
            tuple(kmod._BASE_WAVE_GRID),
            tuple(kmod._DENSE_WAVE_GRID),
            True,
        )
    if preset == "r2":
        return ((), tuple(kmod._BASE_WAVE_GRID), (), False)
    if preset == "r3":
        return ((), (0.25, 0.5, 1, 2, 4), (), False)
    raise ValueError(f"VLLM_KF_PREFILL_ATTN_SEARCH={preset!r}: use full, r2 or r3")

def reachable_variants(nops: int, precise: bool) -> list[int]:

    out = []
    for m in range(6):
        b = 10 * m
        out += [b + k for k in (0, 4, 5, 9)]
        out += [nops + b + k for k in (0, 4, 5, 9)]
        out += [2 * nops + b + k for k in (1, 2, 6, 7)]
        if precise:
            out += [b + 3, nops + b + 3, 2 * nops + b + 3]
    return sorted(out)

def pad_bins(starts: torch.Tensor, n: int, total: int) -> int:

    if n < total:
        starts[n:total] = starts[n - 1]
    return max(n, total)

class KfPrefillAttn:
    def __init__(self, device: torch.device, workspace: torch.Tensor):
        from vllm.q36.attention_kv.kf import kernel as kmod
        from vllm.q36.attention_kv.kf import planner

        self.k = kmod
        self.planner = planner
        self.device = device
        props = torch.cuda.get_device_properties(device)
        self.nsm = props.multi_processor_count

        from vllm.q36 import flags_mixed_step as _FM

        self.search = _FM.KF_SEARCH.get() or SEARCH
        self.grids = search_grids(kmod, self.search)

        self.min_kv = F.kf_min_kv()
        self.force_precise = False
        self.log_every = LOG_EVERY
        nb = self.nsm + 2

        half = workspace.numel() // 2
        self.pml_off = kmod.NSLOT_CAP * HDIM * kmod.MROW * 4
        need = self.pml_off + kmod.NSLOT_CAP * 2 * kmod.MROW * 4
        if half < need:
            raise RuntimeError(f"trtllm workspace half {half} B < {need} B partials")
        self.scratch = workspace[half:]
        self.cnt = torch.zeros(_CNT_INTS, dtype=torch.int32, device=device)
        self.cnt_base = int(self.cnt.data_ptr())
        self.host: list[tuple[torch.Tensor, ...]] = []
        self.dev: list[tuple[torch.Tensor, ...]] = []
        self.events: list[torch.Event | None] = [None] * _RING
        for _ in range(_RING):
            self.host.append(
                (
                    torch.empty(
                        (_CAP_WORK, PLAN_F), dtype=torch.int32, pin_memory=True
                    ),
                    torch.empty(nb, dtype=torch.int32, pin_memory=True),
                    torch.empty((_CAP_MRG, MRG_F), dtype=torch.int32, pin_memory=True),
                    torch.empty(nb, dtype=torch.int32, pin_memory=True),
                )
            )
            self.dev.append(
                tuple(torch.empty_like(t, device=device) for t in self.host[-1])
            )
        self.slot = 0

        from vllm.q36 import flags_mixed_graphs as _FMG

        self.pack_upload = bool(_FMG.MIXED_UPLOAD)
        self.pack_host: list[torch.Tensor] = []
        self.pack_dev: list[torch.Tensor] = []
        self.pack_copied: list[torch.cuda.Event | None] = [None] * _RING
        self.pack_released: list[torch.cuda.Event | None] = [None] * _RING
        self.pack_prev: int | None = None
        self.copy_stream: torch.cuda.Stream | None = None
        if self.pack_upload:
            pack_ints = _CAP_WORK * PLAN_F + _CAP_MRG * MRG_F + 2 * (nb + 4) + 16
            for _ in range(_RING):
                self.pack_host.append(torch.empty(pack_ints, dtype=torch.int32, pin_memory=True))
                self.pack_dev.append(torch.empty(pack_ints, dtype=torch.int32, device=device))
            self.copy_stream = torch.cuda.Stream(device=device)

        self._cu_streams: dict[int, Any] = {}
        self.bt_buf: torch.Tensor | None = None
        self.compiled: dict[int, Any] = {}
        self.stats = {
            "plans": 0,
            "launches": 0,

            "below_min_kv": 0,
            "fallback_short_row": 0,
            "fallback_inexact_kv": 0,
            "fallback_capacity": 0,
            "fallback_variant": 0,
        }
        self.plan_us = 0.0

        self._win_total_us: list[float] = []
        self._win_planner_us: list[float] = []

        self._amod: Any = None
        self._early: tuple[list[int], list[int], int, int] | None = None
        self._win_early_us: list[float] = []
        if PLAN_EARLY:

            self.stats.update(early_hit=0, early_miss=0, early_wait=0)

    def _partials(self, nslot: int) -> tuple[torch.Tensor, torch.Tensor]:
        mrow = self.k.MROW
        po = self.scratch[: nslot * HDIM * mrow * 4].view(torch.float32)
        pml = self.scratch[self.pml_off : self.pml_off + nslot * 2 * mrow * 4]
        return po.view(nslot, HDIM, mrow), pml.view(torch.float32).view(nslot, 2, mrow)

    def warmup(self, precise: bool, variants: list[int] | None = None) -> None:

        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        def dyn(t: torch.Tensor, d: int) -> Any:
            return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=d)

        t0 = time.perf_counter()
        self.planner.build()
        if PLAN_EARLY and self._amod is None:
            try:
                self._amod = self.planner.build_async()
                logger.info(
                    "KF prefill attention: early planner on a worker thread "
                    "(VLLM_KF_PLAN_EARLY=1)."
                )
            except Exception:
                logger.warning(
                    "KF prefill attention: early planner unavailable; plans stay "
                    "on the main thread.",
                    exc_info=True,
                )
        t1 = time.perf_counter()
        k = self.k
        dev = self.device
        fp8 = torch.float8_e4m3fn
        dq = torch.zeros(16, HQ, HDIM, dtype=fp8, device=dev)
        dkv = torch.zeros(2, HKV, PAGE, 2 * HDIM, dtype=fp8, device=dev)
        dbt = torch.zeros(1, MAXP, dtype=torch.int32, device=dev)
        do = torch.zeros(16, HQ, HDIM, dtype=torch.bfloat16, device=dev)
        plan, bins, mrg, mbin = self.dev[0]
        po, pml = self._partials(1)
        args = (
            dyn(dq, 2),
            dyn(dkv, 3),
            dyn(dbt, 1),
            dyn(do, 2),
            dyn(plan[:1], 1),
            dyn(bins, 0),
            dyn(po, 2),
            dyn(pml, 2),
            dyn(mrg[:1], 1),
            dyn(mbin, 0),
            cutlass.Int64(self.cnt_base),
            cutlass.Float32(0.0625),
            cutlass.Float32(1.0),
            cutlass.Int32(1),
            cutlass.Int32(1),
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if variants is None:
            variants = reachable_variants(k.NOPS, precise or self.force_precise)

        cache = _FormCache.open(self.nsm) if _form_cache_on() else None
        n_loaded = 0
        for v in variants:
            if v in self.compiled:
                continue
            if cache is not None:
                fn = cache.load(v)
                if fn is not None:
                    self.compiled[v] = fn
                    n_loaded += 1
                    continue
            mode = (v % k.NOPS) // 10
            grid = self.nsm if mode == 0 else (self.nsm // 2) * 2
            self.compiled[v] = cute.compile(
                k._OPS[v], *args, grid, stream, options="--enable-tvm-ffi"
            )
            if cache is not None:
                cache.store(v, self.compiled[v])
        if cache is not None:
            logger.info(
                "KF prefill attention: %d of %d forms loaded from the form cache %s",
                n_loaded,
                len(variants),
                cache.dir,
            )

        bins.zero_()
        mbin.zero_()
        for fn in self.compiled.values():
            fn(dq, dkv, dbt, do, plan[:1], bins, po, pml, mrg[:1], mbin,
               self.cnt_base, 0.0625 * k.LOG2E, 1.0, 1, 1, stream)
        torch.accelerator.synchronize()
        if not bool((self.cnt == 0).all()):
            raise RuntimeError("KF prefill attention: merge counters not reset")
        logger.info(
            "KF prefill attention: planner built in %.1fs, %d kernel forms "
            "compiled in %.1fs (search=%s, min_kv=%d).",
            t1 - t0,
            len(self.compiled),
            time.perf_counter() - t1,
            self.search,
            self.min_kv,
        )

    def plan(
        self,
        query_lens: list[int],
        seq_lens: list[int],
        block_tables: torch.Tensor,
        exact_kv: list[bool] | None,
        nsm: int = 0,
    ) -> KfPrefillPlan | None:

        early = self._take_early() if self._early is not None else None
        if not self.compiled:
            return None
        if exact_kv is None or not all(exact_kv):
            self.stats["fallback_inexact_kv"] += 1
            return None
        n_short = sum(kv < self.min_kv for kv in seq_lens)
        if n_short:
            key = "below_min_kv" if n_short == len(seq_lens) else "fallback_short_row"
            self.stats[key] += 1
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        t_start = time.perf_counter()
        i = self.slot
        ev = self.events[i]
        if ev is not None:
            ev.synchronize()
        hp, hb, hm, hmb = self.host[i]
        t0 = time.perf_counter()
        plan_nsm = self.nsm if nsm <= 0 or nsm >= self.nsm else max(2, nsm - nsm % 2)
        res = None
        if early is not None:

            res = self._early_result(early, i, query_lens, seq_lens, plan_nsm)
        if res is None:
            res = self.planner.plan_into(
                query_lens, seq_lens, plan_nsm, hp, hb, hm, hmb, *self.grids
            )
        t_planned = time.perf_counter()
        self.plan_us += (t_planned - t0) * 1e6
        nwork, nbins, nmrg, nmbin, nslot, ngrp, variant, precise_variant = res[:8]
        if nwork < 0 or nslot > self.k.NSLOT_CAP or 4 * max(ngrp, 1) + 4 > _CNT_INTS:
            self.stats["fallback_capacity"] += 1
            return None
        if (precise_variant if self.force_precise else variant) not in self.compiled:
            self.stats["fallback_variant"] += 1
            return None
        if plan_nsm < self.nsm:
            nbins = pad_bins(hb, nbins, self.nsm + 1)
            nmbin = pad_bins(hmb, nmbin, self.nsm + 1)
        bt = self._block_tables(block_tables)
        if self.pack_upload:
            dp, db, dm, dmb = self._pack_upload(i, hp, hb, hm, hmb, nwork, nbins, nmrg, nmbin)
        else:
            dp, db, dm, dmb = self.dev[i]
            dp[:nwork].copy_(hp[:nwork], non_blocking=True)
            db[:nbins].copy_(hb[:nbins], non_blocking=True)
            dm[:nmrg].copy_(hm[:nmrg], non_blocking=True)
            dmb[:nmbin].copy_(hmb[:nmbin], non_blocking=True)
            if ev is None:
                ev = self.events[i] = torch.Event()
            ev.record()
        self.slot = (i + 1) % _RING
        self.stats["plans"] += 1
        self._win_planner_us.append((t_planned - t0) * 1e6)
        self._win_total_us.append(
            (time.perf_counter() - t_start) * 1e6 + (early[4] if early else 0.0)
        )
        if self.log_every > 0 and len(self._win_total_us) >= self.log_every:
            self._log_window()
        po, pml = self._partials(nslot)
        if _TRACE:
            self._trace(query_lens, seq_lens, plan_nsm, res, hp, hb, hm, hmb, nwork, nbins, nmrg, nmbin, bt)
        return KfPrefillPlan(
            variant=variant,
            precise_variant=precise_variant,
            nwork=nwork,
            nslot=nslot,
            plan=dp[:nwork],
            bins=db[:nbins],
            mrg=dm[:nmrg],
            mbin=dmb[:nmbin],
            po=po,
            pml=pml,
            block_tables=bt,
            query_lens=query_lens,
            seq_lens=seq_lens,
        )

    def _trace(self, query_lens, seq_lens, plan_nsm, res, hp, hb, hm, hmb, nwork, nbins, nmrg, nmbin, bt) -> None:

        import hashlib
        import json

        def dg(t: torch.Tensor) -> str:
            return hashlib.sha1(t.contiguous().cpu().numpy().tobytes()).hexdigest()[:12]

        torch.cuda.synchronize()
        rec = dict(
            n=self.stats["plans"], q=list(query_lens), kv=list(seq_lens), nsm=plan_nsm, variant=int(res[6]),
            precise=int(res[7]), nwork=nwork, nslot=int(res[4]), ngrp=int(res[5]), nbins=nbins, nmrg=nmrg,
            nmbin=nmbin, plan=dg(hp[:nwork]), bins=dg(hb[:nbins]), mrg=dg(hm[:nmrg]), mbin=dg(hmb[:nmbin]),
            bt=dg(bt[:, : max(1, (max(seq_lens) + PAGE - 1) // PAGE)]), cnt_nz=int((self.cnt != 0).sum()),
            bt_ptr=int(bt.data_ptr()), bt_shape=list(bt.shape), bt_stride=list(bt.stride()),
            pages=[bt[r, : (kv + PAGE - 1) // PAGE].tolist() for r, kv in enumerate(seq_lens)] if len(seq_lens) <= 4
            else None,
        )
        with open(_TRACE, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _pack_upload(
        self, i: int, hp: torch.Tensor, hb: torch.Tensor, hm: torch.Tensor, hmb: torch.Tensor,
        nwork: int, nbins: int, nmrg: int, nmbin: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        main = torch.cuda.current_stream()
        if self.pack_prev is not None:
            rel = self.pack_released[self.pack_prev]
            if rel is None:
                rel = self.pack_released[self.pack_prev] = torch.cuda.Event()
            rel.record(main)
        self.pack_prev = i
        cp = self.pack_copied[i]
        if cp is not None:
            cp.synchronize()

        def al(n: int) -> int:
            return (n + 3) // 4 * 4

        o_p = 0
        o_b = al(o_p + nwork * PLAN_F)
        o_m = al(o_b + nbins)
        o_mb = al(o_m + nmrg * MRG_F)
        end = o_mb + nmbin
        h = self.pack_host[i]
        h[o_p : o_p + nwork * PLAN_F].copy_(hp[:nwork].reshape(-1))
        h[o_b : o_b + nbins].copy_(hb[:nbins])
        h[o_m : o_m + nmrg * MRG_F].copy_(hm[:nmrg].reshape(-1))
        h[o_mb : o_mb + nmbin].copy_(hmb[:nmbin])
        d = self.pack_dev[i]
        cs = self.copy_stream
        assert cs is not None
        with torch.cuda.stream(cs):
            rel = self.pack_released[i]
            if rel is not None:
                cs.wait_event(rel)
            d[:end].copy_(h[:end], non_blocking=True)
            if cp is None:
                cp = self.pack_copied[i] = torch.cuda.Event()
            cp.record(cs)
        main.wait_event(cp)
        return (
            d[o_p : o_p + nwork * PLAN_F].view(nwork, PLAN_F),
            d[o_b : o_b + nbins],
            d[o_m : o_m + nmrg * MRG_F].view(nmrg, MRG_F),
            d[o_mb : o_mb + nmbin],
        )

    def submit_early(
        self, query_lens: list[int], seq_lens: list[int], nsm: int = 0
    ) -> None:

        if self._amod is None:
            return
        if self._early is not None:
            self._take_early()
        if (
            not self.compiled
            or not query_lens
            or any(kv < self.min_kv for kv in seq_lens)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        i = self.slot
        ev = self.events[i]
        if ev is not None:
            ev.synchronize()
        hp, hb, hm, hmb = self.host[i]
        plan_nsm = self.nsm if nsm <= 0 or nsm >= self.nsm else max(2, nsm - nsm % 2)
        try:
            self.planner.plan_submit(
                query_lens, seq_lens, plan_nsm, hp, hb, hm, hmb, *self.grids
            )
        except Exception:
            logger.warning(
                "KF prefill attention: early planner failed; plans stay on the "
                "main thread.",
                exc_info=True,
            )
            self._amod = None
            return
        self._early = (query_lens, seq_lens, i, plan_nsm)

    def _take_early(self) -> tuple:

        assert self._early is not None
        query_lens, seq_lens, i, plan_nsm = self._early
        self._early = None
        t = time.perf_counter()
        res = self.planner.plan_wait()
        wait_us = (time.perf_counter() - t) * 1e6
        return query_lens, seq_lens, i, res, wait_us, plan_nsm

    def _early_result(
        self,
        early: tuple,
        i: int,
        query_lens: list[int],
        seq_lens: list[int],
        plan_nsm: int,
    ) -> tuple | None:

        q, kv, slot, res, _, nsm = early
        if (
            res[11]
            or slot != i
            or nsm != plan_nsm
            or q != query_lens
            or kv != seq_lens
        ):
            self.stats["early_miss"] += 1
            return None
        self.stats["early_hit"] += 1
        if res[10]:
            self.stats["early_wait"] += 1
        self._win_early_us.append(res[12])
        return res

    def _block_tables(self, bt: torch.Tensor) -> torch.Tensor:

        rows, width = bt.shape

        if width == MAXP and bt.stride() == (MAXP, 1) and bt.data_ptr() % 16 == 0:
            return bt
        buf = self.bt_buf
        if buf is None or buf.shape[0] < rows:

            buf = self.bt_buf = torch.zeros(
                max(rows, 256), MAXP, dtype=torch.int32, device=self.device
            )
        buf[:rows, :width].copy_(bt)
        return buf[:rows]

    def launch(
        self,
        plan: KfPrefillPlan,
        q: torch.Tensor,
        kv: torch.Tensor,
        out: torch.Tensor,
        bmm1_scale: float,
        bmm2_scale: float,
    ) -> bool:

        precise = self.force_precise or bmm1_scale > _UNIT_BMM1 or bmm2_scale > 1.0
        fn = self.compiled.get(plan.precise_variant if precise else plan.variant)
        if fn is None:
            return False

        if _R6_LAYER_LEAN:
            h = torch._C._cuda_getCurrentRawStream(q.device.index)
        else:
            h = torch.cuda.current_stream().cuda_stream
        stream = self._cu_streams.get(h)
        if stream is None:
            import cuda.bindings.driver as cuda

            stream = self._cu_streams[h] = cuda.CUstream(h)
        if _POISON:
            v = float("nan") if _POISON == "nan" else 0.0
            plan.po.fill_(v)
            plan.pml.fill_(v)
        fn(q, kv, plan.block_tables, out, plan.plan, plan.bins, plan.po, plan.pml,
           plan.mrg, plan.mbin, self.cnt_base, float(bmm1_scale) * self.k.LOG2E,
           float(bmm2_scale), plan.nwork, plan.nslot, stream)
        self.stats["launches"] += 1
        if self.stats["launches"] == 1:
            logger.info(
                "KF prefill attention: first launch (form %d, %d work items, "
                "precise=%s).",
                plan.precise_variant if precise else plan.variant,
                plan.nwork,
                precise,
            )
        return True

    def _log_window(self) -> None:
        def pct(xs: list[float]) -> str:
            xs = sorted(xs)
            n = len(xs)
            p50, p90 = xs[n // 2] / 1e3, xs[min(n - 1, int(0.9 * n))] / 1e3
            return f"p50 {p50:.3f} p90 {p90:.3f} max {xs[-1] / 1e3:.3f}"

        logger.info(
            "KF prefill attention stats %s (precise=%s); last %d plans, host ms per "
            "step: plan() %s, C++ planner %s",
            self.stats,
            self.force_precise,
            len(self._win_total_us),
            pct(self._win_total_us),
            pct(self._win_planner_us),
        )
        self._win_total_us.clear()
        self._win_planner_us.clear()
        if self._win_early_us:
            logger.info(
                "KF prefill attention: early planner (worker thread) host ms: %s",
                pct(self._win_early_us),
            )
            self._win_early_us.clear()

_RUNTIME: dict[int, KfPrefillAttn | None] = {}

def kf_supported_kv(kv: torch.Tensor) -> bool:

    page = HKV * PAGE * 2 * HDIM
    stride = kv.stride()
    return (
        kv.dtype == torch.float8_e4m3fn
        and kv.dim() == 4
        and tuple(kv.shape[1:]) == (HKV, PAGE, 2 * HDIM)
        and stride[1:] == (PAGE * 2 * HDIM, 2 * HDIM, 1)
        and stride[0] == page
        and stride[0] % 16 == 0
        and kv.data_ptr() % 16 == 0
    )

def _form_cache_on() -> bool:
    from vllm.q36 import flags_decode_residuals as DR

    return bool(DR.KF_FORM_CACHE)

class _FormCache:
    def __init__(self, path: str):
        self.dir = path
        self._warned = False

    @classmethod
    def open(cls, nsm: int) -> _FormCache | None:
        import hashlib
        import inspect

        try:
            import cutlass

            from vllm import envs
            from vllm.q36.attention_kv.kf import kernel as kmod

            h = hashlib.sha256()
            with open(kmod.__file__, "rb") as f:
                h.update(f.read())
            h.update(inspect.getsource(KfPrefillAttn.warmup).encode())
            cc = torch.cuda.get_device_capability()
            ver = getattr(cutlass, "__version__", "?")
            h.update(f"{ver}|{cc}|{nsm}|{HQ},{HKV},{HDIM},{PAGE},{MAXP},{PLAN_F},{MRG_F}".encode())
            path = os.path.join(envs.VLLM_CACHE_ROOT, "q36_kf_forms", h.hexdigest()[:24])
            os.makedirs(path, exist_ok=True)
            return cls(path)
        except Exception:
            logger.warning("KF form cache unavailable; compiling every form.", exc_info=True)
            return None

    def _path(self, v: int) -> str:
        return os.path.join(self.dir, f"kf_{v}.o")

    def load(self, v: int) -> Any:
        p = self._path(v)
        if not os.path.exists(p):
            return None
        try:
            import cutlass.cute as cute

            mod = cute.runtime.load_module(p, enable_tvm_ffi=True)
            return getattr(mod, f"kf_{v}")
        except Exception:
            logger.warning("KF form cache: %s did not load; compiling it.", p, exc_info=not self._warned)
            self._warned = True
            return None

    def store(self, v: int, fn: Any) -> None:
        p = self._path(v)
        tmp = f"{p}.{os.getpid()}.tmp"
        try:
            fn.export_to_c(tmp, function_name=f"kf_{v}")
            os.replace(tmp, p)
        except Exception:
            if not self._warned:
                logger.warning("KF form cache: exporting form %d failed; not cached.", v, exc_info=True)
                self._warned = True
            with contextlib.suppress(OSError):
                os.remove(tmp)

def get_runtime(device: torch.device | str) -> KfPrefillAttn | None:

    return _RUNTIME.get(torch.device(device).index or 0)

def warmup_runtime(
    device: torch.device, workspace: torch.Tensor, precise: bool
) -> bool:

    idx = torch.device(device).index or 0
    if idx in _RUNTIME:
        return _RUNTIME[idx] is not None
    try:
        rt = KfPrefillAttn(device, workspace)
        rt.warmup(precise)
        _RUNTIME[idx] = rt
    except Exception:
        logger.warning(
            "KF prefill attention unavailable; FlashInfer prefill stays in use.",
            exc_info=True,
        )
        _RUNTIME[idx] = None
    return _RUNTIME[idx] is not None
