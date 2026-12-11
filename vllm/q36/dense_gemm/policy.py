# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import time

import torch

from vllm.logger import init_logger
from vllm.q36.dense_gemm import kernels as K

logger = init_logger(__name__)

TUNE_MS = (1, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512,
           576, 640, 704, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
MARGIN, MIN_GAIN_US, SURVIVOR, MAX_SURVIVORS, MAX_COPIES = 0.02, 0.15, 0.08, 5, 64
LARGE_MIN_M = 33
REVISION = "dense-large-v1;band-lo-round2;cap-least"

def grid(max_m: int) -> list[int]:

    g = [p for p in TUNE_MS if LARGE_MIN_M <= p < max_m]
    if max_m >= LARGE_MIN_M:
        g.append(max_m)
    return g

def clearly_faster(a: list[float], b: list[float], margin: float) -> bool:

    n = min(len(a), len(b))
    if n == 0:
        return False
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    wins = sum(1 for r in range(n) if a[r] < b[r])
    return med(a) * (1.0 + margin) < med(b) and 5 * wins >= 4 * n

class LargePolicy:

    def __init__(self, pdl: bool, side_cap: int, cutlass: bool = False):
        self.pdl = pdl
        self.cutlass = bool(cutlass)
        self.side_cap = int(side_cap)
        self.tuned: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
        self.us: dict[tuple[int, int, int, int], dict] = {}
        self.chosen: dict[tuple[int, int, int, int], K.Candidate | None] = {}
        self._cands: dict[str, K.Candidate | None] = {}
        self._loaded: str | None = None
        self.max_m = 0

    def cand(self, name: str) -> K.Candidate | None:
        c = self._cands.get(name, False)
        if c is False:
            c = K.from_name(name)
            if c is not None and isinstance(c, K.CuteSm107) and c.pdl != self.pdl:
                c = K.CuteSm107.make(c.tactic, self.pdl, c.cap)
            self._cands[name] = c
        return c

    def cap_of(self, cap: int) -> int:
        return cap if self.side_cap else 0

    def select(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:
        cap = self.cap_of(cap)
        key = (n, k, cap, m)
        c = self.chosen.get(key, False)
        if c is False:
            c = self._select(n, k, cap, m)
            self.chosen[key] = c
        return c

    def _select(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:
        v = self.tuned.get((n, k, cap))
        if v:
            for g, name in v:
                if g >= m:
                    c = self.cand(name)
                    if c is not None and c.valid(m, n, k):
                        return c
                    break
        c = self.shipped(n, k, cap, m)
        if c is not None:
            return c
        return self.heuristic(n, k, cap, m)

    def heuristic(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:

        return K.heuristic_cute(m, n, k, self.pdl, cap if self.side_cap == 2 else 0)

    def shipped(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:
        from vllm.q36.dense_gemm.shipped_vr200 import shipped_row

        row = shipped_row(n, k, cap, m)
        if row is None:
            return None
        c = self.cand(row[4])
        if c is None or (c.family == "cl" and not self.cutlass):
            return None
        return c if c.valid(m, n, k) else None

    def baseline(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:

        return self.shipped(n, k, cap, m) or self.heuristic(n, k, cap, m)

    def manifest(self) -> str:
        import flashinfer

        names = [c.name for c in K.cute_candidates(self.pdl)]
        names += [c.name for c in K.cutlass_candidates()] if self.cutlass else []
        h = hashlib.sha256("\n".join([flashinfer.__version__, REVISION, str(TUNE_MS), str(self.side_cap), *names])
                           .encode()).hexdigest()[:12]
        return h

    def cache_path(self) -> str:
        root = os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        name = props.name.replace(" ", "_")
        return os.path.join(root, "q36", f"dense_large_{name}_{props.multi_processor_count}sm_"
                                         f"pdl{int(self.pdl)}_{self.manifest()}.json")

    def load(self) -> dict:
        path = self.cache_path()
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        if self._loaded != path:
            logger.info("q36 dense-gemm: %d tuned points from %s", len(data), path)
            self._loaded = path
        return data

    def save(self, data: dict) -> None:
        path = self.cache_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=0, sort_keys=True)
        os.replace(tmp, path)

    def install_points(self, data: dict, shapes) -> None:

        for (n, k, cap) in shapes:
            pts = []
            for key, val in data.items():
                kn, kk, kc, g = (int(v) for v in key.split(","))
                if (kn, kk, kc) == (n, k, cap):
                    c = self.cand(val["name"])
                    if c is not None and c.valid(g, n, k) and (self.cutlass or c.family != "cl"):
                        pts.append((g, val["name"]))
            if pts:
                self.tuned[(n, k, cap)] = sorted(pts)
        self.chosen.clear()

    def warm(self, shapes: dict, device: torch.device) -> int:

        from vllm.q36.moe_gemm import ops

        assert ops.ensure(), "q36 dense-gemm: the moe-gemm q36_ops library (act_quant) is not built"
        done = 0
        for (n, k, cap0), (max_m, layer) in shapes.items():
            cap = self.cap_of(cap0)
            pts = grid(max_m)
            if not pts:
                continue
            x = torch.randn(max(pts), k, device=device).to(torch.bfloat16)
            xq, xsf = ops.act_quant(x, k)
            y = torch.empty(max(pts), n, dtype=torch.bfloat16, device=device)
            seen = set()
            for g in pts:
                for m in (g, max(LARGE_MIN_M, g - 1)):
                    c = self.select(n, k, cap, m)
                    if c is None or (c.name, m) in seen:
                        continue
                    seen.add((c.name, m))
                    c.prepare(device)
                    c.run(xq[:m], xsf[:ops.r128_sf_bytes(m, k)], layer.weight, layer.weight_scale, y[:m])
                    done += 1
            del x, xq, xsf, y
        torch.cuda.synchronize()
        return done

def time_segments(issue_fns, reps: int, calls: int) -> tuple[list[float], list[list[float]]]:

    nseg = len(issue_fns)
    if nseg == 0:
        return [], []
    ev = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(nseg + 1)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        for f in issue_fns:
            f()
        with torch.cuda.graph(g, stream=s):
            ev[0].record(s)
            for i, f in enumerate(issue_fns):
                f()
                ev[i + 1].record(s)
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    samples: list[list[float]] = [[] for _ in range(nseg)]
    for _ in range(reps):
        g.replay()
        torch.cuda.synchronize()
        for i in range(nseg):
            samples[i].append(ev[i].elapsed_time(ev[i + 1]) * 1000.0 / calls)
    med = [sorted(v)[len(v) // 2] for v in samples]
    del g
    return med, samples

class _Bufs:

    def __init__(self, layer, n: int, k: int, max_m: int, device):
        from vllm.q36.moe_gemm import ops

        assert ops.ensure(), "q36 dense-gemm: the moe-gemm q36_ops library (act_quant) is not built"
        l2 = int(getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) or 0)
        rotate = max(512 << 20, 4 * l2)
        self.copies = max(1, min(MAX_COPIES, -(-rotate // (n * k))))
        w_nk = layer.weight.t()
        self.w = [w_nk.clone().t() for _ in range(self.copies)]
        self.wsf = [layer.weight_scale.clone() for _ in range(self.copies)]
        x = (torch.randn(max_m, k, device=device) * 0.5).to(torch.bfloat16)
        self.xq, self.xsf = ops.act_quant(x, k)
        del x
        self.y = torch.empty(max_m, n, dtype=torch.bfloat16, device=device)
        self.k = k

    def issue(self, c: K.Candidate, m: int, calls: int):
        from vllm.q36.moe_gemm import ops

        xq, xsf, y = self.xq[:m], self.xsf[:ops.r128_sf_bytes(m, self.k)], self.y[:m]
        copies = self.copies

        def fn():
            for j in range(calls):
                i = j % copies
                c.run(xq, xsf, self.w[i], self.wsf[i], y)
        return fn

    def trial(self, c: K.Candidate, m: int) -> bool:
        try:
            self.issue(c, m, 1)()
            torch.cuda.synchronize()
            return True
        except Exception as e:  # noqa: BLE001 - a candidate the kernel refuses for this shape
            logger.debug("q36 dense-gemm: %s refused m=%d: %s", c.name, m, e)
            return False

def calls_for(m: int, copies: int) -> int:
    return max(copies, 8) if m <= 2048 else min(copies, 4)

def tune_point(policy: LargePolicy, bufs: _Bufs, n: int, k: int, cap: int, m: int, m_lo: int,
               cands: list[K.Candidate]) -> dict | None:

    base = policy.baseline(n, k, cap, m)
    pool = list(cands)
    if base is not None and base.name not in {c.name for c in pool}:
        pool.append(base)
    pool = [c for c in pool if c.valid(m, n, k) and bufs.trial(c, m)]
    if not pool:
        return None
    ctas: dict[str, int] = {}
    if cap > 0:
        for c in pool:
            v = c.ctas(m, n, k)
            if v is None:
                v = K.measure_ctas(bufs.issue(c, m, 1))
            if v is not None:
                ctas[c.name] = v
        least = min(ctas.values()) if ctas else 0
        limit = max(cap, least)
        pool = [c for c in pool if c.name in ctas and ctas[c.name] <= limit]
        if base is not None and base.name not in {c.name for c in pool}:
            base = None
        if not pool:
            return None
    calls = calls_for(m, bufs.copies)
    us, _ = time_segments([bufs.issue(c, m, calls) for c in pool], 3, calls)
    order = sorted(range(len(pool)), key=lambda i: us[i])
    best_us = us[order[0]]
    r2 = [pool[i] for i in order if us[i] <= best_us * (1 + SURVIVOR)][:MAX_SURVIVORS]
    if base is not None and base.name not in {c.name for c in r2} and base.name in {c.name for c in pool}:
        r2.append(next(c for c in pool if c.name == base.name))
    lo = max(LARGE_MIN_M, min(m_lo, m))
    if lo < m:
        lo_ok = [c for c in r2 if c.valid(lo, n, k) and bufs.trial(c, lo)]
        if lo_ok:
            r2 = lo_ok
    if len(r2) > 1:
        us2, samples = time_segments([bufs.issue(c, m, calls) for c in r2], 7, calls)
        if lo < m:
            lo_us, lo_samples = time_segments([bufs.issue(c, lo, calls_for(lo, bufs.copies)) for c in r2], 7,
                                              calls_for(lo, bufs.copies))
            us2 = [0.5 * (a + b) for a, b in zip(us2, lo_us)]
            samples = [[a + b for a, b in zip(s, ls)] for s, ls in zip(samples, lo_samples)]
    else:
        us2 = [us[pool.index(r2[0])]]
        samples = [[us2[0]]]
    best = min(range(len(r2)), key=lambda i: us2[i])
    pick, pick_us = r2[best], us2[best]
    base_us = None
    if base is not None:
        bi = next((i for i, c in enumerate(r2) if c.name == base.name), None)
        if bi is not None:
            base_us = us2[bi]
            if bi != best and (us2[bi] - us2[best] < MIN_GAIN_US
                               or not clearly_faster(samples[best], samples[bi], MARGIN)):
                pick, pick_us = r2[bi], us2[bi]
    out = {"name": pick.name, "us": round(pick_us, 3), "base": base.name if base else "-",
           "us_base": round(base_us, 3) if base_us is not None else None,
           "r1_best": pool[order[0]].name, "r1_us": round(best_us, 3)}
    if cap > 0:
        out["ctas"] = ctas.get(pick.name)
    return out

def tune(policy: LargePolicy, shapes: dict, device: torch.device, log: bool = True) -> dict:

    data = policy.load()
    todo = [(key, g) for key, (max_m, _) in shapes.items() for g in grid(max_m)
            if f"{key[0]},{key[1]},{key[2]},{g}" not in data]
    if not todo:
        return data
    t0 = time.perf_counter()
    for (n, k, cap), (max_m, layer) in shapes.items():
        pts = [g for (key, g) in todo if key == (n, k, cap)]
        if not pts:
            continue
        cands: list[K.Candidate] = list(K.cute_candidates(policy.pdl))
        if policy.cutlass:
            cands += K.cutlass_candidates()
        if cap > 0 and policy.side_cap == 2:
            cands += [c for c in K.cute_candidates(policy.pdl, cap) if c.cluster_size <= cap]
        for c in cands:
            if c.valid(max_m, n, k):
                try:
                    c.prepare(device)
                except Exception as e:  # noqa: BLE001
                    logger.warning("q36 dense-gemm: %s does not build: %s", c.name, e)
        cands = [c for c in cands if not isinstance(c, K.CuteSm107) or c.valid(max_m, n, k)]
        bufs = _Bufs(layer, n, k, max(pts), device)
        prev = {g: p for p, g in zip([LARGE_MIN_M - 1] + grid(max_m)[:-1], grid(max_m))}
        for g in pts:
            r = tune_point(policy, bufs, n, k, cap, g, prev[g] + 1, cands)
            if r is None:
                continue
            data[f"{n},{k},{cap},{g}"] = r
            if log:
                logger.info("q36 dense-gemm tune n=%d k=%d cap=%d m=%d: %.2f us %s | baseline %s us %s | r1 %s %.2f",
                            n, k, cap, g, r["us"], r["name"], r["us_base"], r["base"], r["r1_best"], r["r1_us"])
        del bufs
        torch.cuda.empty_cache()
    policy.save(data)
    logger.info("q36 dense-gemm: tuned %d points in %.1f s", len(todo), time.perf_counter() - t0)
    return data
