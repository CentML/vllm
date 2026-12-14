# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.q36.dense_gemm import kernels as K
from vllm.q36.dense_gemm import policy as P

logger = init_logger(__name__)

LOW_MIN_M = 9
LOW_MAX_M = 32
LOW_GRID = (16, 24, 32)
REVISION = "lowb-v1"

Q36_PICKS: dict[tuple[int, int, int, int], str] = {
    (2048, 4096, 0, 32): "c7p:t256x64_c4x1_s1_i256",
    (9216, 2048, 0, 16): "c7p:t256x64_c4x1_s1_i256",
    (9216, 2048, 0, 32): "c7p:t256x64_c4x1_s1_i256",
    (1024, 2048, 32, 24): "c7p:t256x64_c2x1_s1_i256",
    (2048, 512, 32, 24): "c7p:t256x64_c4x1_s1_i256",
}

def grid_point(m: int) -> int:
    for g in LOW_GRID:
        if m <= g:
            return g
    return LOW_GRID[-1]

def band_lo(g: int) -> int:
    i = LOW_GRID.index(g)
    return LOW_MIN_M if i == 0 else LOW_GRID[i - 1] + 1

@dataclass(frozen=True)
class Skinny(K.Candidate):

    tactic: int = 0
    pdl: bool = True

    @staticmethod
    def make(tactic: int, pdl: bool) -> Skinny:
        return Skinny(name=f"sk:{tactic}", tactic=int(tactic), pdl=bool(pdl))

    def valid(self, m: int, n: int, k: int) -> bool:
        from vllm.q36.moe_gemm import ops

        return 1 <= m <= LOW_MAX_M and self.tactic in ops.mxskinny_tactics(m, n, k, torch.cuda.current_device())

    def ctas(self, m: int, n: int, k: int) -> int:
        from vllm.q36.moe_gemm import ops

        return ops.mxskinny_ctas(self.tactic, n)

    def run(self, xq, xsf, w_kn, wsf, out):
        from vllm.q36.moe_gemm import ops

        ops.mxskinny(out, xq, xsf, w_kn.t(), wsf, xq.shape[0], self.tactic, self.pdl)
        return out

def from_name(name: str, pdl: bool, pdl_skinny: bool) -> K.Candidate | None:
    if name.startswith("sk:"):
        try:
            return Skinny.make(int(name[3:]), pdl_skinny)
        except ValueError:
            return None
    c = K.from_name(name)
    if c is not None and isinstance(c, K.CuteSm107) and c.pdl != pdl:
        c = K.CuteSm107.make(c.tactic, pdl, c.cap)
    return c

class LowPolicy:

    def __init__(self, mode: int, pdl: bool, pdl_skinny: bool):
        self.mode = int(mode)
        self.pdl = bool(pdl)
        self.pdl_skinny = bool(pdl_skinny)
        self.table: dict[tuple[int, int, int, int], str] = {}
        self.chosen: dict[tuple[int, int, int, int], K.Candidate | None] = {}
        self._cands: dict[str, K.Candidate | None] = {}
        self.calls = 0
        self.q36_picks = False

    def cand(self, name: str) -> K.Candidate | None:
        c = self._cands.get(name, False)
        if c is False:
            c = from_name(name, self.pdl, self.pdl_skinny)
            self._cands[name] = c
        return c

    def select(self, n: int, k: int, cap: int, m: int, base_stock: bool) -> K.Candidate | None:

        if self.mode == 1 and not base_stock:
            return None
        key = (n, k, cap, m)
        c = self.chosen.get(key, False)
        if c is False:
            c = self._select(n, k, cap, m, base_stock)
            self.chosen[key] = c
        return c

    def _select(self, n: int, k: int, cap: int, m: int, base_stock: bool) -> K.Candidate | None:
        g = grid_point(m)
        name = self.table.get((n, k, cap, g))
        if name is not None:
            if name == "":
                return None if not base_stock else self.heuristic(n, k, cap, m)
            c = self.cand(name)
            if c is not None and c.valid(m, n, k):
                if self.mode == 1 and isinstance(c, Skinny):
                    return self.heuristic(n, k, cap, m)
                return c
        return self.heuristic(n, k, cap, m) if base_stock else None

    def heuristic(self, n: int, k: int, cap: int, m: int) -> K.Candidate | None:

        c = K.heuristic_cute(m, n, k, self.pdl)
        if c is None or not cap or c.ctas(m, n, k) <= cap:
            return c
        valid = [t for t in K.cute_candidates(self.pdl) if t.valid(m, n, k)]
        return min(valid, key=lambda t: t.ctas(m, n, k)) if valid else c

    def cache_path(self) -> str:
        import flashinfer

        root = os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        names = [c.name for c in K.cute_candidates(self.pdl)]
        h = hashlib.sha256("\n".join([flashinfer.__version__, REVISION, P.REVISION, str(LOW_GRID), str(self.mode),
                                      *names]).encode()).hexdigest()[:12]
        return os.path.join(root, "q36", f"dense_lowb_{props.name.replace(' ', '_')}_{props.multi_processor_count}sm_"
                                         f"pdl{int(self.pdl)}_m{self.mode}_{h}.json")

    def load(self) -> dict:
        try:
            with open(self.cache_path()) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def save(self, data: dict) -> None:
        path = self.cache_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=0, sort_keys=True)
        os.replace(tmp, path)

    def install(self, data: dict) -> None:
        for key, val in data.items():
            n, k, cap, g = (int(v) for v in key.split(","))
            self.table[(n, k, cap, g)] = val.get("name", "")
        if self.q36_picks:
            for key, name in Q36_PICKS.items():
                if key in self.table and self.table[key] != "" and self.table[key] != name:
                    c = self.cand(name)
                    if c is not None and c.valid(key[3], key[0], key[1]):
                        self.table[key] = name
        self.chosen.clear()

def _base(pol: LowPolicy, layer, n: int, k: int, cap: int, g: int):

    from vllm.q36.moe_gemm import dense as D

    t = D.policy().tactic(layer, g, cap)
    if t == D.STOCK:
        return pol.heuristic(n, k, cap, g), True
    return Skinny.make(t, pol.pdl_skinny), False

def tune_point(pol: LowPolicy, bufs, layer, n: int, k: int, cap: int, g: int) -> dict | None:
    base, base_stock = _base(pol, layer, n, k, cap, g)
    if pol.mode == 1 and not base_stock:
        return {"name": "", "base": base.name if base else "-", "skip": "skinny"}
    pool: list[K.Candidate] = [c for c in K.cute_candidates(pol.pdl) if c.valid(g, n, k)]
    if pol.mode == 2:
        from vllm.q36.moe_gemm import ops

        pool += [Skinny.make(t, pol.pdl_skinny) for t in ops.mxskinny_tactics(g, n, k, torch.cuda.current_device())]
    if base is not None and base.name not in {c.name for c in pool}:
        pool.append(base)
    pool = [c for c in pool if bufs.trial(c, g)]
    if not pool:
        return None
    ctas: dict[str, int] = {}
    if cap > 0:
        for c in pool:
            v = c.ctas(g, n, k)
            if v is None:
                v = K.measure_ctas(bufs.issue(c, g, 1))
            if v is not None:
                ctas[c.name] = v
        least = min(ctas.values()) if ctas else 0
        limit = max(cap, least)
        pool = [c for c in pool if c.name in ctas and ctas[c.name] <= limit]
        if base is not None and base.name not in {c.name for c in pool}:
            base = None
        if not pool:
            return None
    calls = P.calls_for(g, bufs.copies)
    us, _ = P.time_segments([bufs.issue(c, g, calls) for c in pool], 3, calls)
    order = sorted(range(len(pool)), key=lambda i: us[i])
    best_us = us[order[0]]
    r2 = [pool[i] for i in order if us[i] <= best_us * (1 + P.SURVIVOR)][:P.MAX_SURVIVORS]
    if base is not None and base.name not in {c.name for c in r2} and base.name in {c.name for c in pool}:
        r2.append(next(c for c in pool if c.name == base.name))
    lo = band_lo(g)
    lo_ok = [c for c in r2 if c.valid(lo, n, k) and bufs.trial(c, lo)]
    if lo_ok:
        r2 = lo_ok
    if len(r2) > 1:
        us2, samples = P.time_segments([bufs.issue(c, g, calls) for c in r2], 7, calls)
        lo_us, lo_samples = P.time_segments([bufs.issue(c, lo, P.calls_for(lo, bufs.copies)) for c in r2], 7,
                                            P.calls_for(lo, bufs.copies))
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
            if bi != best and (us2[bi] - us2[best] < P.MIN_GAIN_US
                               or not P.clearly_faster(samples[best], samples[bi], P.MARGIN)):
                pick, pick_us = r2[bi], us2[bi]
    if pol.mode == 1 and isinstance(pick, Skinny):
        pick = base
    name = pick.name if pick is not None else ""
    if not base_stock and base is not None and name == base.name:
        name = ""
    out = {"name": name, "pick": pick.name if pick else "-", "us": round(pick_us, 3),
           "base": base.name if base else "-", "us_base": round(base_us, 3) if base_us is not None else None,
           "r1_best": pool[order[0]].name, "r1_us": round(best_us, 3)}
    if cap > 0 and pick is not None:
        out["ctas"] = ctas.get(pick.name)
    return out

def tune(pol: LowPolicy, layers_caps, device: torch.device) -> dict:
    data = pol.load()
    shapes = {}
    for layer, cap in layers_caps:
        n, k = layer._q36_nk
        shapes.setdefault((n, k, cap), layer)
    todo = [(key, g) for key in shapes for g in LOW_GRID if f"{key[0]},{key[1]},{key[2]},{g}" not in data]
    if not todo:
        return data
    t0 = time.perf_counter()
    for (n, k, cap), layer in shapes.items():
        pts = [g for (key, g) in todo if key == (n, k, cap)]
        if not pts:
            continue
        for c in K.cute_candidates(pol.pdl):
            if c.valid(LOW_MAX_M, n, k):
                try:
                    c.prepare(device)
                except Exception as e:  # noqa: BLE001
                    logger.warning("q36 lowb: %s does not build: %s", c.name, e)
        bufs = P._Bufs(layer, n, k, LOW_MAX_M, device)
        for g in pts:
            r = tune_point(pol, bufs, layer, n, k, cap, g)
            if r is None:
                continue
            data[f"{n},{k},{cap},{g}"] = r
            logger.info("q36 lowb tune n=%d k=%d cap=%d m=%d: %s %s us | base %s %s us | r1 %s %s", n, k, cap, g,
                        r.get("pick", r["name"]), r.get("us"), r.get("base"), r.get("us_base"), r.get("r1_best"),
                        r.get("r1_us"))
        del bufs
        torch.cuda.empty_cache()
    pol.save(data)
    logger.info("q36 lowb: tuned %d points in %.1f s", len(todo), time.perf_counter() - t0)
    return data

def warm(pol: LowPolicy, layers_caps, device: torch.device) -> int:

    from vllm.q36.moe_gemm import dense as D
    from vllm.q36.moe_gemm import ops

    done, seen = 0, set()
    for layer, cap in layers_caps:
        n, k = layer._q36_nk
        if (n, k, cap) in seen:
            continue
        seen.add((n, k, cap))
        x = torch.randn(LOW_MAX_M, k, device=device).to(torch.bfloat16)
        xq, xsf = ops.act_quant(x, k)
        y = torch.empty(LOW_MAX_M, n, dtype=torch.bfloat16, device=device)
        for g in LOW_GRID:
            for m in sorted({band_lo(g), g}):
                c = pol.select(n, k, cap, m, D.policy().tactic(layer, m, cap) == D.STOCK)
                if c is None:
                    continue
                c.prepare(device)
                c.run(xq[:m], xsf[:ops.r128_sf_bytes(m, k)], layer.weight, layer.weight_scale, y[:m])
                done += 1
        del x, xq, xsf, y
    torch.cuda.synchronize()
    return done

_POL: LowPolicy | None = None

def low_policy() -> LowPolicy | None:

    global _POL
    if _POL is None:
        from vllm.q36 import flags_dense_gemm as DG
        from vllm.q36 import flags_moe_gemm as MG

        mode = int(DG.LOWB_DENSE.get())
        if mode <= 0 or not MG.DENSE_SKINNY:
            return None
        _POL = LowPolicy(mode, pdl=True, pdl_skinny=bool(MG.PDL))
        _POL.q36_picks = bool(DG.LOWB_Q36_PICKS)
    return _POL

_DONE: set = set()

def setup(layers_caps, tune_on: bool) -> None:

    pol = low_policy()
    if pol is None or not layers_caps:
        return
    layers_caps = [(lay, cap) for lay, cap in layers_caps if (*lay._q36_nk, cap) not in _DONE]
    if not layers_caps:
        return
    device = layers_caps[0][0].weight.device
    t0 = time.perf_counter()
    if tune_on:
        pol.install(tune(pol, layers_caps, device))
    else:
        pol.install(pol.load())
    n = warm(pol, layers_caps, device)
    _DONE.update((*lay._q36_nk, cap) for lay, cap in layers_caps)
    picks = {f"{n_},{k_},{c_},{g}": v for (n_, k_, c_, g), v in sorted(pol.table.items())}
    logger.info("q36 lowb dense (mode %d): %s; %d warm launches, %.1f s", pol.mode, picks, n,
                time.perf_counter() - t0)
