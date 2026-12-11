# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import time

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_moe_large as FL
from vllm.q36.flags_moe_gemm import MOE_TUNE

logger = init_logger(__name__)

GRID = (1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416,
        448, 480, 512, 576, 640, 704, 768)

LARGE_GRID = (832, 896, 960, 1024, 1152, 1280, 1408, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
FUSED_MAX_T = 768
TILES = (8, 16, 32, 64, 128, 256)
KSKEW_EXPERT, KSKEW_SEQ, SEQ_ROWS = 0.5, 0.5, 6
MARGIN = 0.005
KEEP_TILES, FINALISTS = 2, 3

_TABLE: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
_BASE: dict[tuple[str, int], list[tuple[int, int, int]]] = {}

_SHIPPED_DIR = os.path.join(os.path.dirname(__file__), "tables")

def grid(max_t: int) -> list[int]:

    g = [x for x in GRID if x <= max_t]
    if max_t > FUSED_MAX_T:
        g += [x for x in LARGE_GRID if x < max_t] + [max_t]
    return g

def _name() -> str:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"moe_tactics_{props.name.replace(' ', '_')}_{props.multi_processor_count}sm_v2.json"

def _path() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))
    return os.path.join(root, "q36", _name())

def _read(path: str) -> dict:

    try:
        with open(path) as f:
            return {(k.split(",")[0], int(k.split(",")[1])): [tuple(r) for r in rows if r[1] in TILES]
                    for k, rows in json.load(f).items()}
    except (OSError, ValueError):
        return {}

def _load() -> None:
    if _TABLE or not (MOE_TUNE or FL.MOE_SHIPPED):
        return
    if MOE_TUNE:
        _TABLE.update(_read(_path()))
    if FL.MOE_SHIPPED:

        for key, rows in _read(os.path.join(_SHIPPED_DIR, _name())).items():
            have = {r[0] for r in _TABLE.get(key, [])}
            _TABLE[key] = sorted(_TABLE.get(key, []) + [r for r in rows if r[0] not in have])

def moe_tactic(quant: str, t: int, entries: int) -> tuple[int, int] | None:

    _load()
    rows = _TABLE.get((quant, entries)) if (MOE_TUNE or FL.MOE_SHIPPED) else None
    if t > FUSED_MAX_T:
        rows = [r for r in rows or () if r[0] > FUSED_MAX_T]
        if not rows or t > max(r[0] for r in rows):
            rows = _BASE.get((quant, entries))
            if not rows or t > max(r[0] for r in rows):
                return None
    if not rows:
        return None
    best = min(rows, key=lambda r: (abs(r[0] - t), r[0]))
    return best[1], best[2]

def skewed_logits(t: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    lg = torch.randn(t, 256, generator=g, device=device)
    lg += KSKEW_EXPERT * torch.randn(256, generator=g, device=device)
    seq = torch.arange(t, device=device) // SEQ_ROWS
    lg += KSKEW_SEQ * torch.randn(int(seq[-1]) + 1, 256, generator=g, device=device)[seq]
    return lg.to(torch.bfloat16)

def tune(q36moe, fold: bool) -> None:

    w = q36moe.fold_weights if fold else q36moe.weights
    if w is None:
        return
    kk = 8 + (1 if fold else 0)
    key = (w.quant, kk)
    _load()
    pts = [g for g in grid(q36moe.max_t) if not fold or g <= q36moe.fold_max_t]
    have = {r[0] for r in _TABLE.get(key, [])}
    todo = [g for g in pts if g not in have]
    if not todo:
        return
    rows, n_timed, t0 = _search_rows(w, kk, fold, todo)
    _TABLE[key] = sorted(_TABLE.get(key, []) + rows)
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        pass
    data[f"{key[0]},{key[1]}"] = _TABLE[key]
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    logger.info("q36 MoE tune %s: %d grid points, %d tactics timed in %.1f s: %s", key, len(rows), n_timed,
                time.perf_counter() - t0, rows)

def _search_rows(w, kk: int, fold: bool, points) -> tuple[list, int, float]:
    from vllm.q36.moe_gemm import routing

    dev = w.w13.device
    rows = []
    t0 = time.perf_counter()
    n_timed = 0
    for gt in points:
        x = torch.randn(gt, 2048, device=dev).to(torch.bfloat16) * 0.5
        lg = skewed_logits(gt, 3600 + gt, dev)
        heur = routing.heuristic_tile(gt, kk, w.num_experts)
        point = _TunePoint(w, kk, fold, gt, x, lg, dev)
        best = point.search(heur, explicit=gt > FUSED_MAX_T)
        n_timed += len(point.us)
        rows.append((gt, best[0], best[1]))
        del point
    return rows, n_timed, t0

def baseline_large(q36moe) -> None:

    from vllm.q36.moe_gemm import routing

    w = q36moe.weights
    key = (w.quant, 8)
    if key in _BASE or q36moe.max_t <= FUSED_MAX_T:
        return
    rows = []
    for gt in [g for g in grid(q36moe.max_t) if g > FUSED_MAX_T]:
        heur = routing.heuristic_tile(gt, 8, w.num_experts)
        x = torch.zeros(gt, 2048, device=w.w13.device, dtype=torch.bfloat16)
        point = _TunePoint(w, 8, False, gt, x, skewed_logits(gt, 3600 + gt, w.w13.device), w.w13.device)
        sp = point.space(heur)
        cfg = int(sp.anchor(heur).tactic[1]) if sp is not None and heur in sp.tiles else -1
        rows.append((gt, heur, cfg))
        del point
    _BASE[key] = rows
    logger.info("q36 MoE large-T baseline rows %s: %s", key, rows)

class _TunePoint:

    def __init__(self, w, kk: int, fold: bool, t: int, x, logits, dev):
        self.w, self.kk, self.fold, self.t, self.x, self.logits, self.dev = w, kk, fold, t, x, logits, dev
        self.rbs: dict[int, object] = {}
        self.us: dict[tuple[int, int], float] = {}

    def rb(self, tile: int):
        from vllm.q36.moe_gemm import routing

        rb = self.rbs.get(tile)
        if rb is None:
            share = next(iter(self.rbs.values()), None)
            rb = routing.RouteBuffers.allocate(max(self.t, 32), 8, tile, self.fold, self.dev, share=share)
            self.rbs[tile] = rb

        routing.route_logits(rb, self.logits, self.x, 8, tile, self.fold)
        return rb

    def space(self, tile: int):

        from vllm.q36.moe_gemm import experts as ex

        try:
            b = ex.Body(self.w, self.kk, tile, -1, self.rb(tile).t, pdl=False)
            return b.runner.get_factorized_tactic_space(b._inputs(self.rb(tile), self.t))
        except Exception as e:  # noqa: BLE001
            logger.warning_once("q36 MoE tune: no factorized tactic space (%s); heuristic tactics", e)
            return None

    def time(self, tile: int, cfg: int, reps: int = 3, fresh: bool = False) -> float:
        from vllm.q36.moe_gemm import experts as ex

        key = (tile, cfg)
        if not fresh and key in self.us:
            return self.us[key]
        try:
            rb = self.rb(tile)
            body = ex.Body(self.w, self.kk, tile, cfg, rb.t, pdl=False)
            body.prepare(rb)
            us = _time(lambda: body.run(rb, self.t, self.w), reps=reps)
        except Exception:  # noqa: BLE001 - a config the shape does not take
            us = float("inf")
        if not fresh:
            self.us[key] = us
        return us

    def search(self, heur: int, explicit: bool = False) -> tuple[int, int]:

        cfg = lambda tac: int(tac.tactic[1])  # noqa: E731
        base = (heur, -1)
        sp = None
        if explicit:
            sp = self.space(heur)
            if sp is not None and heur in sp.tiles:
                base = (heur, cfg(sp.anchor(heur)))
        if self.time(*base) == float("inf"):
            return base
        sp = sp or self.space(heur)
        if sp is None:
            return base

        tiles = [t for t in sp.tiles if heur // 2 <= t <= 4 * heur and t in TILES]

        tile_us = {t: self.time(t, cfg(sp.anchor(t))) for t in tiles}
        kept = sorted((t for t in tiles if tile_us[t] < float("inf")), key=lambda t: tile_us[t])[:KEEP_TILES]

        for t in kept:
            cur = sp.anchor(t)
            cur = min(sp.fc1_sweep(t, cur.fc2), key=lambda c: (self.time(t, cfg(c)), cfg(c)))
            min(sp.fc2_sweep(t, cur.fc1), key=lambda c: (self.time(t, cfg(c)), cfg(c)))

        timed = sorted((us, k) for k, us in self.us.items() if us < float("inf"))
        fin = [k for _, k in timed[:FINALISTS]]
        if base not in fin:
            fin.append(base)
        final = {k: self.time(*k, reps=7, fresh=True) for k in fin}
        best = min(fin, key=lambda k: (final[k], k))
        if best != base and not final[best] < final[base] * (1 - MARGIN):
            best = base
        return best

def _time(fn, iters: int = 20, reps: int = 3) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(iters):
                fn()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(reps):
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        best = min(best, a.elapsed_time(b) * 1000 / iters)
    return best
