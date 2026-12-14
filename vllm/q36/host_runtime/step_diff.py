# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import json
import os
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LIMIT = int(os.environ.get("Q36_R5_STEP_DIFF_LIMIT_MB", "64")) << 20
_ACTIVE: StepDiff | None = None

def get(ws: Any) -> StepDiff | None:
    global _ACTIVE
    from vllm.q36.flags_r5_steady import STEP_DIFF, STEP_DIFF_STEPS

    path = STEP_DIFF.get()
    if not path:
        return None
    if _ACTIVE is None:
        _ACTIVE = StepDiff(ws, path, int(STEP_DIFF_STEPS.get() or 0) or 400)
    return _ACTIVE

class _Item:
    __slots__ = ("name", "dev", "u8", "shadow", "nbytes", "dtype", "shape")

    def __init__(self, name: str, t: torch.Tensor):
        st = t.untyped_storage()
        self.name = name
        self.nbytes = st.nbytes()
        self.dtype = t.dtype
        self.shape = tuple(t.shape)
        if t.is_cuda:
            self.dev = "cuda"
            self.u8 = torch.empty(0, dtype=torch.uint8, device=t.device).set_(st, 0, (self.nbytes,), (1,))
            self.shadow = torch.empty_like(self.u8)
        else:
            self.dev = "host"
            self.u8 = torch.empty(0, dtype=torch.uint8).set_(st, 0, (self.nbytes,), (1,))
            self.shadow = np.empty(self.nbytes, dtype=np.uint8)

def _named_storages(root: Any, max_depth: int = 10) -> dict[int, tuple[str, torch.Tensor]]:
    names: dict[int, tuple[str, torch.Tensor]] = {}
    seen: set[int] = set()
    stack: list[tuple[Any, str, int]] = [(root, "runner", 0)]
    while stack:
        obj, path, depth = stack.pop()
        if obj is None or depth > max_depth:
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(obj, torch.Tensor):
            if isinstance(obj, torch.nn.Parameter):
                continue
            try:
                ptr = obj.untyped_storage().data_ptr()
            except Exception:  # noqa: BLE001 -- fake / meta tensors
                continue
            if ptr and (ptr not in names or len(path) < len(names[ptr][0])):
                names[ptr] = (path, obj)
            continue
        if isinstance(obj, (np.ndarray, str, bytes, int, float, bool, type, torch.dtype, torch.device)):
            continue
        if isinstance(obj, dict):
            for k, v in list(obj.items())[:4096]:
                if k == "_parameters":
                    continue
                stack.append((v, f"{path}[{str(k)[:40]}]", depth + 1))
            continue
        if isinstance(obj, (list, tuple, set, frozenset)):
            for i, v in enumerate(list(obj)[:4096]):
                stack.append((v, f"{path}[{i}]", depth + 1))
            continue
        d = getattr(obj, "__dict__", None)
        if isinstance(d, dict):
            for k, v in list(d.items()):
                if k == "_parameters":
                    continue
                stack.append((v, f"{path}.{k}", depth + 1))
        for k in getattr(type(obj), "__slots__", ()) or ():
            try:
                stack.append((getattr(obj, k), f"{path}.{k}", depth + 1))
            except Exception:  # noqa: BLE001
                pass
    return names

class StepDiff:
    def __init__(self, ws: Any, path: str, max_steps: int):
        self.ws = ws
        self.path = path
        self.max_steps = max_steps
        self.items: list[_Item] | None = None
        self.pre_ok = False
        self.pre_sel = -1
        self.prev_idx: Any = None
        self.compared = 0
        self.checked = 0
        self.check_bad = 0
        self.total_bytes = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.fh = open(path, "a")  # noqa: SIM115
        logger.warning("q36 r5 step diff on: %s (<= %d replays, storages <= %d MB)", path, max_steps, _LIMIT >> 20)

    def invalidate(self) -> None:

        self.items = None
        self.pre_ok = False

    def _build(self) -> None:
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        params: set[int] = set()
        tensors: list[torch.Tensor] = []
        for o in gc.get_objects():
            if isinstance(o, torch.Tensor):
                if isinstance(o, torch.nn.Parameter):
                    try:
                        params.add(o.untyped_storage().data_ptr())
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    tensors.append(o)
        names = _named_storages(self.ws.runner)
        by_ptr: dict[int, tuple[str, torch.Tensor]] = {}
        for ptr, (name, t) in names.items():
            by_ptr[ptr] = (name, t)
        for t in tensors:
            try:
                if t.is_meta:
                    continue
                st = t.untyped_storage()
                ptr = st.data_ptr()
            except Exception:  # noqa: BLE001
                continue
            if not ptr or ptr in by_ptr:
                continue
            by_ptr[ptr] = (f"gc:{t.dtype}:{tuple(t.shape)}", t)
        items: list[_Item] = []
        total = 0
        for ptr, (name, t) in by_ptr.items():
            if ptr in params:
                continue
            try:
                st = t.untyped_storage()
                nb = st.nbytes()
                if nb == 0 or nb > _LIMIT:
                    continue
                if not t.is_cuda and not (t.device.type == "cpu" and t.is_pinned()):
                    continue
                items.append(_Item(name, t))
                total += nb
            except Exception:  # noqa: BLE001
                continue
        self.items = items
        self.total_bytes = total

        self.host_written = {id(i) for i in items if i.dev == "host" or self._is_uva(i.u8)}
        self._write({"event": "build", "storages": len(items), "bytes": total, "params_excluded": len(params),
                     "named": sum(1 for i in items if not i.name.startswith("gc:")),
                     "s": round(time.perf_counter() - t0, 2)})
        logger.warning("q36 r5 step diff: %d storages, %.1f MB (built in %.1f s)", len(items), total / 2**20,
                       time.perf_counter() - t0)

    _uva_ptrs: set[int] | None = None

    def _is_uva(self, t: torch.Tensor) -> bool:
        if self._uva_ptrs is None:
            ptrs: set[int] = set()
            try:
                from vllm.q36.launch_graph.whole_step import _UvaTracker

                for ut in _UvaTracker(self.ws.runner).tensors:
                    for v in (getattr(ut, "gpu", None), getattr(ut, "cpu", None)):
                        if isinstance(v, torch.Tensor):
                            ptrs.add(v.untyped_storage().data_ptr())
                    for b in getattr(ut.pool, "_uva_bufs", []):
                        for v in (b.uva() if hasattr(b, "uva") else None, getattr(b, "cpu", None)):
                            if isinstance(v, torch.Tensor):
                                ptrs.add(v.untyped_storage().data_ptr())
            except Exception as e:  # noqa: BLE001
                logger.warning("q36 r5 step diff: UVA walk failed: %s", e)
            self._uva_ptrs = ptrs
        return t.untyped_storage().data_ptr() in self._uva_ptrs

    def _write(self, rec: dict) -> None:
        self.fh.write(json.dumps(rec) + "\n")
        self.fh.flush()

    def after_replay(self, idx_np: Any) -> None:

        if self.compared >= self.max_steps:
            return
        if self.items is None:
            self._build()
        assert self.items is not None
        torch.cuda.synchronize()
        cuda = [i for i in self.items if i.dev == "cuda"]
        try:
            torch._foreach_copy_([i.shadow for i in cuda], [i.u8 for i in cuda])
        except Exception:  # noqa: BLE001
            for i in cuda:
                i.shadow.copy_(i.u8)
        for i in self.items:
            if i.dev == "host":
                np.copyto(i.shadow, i.u8.numpy())
        torch.cuda.synchronize()
        self.pre_ok = True
        self.pre_sel = int(self.ws.counts["selections"])
        self.prev_idx = None if idx_np is None else np.array(idx_np, copy=True)

    def snapshot_pre(self, idx_np: Any) -> None:

        self.after_replay(idx_np)
        self.next_tag = "v2-pre"

    next_tag = ""

    def before_replay(self, idx_np: Any, num_reqs: int, label: str, tag: str = "stock",
                      check: Any = None) -> list[str] | None:

        if self.next_tag:
            tag, self.next_tag = self.next_tag, ""
        if not self.pre_ok or self.items is None or self.compared >= self.max_steps:
            return None
        self.pre_ok = False
        consecutive = int(self.ws.counts["selections"]) == self.pre_sel + 1
        torch.cuda.synchronize()
        cuda = [i for i in self.items if i.dev == "cuda"]
        flags = torch.stack([torch.ne(i.shadow, i.u8).any() for i in cuda]).cpu().tolist() if cuda else []
        changed: list[_Item] = [i for i, f in zip(cuda, flags) if f]
        for i in self.items:
            if i.dev == "host" and not np.array_equal(i.shadow, i.u8.numpy()):
                changed.append(i)
        recs = []
        for i in changed:
            recs.append(self._detail(i))
        same = (
            self.prev_idx is not None
            and idx_np is not None
            and len(self.prev_idx) == len(idx_np)
            and bool(np.array_equal(self.prev_idx, idx_np))
        )
        self.compared += 1
        self._write({"event": "step", "i": self.compared, "tag": tag, "B": int(num_reqs), "key": label,
                     "consecutive": consecutive, "same_batch": same, "changed": recs})
        if check is not None:
            self._check_tag = tag
            self._check(check, changed, num_reqs, label)
        return [r["name"] for r in recs]

    def _check(self, launch: Any, changed: list[_Item], num_reqs: int, label: str) -> None:

        stock = {}
        common = getattr(self, "host_written", set())
        for i in changed:
            keep = id(i) in common
            if i.dev == "cuda":
                stock[id(i)] = i.u8.clone()
                if not keep:
                    i.u8.copy_(i.shadow)
            else:
                stock[id(i)] = i.u8.numpy().copy()
                if not keep:
                    i.u8.numpy()[:] = i.shadow
        torch.cuda.synchronize()
        launch()
        torch.cuda.synchronize()
        bad = []
        cuda = [i for i in self.items if i.dev == "cuda"]
        refs = [stock.get(id(i), i.shadow) for i in cuda]
        flags = torch.stack([torch.ne(r, i.u8).any() for r, i in zip(refs, cuda)]).cpu().tolist() if cuda else []
        for i, r, f in zip(cuda, refs, flags):
            if f:
                pos = torch.nonzero(torch.ne(r, i.u8)).flatten()[:8].cpu().tolist()
                bad.append({"name": i.name, "nbytes": i.nbytes, "ndiff_bytes": int(torch.ne(r, i.u8).sum()),
                            "first_bytes": pos, "stock": r[pos].cpu().tolist(), "kernel": i.u8[pos].cpu().tolist()})
                i.u8.copy_(r)
        for i in self.items:
            if i.dev == "host":
                r = stock.get(id(i), i.shadow)
                if not np.array_equal(r, i.u8.numpy()):
                    bad.append({"name": i.name, "nbytes": i.nbytes, "host": True})
                    i.u8.numpy()[:] = r
        torch.cuda.synchronize()
        self.checked += 1
        self.check_bad += bool(bad)
        self._write({"event": "check", "i": self.compared, "B": int(num_reqs), "key": label,
                     "tag": getattr(self, "_check_tag", "stock"), "changed_by_stock": len(changed), "mismatch": bad})

    @staticmethod
    def _detail(i: _Item) -> dict:
        if i.dev == "cuda":
            old = i.shadow
            new = i.u8
            pos = torch.nonzero(torch.ne(old, new)).flatten()
            nd = int(pos.numel())
            pos = pos[:4096].cpu().numpy()
            old_np = old.cpu().numpy()
            new_np = new.cpu().numpy()
        else:
            old_np = i.shadow
            new_np = i.u8.numpy().copy()
            p = np.nonzero(old_np != new_np)[0]
            nd = int(p.size)
            pos = p[:4096]
        item = torch.empty((), dtype=i.dtype).element_size()
        rec: dict[str, Any] = {"name": i.name, "dev": i.dev, "nbytes": i.nbytes, "dtype": str(i.dtype),
                               "shape": list(i.shape), "ndiff_bytes": nd}
        if i.nbytes % item == 0 and i.dtype not in (torch.bfloat16, torch.float16) and item <= 8:
            np_dt = {1: np.uint8, 2: np.int16, 4: np.int32, 8: np.int64}[item]
            if i.dtype in (torch.float32,):
                np_dt = np.float32
            elif i.dtype in (torch.float64,):
                np_dt = np.float64
            elif i.dtype == torch.bool:
                np_dt = np.uint8
            o = old_np.view(np_dt)
            n = new_np.view(np_dt)
            els = sorted({int(p) // item for p in pos})
            rec["ndiff_el_seen"] = len(els)
            rec["first"] = [[e, o[e].item(), n[e].item()] for e in els[:8]]
            rec["el_range"] = [els[0], els[-1]] if els else []
        return rec
