# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import time
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

_MONITOR = {"active": False, "handle": None, "captures": 0}

def _loaded_objects() -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 6:
                    continue
                p = parts[-1]
                if p.endswith(".so") or ".so." in p:
                    if p not in seen:
                        seen.add(p)
                        out.append(p)
    except OSError:
        pass
    return out

def preload_targets() -> list[str]:

    roots: list[str] = []
    try:
        from vllm.q36 import ops_lib_dir

        roots.append(str(ops_lib_dir()))
    except Exception:  # noqa: BLE001
        pass
    for env in ("FLASHINFER_WORKSPACE_BASE", "FLASHINFER_JIT_DIR"):
        v = os.environ.get(env)
        if v:
            roots.append(v)
    roots.append(os.path.expanduser("~/.cache/flashinfer"))
    roots = [os.path.realpath(r) for r in roots if r]
    out = []
    for p in _loaded_objects():
        rp = os.path.realpath(p)
        if any(rp.startswith(r + os.sep) for r in roots):
            out.append(rp)
    return sorted(set(out))

def preload_kernels(paths: list[str] | None = None) -> dict[str, int]:

    import torch

    from vllm.q36.launch_graph import ops_loaded

    if not ops_loaded():
        logger.warning("q36 kernel preload: launch-graph q36_ops library not built; skipped")
        return {}
    t0 = time.perf_counter()
    res: dict[str, int] = {}
    for p in paths if paths is not None else preload_targets():
        try:
            n = int(torch.ops.q36_ops.graph_preload_library(p))
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 kernel preload of %s failed: %s", p, e)
            continue
        if n > 0:
            res[p] = n
    torch.cuda.synchronize()
    logger.info(
        "q36 kernel preload: %d kernels from %d libraries in %.2f s (module loading mode %s): %s",
        sum(res.values()), len(res), time.perf_counter() - t0, module_loading_mode(),
        ", ".join(f"{Path(p).name}={n}" for p, n in sorted(res.items(), key=lambda kv: -kv[1])[:12]),
    )
    return res

def module_loading_mode() -> str:
    import torch

    from vllm.q36.launch_graph import ops_loaded

    if not ops_loaded():
        return os.environ.get("CUDA_MODULE_LOADING", "LAZY?")
    m = int(torch.ops.q36_ops.graph_module_loading_mode())
    return {1: "EAGER", 2: "LAZY"}.get(m, str(m))

def activate_monitor() -> None:

    import torch

    if _MONITOR["active"]:
        return
    _MONITOR["active"] = True

    def _on_capture(graph) -> None:  # noqa: ANN001
        _MONITOR["captures"] += 1
        from vllm.q36.launch_graph import audit

        label = audit._label.get() or audit._call_site()
        logger.warning("q36 lazy-load monitor: CUDA graph captured inside a serving step (#%d): %s",
                       _MONITOR["captures"], label)

    _MONITOR["handle"] = torch.cuda.graphs.register_graph_capture_start_hook(_on_capture)

def startup(runner) -> None:  # noqa: ANN001

    from vllm.q36.flags_launch_graph import KERNEL_PRELOAD, LAZY_LOAD_MONITOR

    if KERNEL_PRELOAD:
        preload_kernels()
    if LAZY_LOAD_MONITOR:
        activate_monitor()
