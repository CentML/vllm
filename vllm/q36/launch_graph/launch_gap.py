# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

def reset_fast_launch_gap(device: torch.device | None = None) -> tuple[float, float, int]:

    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    device_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    n_nodes = 300
    n_reps = 50
    x = torch.zeros(256, dtype=torch.float32, device=dev)
    for _ in range(5):
        x.add_(1.0)
    torch.cuda.synchronize(dev)

    g_probe = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_probe):
        for _ in range(n_nodes):
            x.add_(1.0)

    def _measure(graph: torch.cuda.CUDAGraph) -> float:
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n_reps):
            graph.replay()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) * 1e6 / (n_reps * n_nodes)

    before_ns = _measure(g_probe)
    child_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NSYS_", "QUADD_")) and k != "CUDA_INJECTION64_PATH"
    }
    if "nsys" in child_env.get("LD_PRELOAD", "").lower():
        child_env.pop("LD_PRELOAD", None)
    cmd = [
        sys.executable,
        "-c",
        (
            "import torch; "
            f"torch.cuda.set_device({device_idx}); "
            "z = torch.zeros(1024, device='cuda'); "
            "z.add_(1.0); "
            "torch.cuda.synchronize()"
        ),
    ]
    rc = -1
    try:
        res = subprocess.run(
            cmd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        rc = res.returncode
    except Exception as exc:  # noqa: BLE001
        logger.warning("q36 launch-gap reset subprocess failed: %s", exc)

    torch.cuda.synchronize(dev)
    after_ns = _measure(g_probe)
    del g_probe, x
    torch.cuda.empty_cache()
    logger.info(
        "q36 launch-gap reset (rc=%d): before=%.1f ns/node after=%.1f ns/node (delta=%+.1f ns/node)",
        rc,
        before_ns,
        after_ns,
        after_ns - before_ns,
    )
    return before_ns, after_ns, rc

def reset_worker(worker: Any) -> tuple[float, float, int]:

    runner = getattr(worker, "model_runner", None)
    dev = getattr(runner, "device", None)
    return reset_fast_launch_gap(dev)
