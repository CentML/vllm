# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from typing import Any

from vllm.logger import init_logger
from vllm.q36.flags_kv_capacity import (
    HOST_KV_CONNECTOR,
    HOST_KV_GIB,
    HOST_KV_PREFETCH,
    HOST_KV_PROMOTE,
    HOST_KV_STOCK_STEPS,
    HOST_KV_SYNC_INIT,
)

logger = init_logger(__name__)

Q36_HOST_TIER_MAX_GIB = 192.0
Q36_HOST_TIER_FALLBACK_GIB = 64.0

def q36_default_gib(meminfo: str | None = None, num_gpus: int | None = None) -> float:

    if meminfo is None:
        try:
            with open("/proc/meminfo") as f:
                meminfo = f.read()
        except OSError:
            meminfo = ""
    avail_kib = None
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            try:
                avail_kib = float(line.split(":", 1)[1].strip().removesuffix("kB").strip())
            except ValueError:
                avail_kib = None
            break
    if num_gpus is None:
        try:
            num_gpus = max(1, len(os.listdir("/proc/driver/nvidia/gpus")))
        except OSError:
            num_gpus = 1
    if avail_kib is None:
        return Q36_HOST_TIER_FALLBACK_GIB
    return float(min(Q36_HOST_TIER_MAX_GIB, math.floor(avail_kib / (1 << 20) * 0.5 / num_gpus)))

def resolve_gib(value: float | str | None = None) -> float:

    v = HOST_KV_GIB.get() if value is None else value
    if v == "auto":
        return q36_default_gib()
    return float(v or 0.0)

def host_tier_inflight_loads(max_num_inflight_kv_loads: int | None, kv_transfer_config: Any) -> int | None:

    n = int(HOST_KV_PREFETCH.get() or 0)
    if (n <= 0 or max_num_inflight_kv_loads is not None or not HOST_KV_PROMOTE or kv_transfer_config is None
            or kv_transfer_config.kv_connector != "Q36HostTierConnector"):
        return max_num_inflight_kv_loads
    logger.info("q36 host KV tier: waiting requests copy their host blocks while the running batch is full "
                "(--max-num-inflight-kv-loads %d)", n)
    return n

def host_tier_transfer_config(kv_transfer_config: Any, kv_offloading_size: float | None) -> Any:

    gib = resolve_gib()
    if gib <= 0:
        return None
    if kv_transfer_config is not None and getattr(kv_transfer_config, "kv_connector_extra_config", {}).get(
        "q36_host_tier"
    ):
        return None
    if kv_transfer_config is not None or kv_offloading_size is not None:
        logger.warning(
            "VLLM_Q36_HOST_KV_GIB=%s ignored: the command line sets --kv-transfer-config or --kv-offloading-size",
            HOST_KV_GIB.get(),
        )
        return None
    from vllm.q36.flags_attention_kv import K8V4

    if K8V4.get() == "dual":

        logger.warning("VLLM_Q36_HOST_KV_GIB=%s ignored: VLLM_Q36_ATTN_K8V4=dual keeps FP4-V outside the KV blocks a "
                       "connector moves; host tier off", HOST_KV_GIB.get())
        return None
    from vllm.config import KVTransferConfig

    kind = HOST_KV_CONNECTOR.get()
    extra: dict[str, Any] = {"cpu_bytes_to_use": int(gib * (1 << 30)), "q36_host_tier": True}
    from vllm.q36.flags_gdn_ckpt import CKPT_STORE, CKPT_STORE_HOST_FRACTION

    if CKPT_STORE and kind == "simple-lazy":

        frac = float(CKPT_STORE_HOST_FRACTION.get())
        extra["cpu_bytes_to_use"] = int(gib * (1.0 - frac) * (1 << 30))
        logger.info("q36 host KV tier: %.1f GiB for KV blocks, %.1f GiB for GDN checkpoint records", gib * (1 - frac),
                    gib * frac)
    if kind == "offloading":
        connector = "OffloadingConnector"
        if not HOST_KV_SYNC_INIT:
            extra["async_init"] = True
    else:

        connector = "Q36HostTierConnector" if kind == "simple-lazy" else "SimpleCPUOffloadConnector"
        extra["lazy_offload"] = kind == "simple-lazy"
    logger.info(
        "q36 host KV tier: %.0f GiB of pinned host memory per engine (%s%s)",
        gib,
        connector,
        {"offloading": ", background pinning" if not HOST_KV_SYNC_INIT else "", "simple": ", eager stores",
         "simple-lazy": ", lazy stores"}[kind],
    )
    return KVTransferConfig(
        kv_connector=connector,
        kv_role="kv_both",
        kv_connector_extra_config=extra,
        kv_connector_module_path="vllm.q36.kv_capacity.connector" if connector.startswith("Q36") else None,
    )

def whole_step_connector_ok(kv_connector: Any) -> bool:

    if HOST_KV_STOCK_STEPS:
        return False
    inner = getattr(kv_connector, "kv_connector", None)
    if inner is None:
        return False
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import SimpleCPUOffloadConnector

    if type(inner) is OffloadingConnector:
        return not getattr(kv_connector, "requires_step_completion", True)
    if isinstance(inner, SimpleCPUOffloadConnector):
        return not inner.requires_kv_delivery and order_loads_after_compute(kv_connector)
    return False

def order_loads_after_compute(kv_connector: Any) -> bool:

    inner = getattr(kv_connector, "kv_connector", None)
    stream = getattr(getattr(inner, "worker_handler", None), "load_stream", None)
    start = getattr(kv_connector, "_start_load_kv", None)
    if stream is None or start is None:
        return False
    if getattr(start, "_q36_ordered", False):
        return True
    import torch

    def _start_load_kv_ordered() -> None:
        stream.wait_stream(torch.cuda.current_stream())
        start()

    _start_load_kv_ordered._q36_ordered = True  # type: ignore[attr-defined]
    kv_connector._start_load_kv = _start_load_kv_ordered
    logger.info("q36 host KV tier: SimpleCPUOffloadConnector loads ordered after the compute stream")
    return True
