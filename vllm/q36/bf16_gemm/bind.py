# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_bf16_gemm as F

logger = init_logger(__name__)

def enabled() -> bool:
    return any(bool(f.get()) for f in (F.MTP_FC, F.ROUTER, F.INPROJ_BA))

def _linears(model: Any, gemm: str) -> list[tuple[str, torch.nn.Module]]:
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.q36.bf16_gemm import table as T

    if not isinstance(model, torch.nn.Module):
        return []
    n, k = T.GEMMS[gemm]
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, LinearBase):
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or tuple(w.shape) != (n, k):
            continue
        if (gemm == "in_proj_ba" and name.endswith("in_proj_ba")) or (gemm == "mtp_fc" and name.split(".")[-1] == "fc"):
            out.append((name, mod))
    return out

def bind(runner: Any) -> None:
    if not enabled():
        return
    from vllm.q36.bf16_gemm import gemm as G

    spec = getattr(runner, "speculator", None)
    target, drafter = runner.get_model(), getattr(spec, "model", None)
    max_reqs = int(getattr(runner, "max_num_reqs", 256))
    num_spec = int(getattr(spec, "num_speculative_steps", 0) or 0)
    max_m = int(getattr(getattr(runner, "scheduler_config", None), "max_num_batched_tokens", 0) or 0)
    max_m = max(max_m, max_reqs * (1 + num_spec))
    for flag, gemm, model in ((F.INPROJ_BA, "in_proj_ba", target), (F.MTP_FC, "mtp_fc", drafter)):
        if not flag.get():
            continue
        found = _linears(model, gemm)
        done = sum(G.wrap_linear(mod, gemm) for _, mod in found)
        g = G.get(gemm)
        if done:
            for gg in ([g, G.get("in_proj_ba_serial")] if gemm == "in_proj_ba" else [g]):
                ran = gg.warm(found[0][1].weight, max_m)
                logger.info("q36 bf16-gemm %s: %d of %d linears on the %s table (CuTe PDL %s; warmed at %d rows): %s",
                            gg.gemm, done, len(found), gg.source, gg.pdl, len(ran), gg.describe())
        else:
            logger.warning("q36 bf16-gemm %s: not applied (%d matching linears; table %s)", gemm, len(found),
                           g.source)
    if F.ROUTER.get():
        g = G.get("router")
        if not g.all_stock:
            dev = torch.device("cuda", torch.cuda.current_device())
            w = torch.zeros(G.T.GEMMS["router"], dtype=torch.bfloat16, device=dev)
            ran = g.warm(w, max_m)
            del w
        logger.info("q36 bf16-gemm router: logits above 768 rows on the %s table (CuTe PDL %s): %s", g.source,
                    g.pdl, g.describe())
