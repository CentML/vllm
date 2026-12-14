# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_vocab_tail as F

logger = init_logger(__name__)

def enabled() -> bool:
    from vllm.q36 import flags_r6_small as R6S

    return bool(R6S.LM_HEAD_TP4) or any(
        bool(f.get())
        for f in (F.LM_HEAD_CUTE, F.VERIFY_FOUR_LAUNCH, F.VERIFY_FUSED_GATHER, F.DRAFT_HEAD_PIN,
                  F.DRAFT_HEAD_QUANT_FUSED)
    )

def _bind_tp4(runner: Any) -> None:

    from vllm.q36 import flags_r6_small as R6S

    if not R6S.LM_HEAD_TP4:
        return
    from vllm.q36.tp4 import runtime as tp4_rt

    try:
        tp4 = bool(tp4_rt.is_tp4())
    except Exception:  # noqa: BLE001 (no TP group)
        tp4 = False
    if not tp4:
        logger.warning("q36 TP4 lm_head (VLLM_Q36_R6_SMALL_LM_HEAD_TP4) not applied: not a TP4 engine")
        return
    from vllm.q36.vocab_tail import lm_head

    heads = _lm_heads(runner.get_model())
    max_reqs = int(getattr(runner, "max_num_reqs", 256))
    spec = getattr(runner, "speculator", None)
    num_spec = int(getattr(spec, "num_speculative_steps", 0) or 0)
    done = 0
    for head in heads:
        if lm_head.install(head, pdl=bool(R6S.LM_HEAD_TP4_PDL), table="tp4", warm_max_m=max_reqs * (1 + num_spec),
                           tp4=True) is not None:
            done += 1
    logger.info("q36 tp4: %d of %d target ParallelLMHead modules on the TP4 lm_head table", done, len(heads))

def _lm_heads(*models: Any) -> list[torch.nn.Module]:
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    seen: dict[int, torch.nn.Module] = {}
    for model in models:
        if not isinstance(model, torch.nn.Module):
            continue
        for mod in model.modules():
            if isinstance(mod, ParallelLMHead):
                seen.setdefault(id(mod), mod)
    return list(seen.values())

def bind(runner: Any) -> None:
    _bind_tp4(runner)
    if not F.LM_HEAD_CUTE.get():
        return
    from vllm.q36.vocab_tail import lm_head

    spec = getattr(runner, "speculator", None)
    heads = _lm_heads(runner.get_model(), getattr(spec, "model", None))
    if not heads:
        logger.warning("q36 lm_head (VLLM_Q36_LM_HEAD_CUTE) not applied: no ParallelLMHead found")
        return
    max_reqs = int(getattr(runner, "max_num_reqs", 256))
    num_spec = int(getattr(spec, "num_speculative_steps", 0) or 0)
    warm = max_reqs * (1 + num_spec)
    done = 0
    for head in heads:
        if lm_head.install(head, pdl=bool(F.LM_HEAD_CUTE_PDL.get()), table=F.LM_HEAD_CUTE_TABLE.get(),
                           warm_max_m=warm) is not None:
            done += 1
    logger.info("q36 lm_head: %d of %d ParallelLMHead modules on the lm_head kernel table", done, len(heads))
