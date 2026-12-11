# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_vocab_tail as F

logger = init_logger(__name__)

def enabled() -> bool:
    return any(
        bool(f.get())
        for f in (F.LM_HEAD_CUTE, F.VERIFY_FOUR_LAUNCH, F.VERIFY_FUSED_GATHER, F.DRAFT_HEAD_PIN,
                  F.DRAFT_HEAD_QUANT_FUSED)
    )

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
