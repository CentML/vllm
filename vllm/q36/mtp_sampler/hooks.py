# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from vllm.logger import init_logger
from vllm.q36 import flags_mtp_sampler as F

logger = init_logger(__name__)

def bind(runner, spec) -> None:
    from vllm.q36.mtp_sampler.integration import _refuse

    if not F.MTP_SHARED_FOLD.get():
        return
    try:
        from vllm.q36.moe_gemm import mtp as moe_mtp  # type: ignore[attr-defined]
    except ImportError:
        _refuse(
            "MTP shared-expert fold (VLLM_Q36_MTP_SHARED_FOLD)",
            "the moe-gemm area's vllm.q36.moe_gemm.mtp.fold_shared_expert is not in this tree",
        )
        return
    fold = getattr(moe_mtp, "fold_shared_expert", None)
    if fold is None:
        _refuse("MTP shared-expert fold (VLLM_Q36_MTP_SHARED_FOLD)", "moe-gemm's mtp module has no fold_shared_expert")
        return
    max_rows = F.shared_fold_max_t()
    n = fold(spec.model, max_rows=max_rows)
    if n <= 0:
        _refuse("MTP shared-expert fold (VLLM_Q36_MTP_SHARED_FOLD)", "moe-gemm folded no MTP MoE block (its flags off?)")
        return
    logger.info("q36 MTP shared-expert fold on: %d MTP MoE block(s), calls of <= %d rows", n, max_rows)
