# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)

class PruneState:
    def __init__(self, rows_buf: torch.Tensor, seq_lens: torch.Tensor | None = None):
        self.rows_buf = rows_buf
        self.num_reqs: int | None = None
        self.calls = 0
        self.warned = False

        self.seq_lens = seq_lens
        self.piecewise = False
        self.pw_calls = 0

        self.compact = False
        self.eligible: bool | None = None

    def _eligible(self, layer) -> bool:
        if (
            getattr(layer, "layer_type", None) != "full_attention"
            or getattr(layer, "use_attn_reduce_scatter_for_moe", False)
            or getattr(layer, "mlp_output_is_partial", False)
        ):
            self.eligible = False
            return False

        hooks = getattr(getattr(layer, "self_attn", None), "_q36", None)
        if hooks is not None and not getattr(hooks, "accepts_q36_rows", False):
            if not self.warned:
                self.warned = True
                logger.warning("q36 draft-prefill pruning off: the attention-kv attention hook takes no q36_rows")
            self.eligible = False
            return False
        self.eligible = True
        return True

    def rows(self, layer, num_rows: int | None = None) -> torch.Tensor | None:
        if self.num_reqs is None and not self.piecewise:
            return None
        if not self._eligible(layer):
            return None
        if self.num_reqs is None:
            self.pw_calls += 1
            return self.rows_buf[: min(int(num_rows), self.rows_buf.shape[0])]
        self.calls += 1
        return self.rows_buf[: self.num_reqs]

    def compact_now(self) -> bool:

        return self.compact and bool(self.eligible) and (self.num_reqs is not None or self.piecewise)

    def scatter_rows(self, rows: torch.Tensor, num_rows: int) -> tuple[torch.Tensor, int]:

        if not self.piecewise or self.num_reqs is not None:
            return rows, 0
        live = self.seq_lens[: rows.shape[0]] > 0
        return torch.where(live, rows, num_rows), 1

def bind(runner, spec) -> None:
    from vllm.q36.mtp_sampler.integration import _refuse

    inner = getattr(spec.model, "model", None)
    if inner is None or not hasattr(type(inner), "q36_prune"):
        _refuse("draft-prefill pruning", f"drafter {type(spec.model).__name__} has no pruning hook (Qwen3.5 MTP only)")
        return
    if getattr(spec, "pcp_manager", None) is not None:
        _refuse("draft-prefill pruning", "prefill context parallelism")
        return
    from vllm.q36 import flags_gdn_glue as FGG

    pw = bool(FGG.DRAFT_PREFILL_PRUNE_PW)
    seq_lens = getattr(getattr(spec, "input_buffers", None), "seq_lens", None)
    if pw and (seq_lens is None or seq_lens.shape[0] < spec.last_token_indices.shape[0]):
        _refuse("PIECEWISE draft-prefill pruning", "the speculator has no padded draft seq_lens buffer")
        pw = False
    state = PruneState(spec.last_token_indices, seq_lens if pw else None)
    inner.q36_prune = state
    if FGG.MTP_FIRST_COMPACT:
        if hasattr(spec, "_q36_first_compact"):
            state.compact = True
            spec._q36_first_compact = state.compact_now
        else:
            _refuse("compact first MTP pass", f"speculator {type(spec).__name__} has no compact-rows hook")
    orig = spec._prefill

    def _prefill(
        num_reqs,
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        mm_inputs=None,
        skip_sample=False,
    ):
        prunable = not skip_sample and cudagraph_runtime_mode in (CUDAGraphMode.FULL, CUDAGraphMode.NONE)
        state.num_reqs = num_reqs if prunable else None

        state.piecewise = pw and cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        try:
            return orig(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )
        finally:
            state.num_reqs = None
            state.piecewise = False

    spec._prefill = _prefill
    logger.info(
        "q36 draft-prefill pruning on (VLLM_Q36_DRAFT_PREFILL_PRUNE=1): o_proj, MoE and norms of the first MTP pass "
        "run on each request's sampled row%s%s",
        "; PIECEWISE draft prefills on min(tokens, max_num_reqs) rows (VLLM_Q36_DRAFT_PREFILL_PRUNE_PW=1)" if pw else "",
        "; rows returned compact (VLLM_Q36_MTP_FIRST_COMPACT=1)" if state.compact else "",
    )
