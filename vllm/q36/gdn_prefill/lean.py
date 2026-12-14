# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.q36 import flags_gdn_prefill as FP
from vllm.q36.gdn_prefill import select as S

logger = logging.getLogger(__name__)

_RUNNER: Any = None

class Q36Lean:
    def __init__(self, device: torch.device):
        from vllm.q36.gdn_prefill import ops as O
        from vllm.q36.gdn_prefill.prefill import Q36GdnPrefill
        from vllm.q36.tp4 import runtime as tp4_rt

        self.tp4 = tp4_rt.gdn_enabled()
        O.ensure_ops(self.tp4)
        if not O.available(self.tp4):
            raise RuntimeError("VLLM_Q36_GDN_PREFILL_Q36: the gdn-prefill q36_ops library is not built")
        force = S.parse_force(FP.GDN_PREFILL_Q36_FORCE.get()) if FP.GDN_PREFILL_Q36_FORCE.get() else None
        self.pf = Q36GdnPrefill(device, use_fi=bool(FP.GDN_PREFILL_Q36_FI.get()), force=force,
                                allow_cp=bool(FP.GDN_PREFILL_Q36_CP.get()), tp4=self.tp4)
        self.device = device
        self.positions: torch.Tensor | None = None
        self.lost = torch.zeros(1, dtype=torch.int32, device=device)
        self.stats = {"steps": 0, "layers": 0, "no_pos0": 0}
        self.enabled = True
        self._reserved = False
        logger.info(
            "q36 GDN prefill: chunked-prefill tactics (FlashInfer forms %s, context-parallel %s%s)",
            "on" if self.pf.fi is not None else "off", "on" if self.pf.allow_cp else "off",
            f", forced {force.name()}" if force is not None else "",
        )

    def reserve(self, max_seqs: int, max_rows: int) -> None:
        if self._reserved:
            return
        self._reserved = True
        nbytes = self.pf.workspace_bytes(max_seqs, max_rows)
        self.pf.workspace(nbytes)
        self._positions(max_rows)
        logger.info("q36 GDN prefill: workspace %.1f MiB (<= %d sequences, %d rows)", nbytes / 2**20, max_seqs,
                    max_rows)

    def _positions(self, rows: int) -> torch.Tensor:
        if self.positions is None or self.positions.numel() < rows:
            self.positions = torch.zeros(max(rows, 8192), dtype=torch.int32, device=self.device)
        return self.positions

    def tables(self, md: Any, st: Any, ns_tok: int) -> tuple | None:

        if not self.enabled:
            return None
        pos0 = getattr(md, "q36_prefill_pos0", None)
        if pos0 is None or pos0.numel() < st.nseq:
            self.stats["no_pos0"] += 1
            return None
        n, T = st.nseq, st.T
        dev = pos0.device
        cu = st.pqsl if st.pqsl.dtype == torch.int32 else st.pqsl.to(torch.int32)
        slots = st.pidx if st.pidx.dtype == torch.int32 else st.pidx.to(torch.int32)
        slots = slots.contiguous()
        positions = self._positions(T)
        cs = cd = None
        stage_fn = torch.ops.q36_ops.tp4_gdn_pf_stage if self.tp4 else torch.ops.q36_ops.gdn_pf_stage
        if st.plan is not None:
            cs = torch.empty(n, dtype=torch.int32, device=dev)
            cd = torch.empty(n + T // 128 + 1, dtype=torch.int32, device=dev)
            stage_fn(cu, pos0, positions, st.plan.cu_starts, st.ck_blocks,
                     st.plan.every_n_tokens, cs, cd, self.lost, n)
        else:
            stage_fn(cu, pos0, positions, None, None, 0, None, None, None, n)
        conc = ns_tok if ns_tok > 0 else None
        self.stats["steps"] += 1
        return (cu, positions, slots, cs, cd, n, T, conc)

    def run_layer(self, layer: Any, q36: tuple, qkvz_rows: torch.Tensor, ba_rows: torch.Tensor,
                  out_rows: torch.Tensor, mx: tuple | None = None) -> None:

        cu, positions, slots, cs, cd, n, T, conc = q36
        if not layer._q36_prepared:
            layer._q36_rt.prepare(layer)
        self.pf.run(
            qkvz_rows[:T], ba_rows[:T], out_rows[:T].view(T, -1), layer._q36_params, layer.kv_cache[1],
            layer.kv_cache[0], cu, positions, slots, cs, cd, n, 0, T, concurrent_rows=conc,
            conv_done=getattr(layer, "_q36_conv_done", None), mx=mx,
        )
        self.stats["layers"] += 1

def get(device: torch.device | None = None) -> Q36Lean | None:

    global _RUNNER
    if _RUNNER is None:
        if not FP.GDN_PREFILL_Q36.get():
            _RUNNER = False
        else:
            from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

            if is_conv_state_dim_first():
                raise ValueError("VLLM_Q36_GDN_PREFILL_Q36 needs the token-major conv state ([blocks, rows, 8192])")
            _RUNNER = Q36Lean(device if device is not None else torch.device("cuda", torch.cuda.current_device()))
    return _RUNNER or None
