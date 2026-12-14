# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.q36 import flags_w3_verify_tail as F

@dataclass
class Pre:
    key: tuple
    draft_sampled: torch.Tensor
    pos: torch.Tensor
    num_drafted: torch.Tensor | None
    num_verified: torch.Tensor | None
    idx32: torch.Tensor
    event: torch.cuda.Event
    joined: bool = False

    def join(self) -> None:

        if not self.joined:
            torch.cuda.current_stream().wait_event(self.event)
            self.joined = True

_PENDING: Pre | None = None
_BUFS: dict[str, torch.Tensor] = {}

def _key(*ts: torch.Tensor) -> tuple:
    return tuple((t.data_ptr(), t.numel(), t.dtype) for t in ts)

def prepare(runner: Any) -> None:

    if not F.on("pre") or _BUFS:
        return
    dev = runner.device
    nt = int(runner.max_num_tokens)
    nr = int(runner.max_num_reqs)
    ids_dtype = runner.input_buffers.input_ids.dtype
    pos_dtype = runner.input_buffers.positions.dtype
    _BUFS["draft_sampled"] = torch.zeros(nt, dtype=ids_dtype, device=dev)
    _BUFS["pos"] = torch.zeros(nt, dtype=pos_dtype, device=dev)
    _BUFS["nd"] = torch.zeros(nr, dtype=torch.int64, device=dev)
    _BUFS["nv"] = torch.zeros(nr, dtype=torch.int64, device=dev)
    _BUFS["idx32"] = torch.zeros(nr, dtype=torch.int32, device=dev)

def _prefill_len(runner: Any, input_batch: Any) -> torch.Tensor:

    q = getattr(runner.rejection_sampler, "q36", None)
    if q is not None and not q.in_stock and bool(q.state.eligible_np[input_batch.idx_mapping_np].any()):
        return q.state.dev["prefill_len"]
    return runner.sampler.req_states.prefill_len.gpu

def launch_pre(runner: Any, input_batch: Any) -> Pre | None:

    global _PENDING
    _PENDING = None
    if not _BUFS:
        return None
    from vllm.q36.launch_graph import whole_step

    ws = whole_step._ACTIVE
    if ws is None or not ws.capturing or ws._early_stream is None or not ws._early_open:
        return None
    q = getattr(runner.rejection_sampler, "q36", None)
    if q is not None and getattr(q, "fused_gather", False):
        return None
    ib = input_batch
    n = ib.num_reqs
    num_logits = ib.logits_indices.shape[0]
    if n == 0 or ib.idx_mapping.shape[0] != n or ib.cu_num_logits.shape[0] != n + 1:
        return None
    if num_logits > _BUFS["draft_sampled"].shape[0] or n > _BUFS["idx32"].shape[0]:
        return None
    prefill_len = _prefill_len(runner, ib)
    counts = runner.speculator is not None and ib.num_draft_tokens_per_req is not None
    dt = runner.req_states.draft_tokens
    if counts and (dt.dim() != 2 or dt.shape[1] == 0):
        counts = False
    ds = _BUFS["draft_sampled"][:num_logits]
    pos = _BUFS["pos"][:num_logits]
    nd = _BUFS["nd"][:n]
    nv = _BUFS["nv"][:n]
    idx32 = _BUFS["idx32"][:n]
    num_bonus = int(runner.model_state.num_new_sampled_tokens_per_step) if counts else 0
    from vllm.q36.verify_tail.kernels import verify_pre

    ev = whole_step.early_branch(lambda: verify_pre(
        ib.input_ids, ib.positions, ib.logits_indices, ib.expanded_idx_mapping, ib.expanded_local_pos, prefill_len,
        ds, pos, dt if counts else None, ib.idx_mapping, ib.cu_num_logits, num_bonus, nd, nv, idx32,
    ))
    if ev is None:
        return None
    _PENDING = Pre(
        key=_key(ib.input_ids, ib.positions, ib.logits_indices, ib.expanded_idx_mapping, ib.expanded_local_pos,
                 prefill_len),
        draft_sampled=ds, pos=pos, num_drafted=nd if counts else None, num_verified=nv if counts else None,
        idx32=idx32, event=ev,
    )
    return _PENDING

def take_pre(input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len):

    p = _PENDING
    if p is None or not torch.cuda.is_current_stream_capturing():
        return None
    if p.key != _key(input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len):
        return None
    p.join()
    return p.draft_sampled, p.pos

def end_step() -> None:
    global _PENDING
    _PENDING = None
