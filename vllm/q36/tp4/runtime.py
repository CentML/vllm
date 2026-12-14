# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.q36 import flags_tp4 as FT

logger = init_logger(__name__)

def is_tp4() -> bool:
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != 4 or get_pp_group().world_size != 1:
        return False
    try:
        from vllm.distributed import get_dp_group

        if get_dp_group().world_size != 1:
            return False
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is not None and cfg.parallel_config.enable_expert_parallel:
            return False
    except Exception:  # noqa: BLE001
        pass
    return True
def comm_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_COMM)

def moe_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_MOE)

def gdn_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_GDN)

def attn_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_ATTN)

def sampler_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_SAMPLER)

def fc2_push_enabled() -> bool:
    return is_tp4() and bool(FT.TP4_COMM) and bool(FT.TP4_MOE) and bool(FT.TP4_FC2_PUSH)

def push_enabled() -> bool:
    return comm_enabled() and bool(FT.TP4_PUSH)

def bulk_min_t() -> int:
    v = int(FT.TP4_BULK_MIN_T.get())
    return v if v > 0 else 10**9

def attn_kv_bound_bucket(actual_max_kv: int, max_model_len: int) -> int:

    if actual_max_kv <= 8192:
        return min(8192, max_model_len)

    p = 1 << (actual_max_kv.bit_length() - 1)
    if p == actual_max_kv:
        return min(p, max_model_len)
    step = max(p // 8, 1024)
    bucket = ((actual_max_kv + step - 1) // step) * step
    return min(bucket, max_model_len)

def replicate_embedding(embed: torch.nn.Module) -> torch.Tensor | None:

    if getattr(embed, "_q36_replicated_weight", None) is not None:
        return embed._q36_replicated_weight
    w = getattr(embed, "weight", None)
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
        return None
    if getattr(embed, "tp_size", 1) != 4:
        return None
    if getattr(embed, "num_embeddings_padding", 0) != 0:
        return None
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    local_w = w.detach().contiguous()
    shards = [torch.empty_like(local_w) for _ in range(tp.world_size)]
    dist.all_gather(shards, local_w, group=tp.device_group)
    full_w = torch.cat(shards, dim=0).contiguous()

    org_vocab = int(getattr(embed, "org_vocab_size", full_w.shape[0]))
    if org_vocab < full_w.shape[0]:
        full_w = full_w[:org_vocab].contiguous()

    embed._q36_replicated_weight = full_w
    embed._q36_orig_forward = embed.forward

    def _replicated_forward(input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, full_w)

    embed.forward = _replicated_forward  # type: ignore[method-assign]
    logger.info("q36 TP4: replicated embed_tokens %s (%.1f MiB, eliminates 6 AR/step)",
                tuple(full_w.shape), full_w.numel() * 2 / (1 << 20))
    return full_w

def replicate_mtp_fc(fc: torch.nn.Module) -> bool:

    if getattr(fc, "_q36_replicated_fc", False):
        return True
    w = getattr(fc, "weight", None)
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
        return False
    if getattr(fc, "tp_size", 1) != 4 or not getattr(fc, "gather_output", False):
        return False
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    local_w = w.detach().contiguous()
    shards = [torch.empty_like(local_w) for _ in range(tp.world_size)]
    dist.all_gather(shards, local_w, group=tp.device_group)
    full_w = torch.cat(shards, dim=0).contiguous()
    fc._q36_replicated_weight = full_w
    fc._q36_replicated_fc = True
    fc.gather_output = False

    def _replicated_fc_forward(x: torch.Tensor):
        from vllm.q36.moe_gemm import ops as mops

        m = x.shape[0]
        if x.dim() == 2 and x.dtype == torch.bfloat16 and 0 < m <= 32 and mops.ensure():
            y = torch.empty((m, full_w.shape[0]), dtype=torch.bfloat16, device=x.device)
            mops.skinny_bf16(y, x.contiguous(), full_w, pdl=True)
            return y
        return F.linear(x, full_w)
    fc.forward = _replicated_fc_forward  # type: ignore[method-assign]
    logger.info("q36 TP4: replicated mtp.fc %s (%.1f MiB, eliminates 5 NCCL AllGather/step)",
                tuple(full_w.shape), full_w.numel() * 2 / (1 << 20))
    return True
