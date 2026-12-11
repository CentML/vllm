# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

MTP_FC = r"sm107_bf16dense_gemm_persistent|skinny_bf16_kernel"

MTP_IN_NORM = r"add_rmsnorm_quant(_ring)?_kernel"

EMBED_LOOKUP = r"vectorized_gather_kernel|indexSelectSmallIndex|indexSelectLargeIndex|embedding_kernel"

_SAMPLER_W = (
    r"mtp_meta|fill_drafts|store_drafts|select_kernel|finalize_kernel|slot_init|slot_bits"

    r"|_prepare_decode_inputs_kernel|_post_update_kernel|_combine_sampled_and_draft|_prepare_prefill_inputs"
)
_RESIDUAL_W = r"moe_combine_norm|add_rmsnorm|embedding_rmsnorm|embed_rmsnorm_quant|router_route_norm|gather_kernel|indexSelect|MTPFC"
_STEP_META_W = r"mtp_meta|fill_drafts|store_drafts" r"|_prepare_decode_inputs_kernel|_prepare_pos_seq_lens|_compute_slot"

RIDERS: dict[str, tuple[str, str]] = {
    r"moe_combine_norm(_ring)?_kernel": (
        "routing entries, MoE input x, residual",
        r"router_route|router_topk|route_topk|route_permute|routingIndices|" + _RESIDUAL_W,
    ),
    r"add_rmsnorm_quant(_ring)?_kernel": ("residual", _RESIDUAL_W),
    r"router_route_norm_kernel": ("residual", _RESIDUAL_W),
    r"attn_prep_kernel": ("positions, cu_seqlens, page table", _STEP_META_W),
    r"attn_prep_k8v4_kernel": ("positions, cu_seqlens, page tables", _STEP_META_W),
    r"attn_image_k8v4_kernel": ("kv_lens, cu_seqlens, page tables", _STEP_META_W),
    r"attn_dl_kernel": ("cu_seqlens, kv_lens, page table, window page table, slots", _STEP_META_W),
    r"attn_kv4_decode_kernel": ("kv_lens", _STEP_META_W),
    r"prep_rk(_fused)?_kernel": ("cu_seqlens, positions", _STEP_META_W),
    r"sample_cu.*prep_kernel": ("request metadata, sampling params, penalty bits, drafts", _SAMPLER_W),
    r"sample_cu.*select_kernel": ("request metadata, sampling params, drafts", _SAMPLER_W),
    r"sample_cu.*finalize_kernel": ("request metadata, sampling params, drafts", _SAMPLER_W),
    r"gdn_decode_cu.*decode_kernel|gdn_decode_(small|mid|mid3|persistent)": (
        "xn (in-kernel in_proj_ba)",
        r"moe_combine_norm|embedding_rmsnorm|embed_rmsnorm_quant|add_rmsnorm",
    ),
}

TRIGGER_BEFORE_WAIT_OK = r"finalizeKernelSmallBatch"

ASSUMED_WAITS = r"^nvjet_sm\d+_"

def register(rider: str, reads: str, writers: str) -> None:

    RIDERS[rider] = (reads, writers)
