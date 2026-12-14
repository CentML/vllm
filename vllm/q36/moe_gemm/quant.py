# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

_DENSE = {
    r"re:.*layers\.\d+\.linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "mxfp8",
    r"re:.*layers\.\d+\.self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "mxfp8",
    r"re:.*layers\.\d+\.mlp\.shared_expert\.(gate_up_proj|gate_proj|up_proj|down_proj)$": "mxfp8",
}

_TARGET_EXPERTS = r"re:^language_model\.model\.layers\.\d+\.mlp\.experts.*"
_MTP_EXPERTS = r"re:^(?!language_model\.).*layers\.\d+\.mlp\.experts.*"

Q36_MODEL_TYPES = ("qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5_moe_mtp", "qwen3_next_mtp", "mtp")

def targets(draft: bool = False) -> dict:

    t = dict(_DENSE)
    t[_TARGET_EXPERTS] = {"weight": "mxfp4", "activation": "mxfp8"}
    t[_MTP_EXPERTS] = "mxfp8"
    return t

def is_draft(hf_config) -> bool:
    archs = getattr(hf_config, "architectures", None) or []
    return any("MTP" in a for a in archs) or getattr(hf_config, "model_type", "") in ("mtp", "qwen3_5_mtp")

def applies(hf_config) -> bool:
    archs = " ".join(getattr(hf_config, "architectures", None) or [])
    return "Qwen3_5Moe" in archs

def maybe_apply(model_config) -> bool:

    from vllm.q36.flags_moe_gemm import QUANT

    if not QUANT or model_config.quantization is not None or model_config.quantization_config is not None:
        return False
    hf = model_config.hf_config
    if not applies(hf):
        return False
    if getattr(model_config.model_arch_config, "quantization_config", None) is not None:
        return False
    from vllm.config.quantization import QuantizationConfigArgs

    model_config.quantization = "online"
    model_config.quantization_config = QuantizationConfigArgs(targets=targets(is_draft(hf)))
    import logging

    logging.getLogger(__name__).info(
        "VLLM_Q36_QUANT: q36 numerics for %s (draft=%s): %s", hf.architectures, is_draft(hf),
        model_config.quantization_config)
    return True
