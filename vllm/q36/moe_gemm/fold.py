# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import json
import os
import re

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HIDDEN, INTER = 2048, 512
DOMAIN = 260

@functools.cache
def _index(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]

def _read(model_dir: str, name: str) -> torch.Tensor:
    from safetensors import safe_open

    shard = _index(model_dir)[name]
    with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name)

def _model_dir() -> str:
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is not None:
        model = cfg.model_config.model
        if os.path.isdir(model):
            return model
        from huggingface_hub import snapshot_download

        return snapshot_download(
            model,
            revision=getattr(cfg.model_config, "revision", None),
            allow_patterns=["model.safetensors.index.json", "*.safetensors"],
        )
    env_dir = os.environ.get("Q36_MODEL", "")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    raise FileNotFoundError(
        "q36 moe_gemm.fold: cannot resolve model checkpoint directory; "
        "pass a local model path or Hugging Face repo ID via vLLM model config, or set Q36_MODEL"
    )

def _ckpt_prefix(layer_name: str, mtp: bool) -> str:
    m = re.search(r"layers\.(\d+)\.mlp", layer_name)
    idx = int(m.group(1)) if m else 0
    return f"mtp.layers.{idx}.mlp" if mtp else f"model.language_model.layers.{idx}.mlp"

def _tp_slice() -> tuple[int, int]:
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    r = get_tensor_model_parallel_rank() if tp > 1 else 0
    return r, tp

def _shared_bf16(model_dir: str, pre: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    r, tp = _tp_slice()
    inter_local = INTER // tp
    lo, hi = r * inter_local, (r + 1) * inter_local
    g = _read(model_dir, f"{pre}.shared_expert.gate_proj.weight")[lo:hi]
    u = _read(model_dir, f"{pre}.shared_expert.up_proj.weight")[lo:hi]
    d = _read(model_dir, f"{pre}.shared_expert.down_proj.weight")[:, lo:hi]
    w13 = torch.cat([g, u], 0).contiguous().to(device=device, dtype=torch.bfloat16).unsqueeze(0)
    return w13, d.contiguous().to(device=device, dtype=torch.bfloat16).unsqueeze(0)

def _routed0_bf16(model_dir: str, pre: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    r, tp = _tp_slice()
    inter_local = INTER // tp
    lo, hi = r * inter_local, (r + 1) * inter_local
    gu = _read(model_dir, f"{pre}.experts.gate_up_proj")[0]
    dn = _read(model_dir, f"{pre}.experts.down_proj")[0]
    if gu.shape == (HIDDEN, 2 * INTER):
        gu = gu.t()
    if dn.shape == (INTER, HIDDEN):
        dn = dn.t()
    if tp > 1:
        gu = torch.cat([gu[lo:hi], gu[INTER + lo:INTER + hi]], 0)
        dn = dn[:, lo:hi]
    return (gu.contiguous().to(device=device, dtype=torch.bfloat16).unsqueeze(0),
            dn.contiguous().to(device=device, dtype=torch.bfloat16).unsqueeze(0))

def _convert_mxfp4(w13: torch.Tensor, w2: torch.Tensor):

    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.model_executor.layers.quantization.online.mxfp4 import _quantize_mxfp4_moe_weight

    q13, s13 = _quantize_mxfp4_moe_weight(w13)
    q2, s2 = _quantize_mxfp4_moe_weight(w2)
    out = convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8, SimpleNamespace(), q13, q2, s13, s2,
        _cache_permute_indices={}, activation=MoEActivation.SILU)
    return out[0], out[2], out[1], out[3]

def _convert_mxfp8(w13: torch.Tensor, w2: torch.Tensor):

    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import _shuffle_mxfp8_moe_weights
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    def q(w):
        qs = [mxfp8_e4m3_quantize(w[i], is_sf_swizzled_layout=False) for i in range(w.shape[0])]
        return torch.stack([a for a, _ in qs]), torch.stack([b for _, b in qs])

    q13, s13 = q(w13)
    q2, s2 = q(w2)
    inter_local = w13.shape[1] // 2
    sw = lambda a: torch.cat([a[:, inter_local:], a[:, :inter_local]], 1).contiguous()  # noqa: E731
    a, b, c, d = _shuffle_mxfp8_moe_weights(sw(q13), q2, sw(s13), s2, is_gated=True)
    return a, c, b, d

def rebind_to_views(routed, names, new: list[torch.Tensor], layer_name: str = "") -> None:

    from vllm.model_executor.utils import replace_parameter

    for t, n in zip(new, names):
        p = getattr(routed, n)
        if isinstance(p, torch.nn.Parameter):
            p.data = t[:256]
        else:
            replace_parameter(routed, n, t[:256])
        if getattr(routed, n).data_ptr() != t.data_ptr():
            logger.warning("q36 fold %s: %s is not a view of the folded tensor (duplicate expert memory)", layer_name, n)

def build_fold_weights(block, layer_name: str, mtp: bool):

    from vllm.q36.moe_gemm import experts as ex

    routed = block.experts.routed_experts
    fe = routed.quant_method.moe_kernel.fused_experts
    quant = "mxfp4" if "Mxfp4" in type(fe).__name__ else "mxfp8"
    if quant == "mxfp8" and list(getattr(fe.quant_config, "block_shape", None) or []) != [1, 32]:
        return None
    conv = _convert_mxfp4 if quant == "mxfp4" else _convert_mxfp8
    dev = routed.w13_weight.device
    model_dir = _model_dir()
    pre = _ckpt_prefix(getattr(routed, "layer_name", layer_name), mtp)
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    cur = [getattr(routed, n) for n in names]

    r13, r2 = _routed0_bf16(model_dir, pre, dev)
    chk = conv(r13, r2)
    for a, b, n in zip(chk, cur, names):
        if a.shape[1:] != b.shape[1:] or not torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8)):
            logger.warning("q36 fold %s: expert-0 self-check failed on %s (shape %s vs %s): fold disabled",
                           layer_name, n, tuple(a.shape), tuple(b.shape))
            return None
    s13, s2 = _shared_bf16(model_dir, pre, dev)
    sh = conv(s13, s2)
    new = []
    for c, s, n in zip(cur, sh, names):
        t = torch.zeros((DOMAIN, *c.shape[1:]), dtype=c.dtype, device=dev)
        t[:256].copy_(c.data)
        t[256:257].copy_(s.view(c.dtype))
        new.append(t)
    rebind_to_views(routed, names, new, layer_name)

    qc = getattr(fe, "quant_config", None)
    for side_name, t in (("_w1", new[1]), ("_w2", new[3])):
        desc = getattr(qc, side_name, None)
        if desc is not None and isinstance(getattr(desc, "scale", None), torch.Tensor):
            try:
                object.__setattr__(desc, "scale", t[:256])
            except Exception as e:  # noqa: BLE001
                logger.warning_once("q36 fold: could not rebind %s scale: %s", side_name, e)
    torch.cuda.empty_cache()
    logger.info_once("q36 shared-expert fold: %s copy appended as expert 256 (%s)", quant, layer_name)
    _, tp = _tp_slice()
    return ex.ExpertWeights(new[0], new[1], new[2], new[3], quant, HIDDEN, INTER // tp, DOMAIN,
                            getattr(fe, "gemm1_alpha", None), getattr(fe, "gemm1_beta", None),
                            getattr(fe, "gemm1_clamp_limit", None))
