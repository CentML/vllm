# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_moe_gemm as F

logger = init_logger(__name__)

_lock = threading.Lock()
BF16_SKINNY_MAX_T = 24

def any_enabled() -> bool:
    return bool(F.DENSE_SKINNY or F.MOE_ROUTER or F.BF16_SKINNY or F.NORM_QUANT)

def _single_gpu() -> bool:
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    if tp == 4:
        from vllm.q36.tp4 import runtime as tp4_rt

        return tp4_rt.moe_enabled()
    try:
        from vllm.distributed import get_dp_group, get_ep_group

        dp = get_dp_group().world_size
        ep = get_ep_group().world_size
    except Exception:  # noqa: BLE001
        dp = ep = 1
    return tp == 1 and get_pp_group().world_size == 1 and dp == 1 and ep == 1

def _root_of(module: torch.nn.Module) -> torch.nn.Module:
    root = getattr(module, "_q36_root", None)
    return root if root is not None else module

def ensure_installed(layer: torch.nn.Module) -> None:

    if getattr(layer, "_q36_mg_done", False):
        return
    with _lock:
        if getattr(layer, "_q36_mg_done", False):
            return
        model = getattr(layer, "_q36_model_ref", None)
        install(model() if model is not None else None, [layer])

def bind_model(model: torch.nn.Module) -> None:

    import weakref

    ref = weakref.ref(model)
    for m in model.modules():
        if hasattr(m, "post_attention_layernorm") and hasattr(m, "mlp"):
            m._q36_model_ref = ref

def install(model: torch.nn.Module | None, layers: list) -> None:
    from vllm.q36.moe_gemm import ops

    roots = [model] if model is not None else layers
    if not any_enabled() or not _single_gpu() or not ops.ensure():
        for r in roots:
            for m in r.modules():
                m._q36_mg_done = True
        if any_enabled():
            logger.warning_once("q36 moe-gemm: not installed (needs TP1/PP1/DP1/EP1 and the q36_ops library)")
        return
    for root in roots:
        _install_root(root)

def _is_mtp(name: str, root) -> bool:
    return "MTP" in type(root).__name__ or name.startswith("mtp") or ".mtp." in name

def _install_root(root: torch.nn.Module) -> None:
    from vllm.q36.moe_gemm import dense, moe

    named = dict(root.named_modules())
    from vllm.q36.tp4 import runtime as tp4_rt

    tp4_mode = tp4_rt.moe_enabled()
    tp4_push = tp4_rt.push_enabled()
    if tp4_mode and tp4_rt.comm_enabled():
        from vllm.q36.tp4 import comm as tp4_comm

        tp4_comm.get_comm()
    mtp_model = "MTP" in type(root).__name__
    if tp4_mode:
        for ename, emod in named.items():
            if ename.endswith("embed_tokens"):
                tp4_rt.replicate_embedding(emod)
    dense_layers = []
    n_moe = 0
    for name, mod in named.items():
        if getattr(mod, "_q36_mg_done", False):
            continue

        if dense.is_cutedsl_mxfp8(mod):
            cap = int(F.SIDE_GEMM_MAX_CTAS.get()) if ".shared_expert." in name else 0
            if dense.install_layer(mod, cap):
                if tp4_push and (name.endswith(".out_proj") or name.endswith(".o_proj")) and not getattr(
                    mod, "reduce_results", True
                ):
                    w = dense._wrapper(mod)
                    if w is not None:
                        w.tp4_push = True
                dense_layers.append((mod, cap))

        if F.BF16_SKINNY and (name.endswith("in_proj_ba") or (mtp_model and name.endswith(".fc")) or name == "fc"):
            _install_bf16_skinny(mod)

        if F.MOE_ROUTER and type(mod).__name__.endswith("SparseMoeBlock") and hasattr(mod, "experts"):
            lname = getattr(getattr(mod.experts, "routed_experts", None), "layer_name", name) or name
            q = _make_moe(mod, lname, mtp_model or not lname.startswith("language_model."))
            if q is not None:
                mod._q36_moe = q
                n_moe += 1
    for name, mod in named.items():
        if hasattr(mod, "post_attention_layernorm") and hasattr(mod, "mlp"):
            _install_prefetch_hooks(mod)
    for mod in root.modules():
        mod._q36_mg_done = True
    if dense_layers and F.DENSE_TUNE:
        dense.tune_all(dense_layers)
    logger.info("q36 moe-gemm installed on %s: %d dense MXFP8 linears, %d MoE blocks (fold max %s, side CTAs %s)",
                type(root).__name__, len(dense_layers), n_moe,
                F.shared_fold_max_t() if F.MOE_SHARED_FOLD else 0, int(F.SIDE_GEMM_MAX_CTAS.get()))

def _make_moe(block, name: str, mtp_model: bool):
    from vllm.q36.moe_gemm import moe

    routed = getattr(block.experts, "routed_experts", None)
    qm = getattr(routed, "quant_method", None)
    kern = getattr(qm, "moe_kernel", None)
    fe = getattr(kern, "fused_experts", None)
    supported = (fe is not None and type(fe).__name__ in ("TrtLlmMxfp4ExpertsMonolithic", "TrtLlmFp8ExpertsMonolithic",
                                                            "TrtLlmMxfp8ExpertsMonolithic")
                 and routed.w13_weight.shape[0] == 256 and block.gate.weight.shape == (256, 2048)
                 and block.shared_expert is not None and getattr(block.gate.weight, "dtype", None) == torch.bfloat16)
    if not supported:
        logger.warning_once("q36 MoE: %s not supported (experts %s): stock path", name, type(fe).__name__)
        return None
    fold_w = None
    if F.MOE_SHARED_FOLD:
        try:
            from vllm.q36.moe_gemm import fold

            fold_w = fold.build_fold_weights(block, name, mtp_model)
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 shared-expert fold unavailable for %s: %s", name, e)
    q = moe.Q36MoE(block, name, fold_weights=fold_w, is_mtp=mtp_model)
    if F.MOE_TUNE:
        from vllm.q36.moe_gemm import tune

        for fold in (False, True):
            try:
                tune.tune(q, fold)
            except Exception as e:  # noqa: BLE001
                logger.warning("q36 MoE tune failed (%s, fold=%s): %s", name, fold, e)

    if not torch.cuda.is_current_stream_capturing():
        try:
            n = q.prepare_bodies()
            logger.info_once("q36 MoE: %d expert bodies (%s) prepared before capture", n, q.weights.quant)
            if q.shared_ws:
                from vllm.q36.moe_gemm import experts as ex

                sizes = ", ".join(f"{k[0]} {v / 2**20:.1f}" for k, v in ex.body_cache().shared_bytes().items())
                logger.info_once("q36 MoE (%s): q36 path up to %d rows, shared body workspaces (MiB): %s",
                                 q.weights.quant, q.max_t, sizes)
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 MoE: preparing expert bodies failed (%s): %s", name, e)
    return q

def _install_bf16_skinny(linear) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.q36.moe_gemm import ops

    qm = getattr(linear, "quant_method", None)
    if not isinstance(qm, UnquantizedLinearMethod) or getattr(qm, "_q36_skinny", False):
        return
    w = linear.weight
    if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous():
        return
    stock = qm.apply
    n, k = w.shape

    def apply(layer, x, bias=None):
        m = x.numel() // k if x.shape[-1] == k else -1
        if bias is None and 0 < m <= BF16_SKINNY_MAX_T and layer is linear and ops.skinny_bf16_supported(m, n, k):
            x2 = x.reshape(m, k)
            if x2.stride(-1) == 1 and x2.stride(0) % 8 == 0:
                y = torch.empty((m, n), dtype=x.dtype, device=x.device)
                ops.skinny_bf16(y, x2, layer.weight, bool(F.PDL))
                return y.view(*x.shape[:-1], n)
        return stock(layer, x, bias)

    qm.apply = apply
    qm._q36_skinny = True

def _install_prefetch_hooks(layer) -> None:
    from vllm.q36.moe_gemm import moe

    q = getattr(layer.mlp, "_q36_moe", None)
    gdn = getattr(layer, "linear_attn", None)
    attn = getattr(layer, "self_attn", None)

    early = moe.in_breakable_capture
    if F.WEIGHT_PREFETCH:
        if gdn is not None and hasattr(gdn.out_proj, "weight_scale"):
            gdn.in_proj_qkvz.register_forward_hook(
                lambda mod, args, out: None if early() else moe.weight_prefetch(gdn.out_proj, _rows(args[0])))
        if attn is not None and hasattr(attn.o_proj, "weight_scale"):
            attn.qkv_proj.register_forward_hook(
                lambda mod, args, out: None if early() else moe.weight_prefetch(attn.o_proj, _rows(args[0])))
    if F.EXPERT_PREFETCH and q is not None and q.expert_prefetch:
        if gdn is not None:
            gdn.in_proj_qkvz.register_forward_hook(
                lambda mod, args, out: None if early() else q.mixer_prefetch(_rows(args[0])))
            gdn.out_proj.register_forward_pre_hook(
                lambda mod, args: q.mixer_prefetch(_rows(args[0])) if early() else None)
        elif attn is not None and F.MOE_PREFETCH_ORDER and isinstance(getattr(attn, "attn", None), torch.nn.Module):

            attn.attn.register_forward_hook(
                lambda mod, args, out: None if early() else q.mixer_prefetch(_rows(out if torch.is_tensor(out)
                                                                                    else args[0])))
            attn.o_proj.register_forward_pre_hook(
                lambda mod, args: q.mixer_prefetch(_rows(args[0])) if early() else None)
        elif attn is not None:
            attn.o_proj.register_forward_pre_hook(lambda mod, args: q.mixer_prefetch(_rows(args[0])))

def _rows(x) -> int:
    data = getattr(x, "data", x)
    return int(data.shape[0]) if data.dim() >= 1 else 0
