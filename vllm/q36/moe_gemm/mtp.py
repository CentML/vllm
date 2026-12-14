# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

def install_fc(fc: torch.nn.Module) -> None:

    from vllm.q36 import flags_moe_gemm as F
    from vllm.q36.moe_gemm import ops
    from vllm.q36.moe_gemm.install import _install_bf16_skinny

    if F.BF16_SKINNY and ops.ensure():
        _install_bf16_skinny(fc)

def install_layer(mtp_layer: torch.nn.Module) -> None:

    from vllm.q36.moe_gemm.install import ensure_installed

    ensure_installed(mtp_layer)

def fold_weights(mtp_layer: torch.nn.Module):

    q = getattr(getattr(mtp_layer, "mlp", None), "_q36_moe", None)
    return None if q is None else q.fold_weights

def finalize_norm(hidden_states, residual, norm: torch.nn.Module):

    from vllm.q36.moe_gemm.moe import norm_plain

    out = norm_plain(norm, hidden_states, residual)
    return out if out is not None else norm(hidden_states, residual)

def finalize(hidden_states) -> torch.Tensor:

    from vllm.q36.moe_gemm.moe import Q36MoeOut

    return hidden_states.finalize() if isinstance(hidden_states, Q36MoeOut) else hidden_states
