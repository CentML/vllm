# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

def gather3_hook(attn: Any) -> Any:

    if not mtp_tail2_flags()[0]:
        return None
    hook = getattr(attn, "_q36", None)
    if hook is None or not getattr(hook, "accepts_q36_gather3", False):
        return None
    return hook
