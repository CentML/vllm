# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

_SEEN: set = set()

def once(key: str, msg: str, *args) -> None:
    if key in _SEEN:
        return
    _SEEN.add(key)
    from vllm.logger import init_logger

    init_logger("vllm.q36.r6f_prefill2").info("q36 prefill2: " + msg, *args)
