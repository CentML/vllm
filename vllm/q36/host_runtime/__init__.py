# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

from vllm.q36 import load_ops

AREA = "host-runtime"

@functools.cache
def ensure_ops() -> None:

    load_ops([AREA])
