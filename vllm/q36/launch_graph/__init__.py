# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

from vllm.q36 import load_ops

@functools.cache
def ops_loaded(required: bool = False) -> bool:

    loaded = load_ops(["launch-graph"], required=required)
    return "launch_graph" in loaded
