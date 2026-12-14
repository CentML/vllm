# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

AREA = "mixed-graphs"

@functools.cache
def ensure_ops() -> None:

    load_ops([AREA, "mixed-step", "gdn"])
    try:
        torch.library.register_fake("q36_ops::mixed_graph_stage_gdn")(lambda *a, **k: None)
        torch.library.register_fake("q36_ops::mixed_graph_stage_gdn_lean")(lambda *a, **k: None)
    except RuntimeError:
        pass
