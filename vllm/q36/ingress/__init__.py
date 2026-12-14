# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

def install(core: Any) -> None:
    from vllm.q36.flags_ingress import OUT_HANDOFF, OUT_HANDOFF_US, SWITCH_US
    from vllm.q36.ingress import trace

    us = int(SWITCH_US.get())
    if us > 0:
        old = sys.getswitchinterval()
        sys.setswitchinterval(us * 1e-6)
        logger.info("q36 ingress: GIL switch interval %.0f -> %d us (VLLM_Q36_INGEST_SWITCH_US)", old * 1e6, us)
    core._q36_ingress_handoff = None

    if OUT_HANDOFF or os.environ.get("Q36_TTFT_CTL"):
        from vllm.q36.ingress import handoff

        core._q36_ingress_handoff = handoff.install(core, int(OUT_HANDOFF_US.get()), bool(OUT_HANDOFF))
    core._q36_ingress_trace = trace.maybe_install(core)
