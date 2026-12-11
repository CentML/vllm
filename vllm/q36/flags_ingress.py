# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

SWITCH_US = define(
    "VLLM_Q36_INGEST_SWITCH_US",
    "GIL switch interval of the engine-core process in us (0 = CPython's 5000): bounds how long the input / output "
    "socket threads wait for the GIL while the engine thread runs Python (schedule, eager launches, update)",
    default=0,
    parse=_int,
)
OUT_HANDOFF = define(
    "VLLM_Q36_INGEST_OUT_HANDOFF",
    "after a step's outputs are queued, the engine thread waits (GIL released) until the output thread sent them, "
    "instead of holding the GIL through the next schedule + launch (vllm/q36/ingress/handoff.py)",
)
OUT_HANDOFF_US = define(
    "VLLM_Q36_INGEST_OUT_HANDOFF_US",
    "VLLM_Q36_INGEST_OUT_HANDOFF: longest wait for the output thread in us (default 2000)",
    default=2000,
    parse=_int,
)
