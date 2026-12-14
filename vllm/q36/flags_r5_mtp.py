# SPDX-License-Identifier: Apache-2.0

import functools

from vllm.q36.flags import define

def _mode(raw: str) -> int:
    v = raw.strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return 0
    if v in ("1", "on", "true", "yes", "side"):
        return 1
    if v in ("2", "fuse", "main"):
        return 2
    raise ValueError(f"not 0 / 1 (side) / 2 (main): {raw!r}")

R5_MTP_SETUP = define(
    "VLLM_Q36_R5_MTP_SETUP",
    'Configure r5 mtp setup.',
    default=0,
    parse=_mode,
)

@functools.cache
def setup_mode() -> int:

    return int(R5_MTP_SETUP.get())

R5_VERIFY_PREP_ONE = define(
    "VLLM_Q36_R5_VERIFY_PREP_ONE",
    'Configure r5 verify prep one.',
)

R5_VERIFY_SELECT_ONE = define(
    "VLLM_Q36_R5_VERIFY_SELECT_ONE",
    'Configure r5 verify select one.',
)

R5_MTP_PREP_EARLY = define(
    "VLLM_Q36_R5_MTP_PREP_EARLY",
    "MTP pass input kernel (VLLM_Q36_MTP_PREP_FUSED, vllm/q36/decode_step/mtp_prep.py): both pre-fc norm weights "
    "loaded before griddepcontrol.wait (with VLLM_Q36_MTP_PREP_PDL), then the draft id and the hidden row together, "
    "then the embedding row (stock order: id -> row -> norm -> store, then hidden -> norm -> store). Same loads and "
    "arithmetic (bitwise)",
)
