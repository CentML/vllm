# SPDX-License-Identifier: Apache-2.0

import functools

from vllm.q36.flags import define

PARTS = ("direct", "pre", "epi", "first", "r8c4")

def _parts(raw: str) -> tuple:

    v = raw.strip().lower()
    if v in ("", "0", "off", "none", "false", "no"):
        return ()
    if v in ("1", "all", "on", "true", "yes"):
        return PARTS
    out = {p.strip() for p in v.split("+") if p.strip()}
    bad = sorted(out - set(PARTS))
    if bad:
        raise ValueError(f"unknown parts {bad} (parts: {'+'.join(PARTS)}, or all)")
    return tuple(p for p in PARTS if p in out)

VERIFY_TAIL = define(
    "VLLM_Q36_VERIFY_TAIL",
    'Configure verify tail.',
    default=(),
    parse=_parts,
)

@functools.cache
def parts() -> tuple:

    return VERIFY_TAIL.get()

def on(part: str) -> bool:
    return part in parts()
