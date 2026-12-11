# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

REQUIRE_OPS = define(
    "VLLM_Q36_REQUIRE_OPS",
    "fail instead of falling back to stock when an enabled q36 piece cannot load its q36_ops library",
)

def _tune_mode(raw: str) -> str:
    v = raw.strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return ""
    if v in ("1", "on", "true", "yes", "frozen"):
        return "frozen"
    if v == "run":
        return "run"
    raise ValueError("expected 0 | 1 / frozen | run")

TUNE_FREEZE = define(
    "VLLM_Q36_TUNE_FREEZE",
    'Configure tune freeze.',
    default="",
    parse=_tune_mode,
)
