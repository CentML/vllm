# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

DL_PDL = define(
    "VLLM_Q36_HC_DL_PDL",
    'Configure hc dl pdl.',
)
DL_CONST_STRIPE = define(
    "VLLM_Q36_HC_DL_CONST_STRIPE",
    "attn::decode_dl / decode_dl_k8v4 instances with the die stripe width compiled in (1, 9, 12 pages): the port's "
    "runtime width costs a division per page in the softmax / MMA / producer warps (generic instance +7.5-11% per "
    "call at 150 decoders against width 1); same arithmetic, bitwise-identical output",
)
PRECOPY_TILES = define(
    "VLLM_Q36_HC_PRECOPY_TILES",
    'Configure hc precopy tiles.',
    default=0,
    parse=_int,
)
PREFILL_GEN = define(
    "VLLM_Q36_HC_PREFILL_GEN",
    "single store: prefill rows of steps KF does not take run trtllm-gen's Generation kernel with KV splits when "
    "q36's select_prefill_fmha cost model prefers it (AG-07), else Context as before",
)

PREFILL_GEN_FP8 = define(
    "VLLM_Q36_HC_PREFILL_GEN_FP8",
    'Configure hc prefill gen fp8.',
)
ATTN_PDL_PARTS = ("prep", "gate", "image", "kv4")

def _pdl_parts(raw: str) -> tuple:

    v = raw.strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return ()
    if v in ("1", "true", "yes", "on", "all"):
        return ATTN_PDL_PARTS
    parts = {x.strip() for x in v.split("+") if x.strip()}
    bad = parts - set(ATTN_PDL_PARTS)
    if bad:
        raise ValueError(f"unknown PDL parts {sorted(bad)} (known: {'+'.join(ATTN_PDL_PARTS)})")
    return tuple(p for p in ATTN_PDL_PARTS if p in parts)

ATTN_PDL = define(
    "VLLM_Q36_HC_ATTN_PDL",
    'Configure hc attn pdl.',
    default=(),
    parse=_pdl_parts,
)
