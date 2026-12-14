# SPDX-License-Identifier: Apache-2.0

import functools

from vllm.q36.flags import define

MTP_GATHER3 = define(
    "VLLM_Q36_MTP_GATHER3",
    'Configure mtp gather3.',
)
MTP_STORE_ONCE = define(
    "VLLM_Q36_MTP_STORE_ONCE",
    'Configure mtp store once.',
)
MTP_META = define(
    "VLLM_Q36_MTP_META",
    'Configure mtp meta.',
)
MTP_HEAD_FROM_NORM = define(
    "VLLM_Q36_MTP_HEAD_FROM_NORM",
    'Configure mtp head from norm.',
)
def _sel(raw: str) -> int:
    v = int(raw.strip() or 0)
    return -1 if v == 1 else (24 if v == 2 else max(v - 100, 0) if v > 100 else 0)

MTP_Q36_DRAFT_SAMPLER = define(
    "VLLM_Q36_MTP_Q36_DRAFT_SAMPLER",
    'Configure mtp q36 draft sampler.',
    default=0,
    parse=_sel,
)

@functools.cache
def mtp_tail2_flags() -> tuple[bool, bool, bool, bool]:

    return bool(MTP_GATHER3), bool(MTP_STORE_ONCE), bool(MTP_META), bool(MTP_HEAD_FROM_NORM)

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

MTP_PREP_RIDER = define(
    "VLLM_Q36_MTP_PREP_RIDER",
    'Configure mtp prep rider.',
)
MTP_PREP_SPL = define(
    "VLLM_Q36_MTP_PREP_SPL",
    'Configure mtp prep spl.',
    default=0,
    parse=_int,
)
MTP_BEGIN = define(
    "VLLM_Q36_MTP_BEGIN",
    "first MTP pass (needs VLLM_Q36_MTP_TAIL_FIRST): the drafter's prepare kernel also writes the sampling keys "
    "(sample_src_positions = last position + 1) and copies the target hidden rows into the drafter's hidden buffer "
    "(q36 mtp_begin: one kernel before the first pass) instead of first_src_positions + a memcpy. Same values",
)
MTP_TRANSITION = define(
    "VLLM_Q36_MTP_TRANSITION",
    "fused draft decode (needs VLLM_Q36_MTP_META): the decode-input prep after the first pass also writes pass 1's "
    "slot mappings, every later pass's slots and the pass counter (q36 mtp_meta in mtp_begin), so the draft decode "
    "graph starts with the MTP forward (one launch fewer). Same values",
)

MTP_SELECT_ADVANCE = define(
    "VLLM_Q36_MTP_SELECT_ADVANCE",
    "fused draft decode with the native draft sampler (needs VLLM_Q36_MTP_META): each pass's end (the draft token "
    "store, the next pass's slots, sampling key, input id, position, KV length, hidden input row and pass counter: "
    "fix/mtp-tail-2's advance_meta) is done by the draft select kernel once the row's draft is known (q36 mtp_pass: "
    "kernels only, no per-pass glue); the sampler reads its pass from a per-pass constant. Same values",
)

@functools.cache
def mtp_tail3_flags() -> tuple[bool, int, bool, bool, bool]:

    spl = int(MTP_PREP_SPL.get())
    return (bool(MTP_PREP_RIDER), (spl if spl in (1, 2, 4) else 0), bool(MTP_BEGIN), bool(MTP_TRANSITION),
            bool(MTP_SELECT_ADVANCE))

def mtp_prep_mode() -> int:

    ride, spl, _, _, _ = mtp_tail3_flags()
    return (1 if ride else 0) | (spl << 4)

MTP_DRAFT_LOOP = define(
    "VLLM_Q36_MTP_DRAFT_LOOP",
    'Configure mtp draft loop.',
)

@functools.cache
def q36_draft_sampler_rows() -> int:

    return int(MTP_Q36_DRAFT_SAMPLER.get())

@functools.cache
def draft_loop_flag() -> bool:

    return bool(MTP_DRAFT_LOOP)
