# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

KF_EARLY = define(
    "VLLM_Q36_W3_KF_EARLY",
    "mixed / prefill steps: start the KF prefill plan (C++ planner, GIL released) on its worker thread right after "
    "the batch order is known in execute_model, so it runs beside the rest of the step's host prep instead of at the "
    "first attention layer (q36 prepare: the plan is ready when the step is enqueued). Same plan (the planner is a "
    "pure function of the prefill rows' lengths; plan() takes the early result only for equal lists)",
)
FUSED_WRITES = define(
    "VLLM_Q36_W3_FUSED_WRITES",
    'Configure w3 fused writes.',
)
ATTN_PREPARED = define(
    "VLLM_Q36_W3_ATTN_PREPARED",
    "mixed / prefill steps on the lean attention path (VLLM_Q36_MIXED_ATTN_LEAN): the step's decode launch "
    "(trtllm-gen) and KF launch arguments prepared once at the step's first attention layer; each later layer only "
    "swaps its q / kv / out and calls the same kernels (FlashInfer's per-call checks and torch's current-stream "
    "lookups run once per step, not once per layer). Same kernels, same arguments",
)
LATE_ADMIT_PF = define(
    "VLLM_Q36_W3_LATE_ADMIT_PF",
    "VLLM_Q36_LATE_ADMIT estimates for a fast mixed launch: launch_mixed by decode-row bucket x prefill-token bucket, "
    "the hold sized for the bucket that covers VLLM_Q36_W3_LATE_ADMIT_PF_PCT of recent graph-range admissions (and "
    "their launch-error quantile; eager admissions above 8,192 tokens are the accepted tail); the decode period of a "
    "bucket as the 20th percentile of its last 64 intervals, sampled only between two decode-only results with the "
    "whole step queued before the first. Needed with the w3 host flags: with ttft-2's EMA period a faster mixed "
    "launch lets intervals after mixed results into the estimate (replay: C1024 holds overshoot, GPU idle 13%)",
)

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

LATE_ADMIT_PF_PCT = define(
    "VLLM_Q36_W3_LATE_ADMIT_PF_PCT",
    "with VLLM_Q36_W3_LATE_ADMIT_PF: the share of recent graph-range admissions (by prefill tokens) the hold's launch "
    "estimate covers, percent (0 = 90)",
    default=0,
    parse=_int,
)
