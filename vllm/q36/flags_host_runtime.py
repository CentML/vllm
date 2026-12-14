# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

SPIN_WAIT = define(
    "VLLM_Q36_SPIN_WAIT",
    "poll the step-result event (cudaEventQuery + yield, GIL released) instead of a blocking-sync sleep",
)
SPIN_WAIT_US = define(
    "VLLM_Q36_SPIN_WAIT_US",
    "spin budget of VLLM_Q36_SPIN_WAIT in us, then cudaEventSynchronize (0 = spin until done, q36)",
    default=0,
    parse=_int,
)

PREFILL_INTERVAL = define(
    "VLLM_Q36_PREFILL_INTERVAL",
    "q36 load-adaptive prefill interval: with D decoders prefill every clamp(1 + min(D, 2*peak - D) / 12, 1, 8)-th step",
)

PREFILL_INTERVAL_PER_DECODERS = define(
    "VLLM_Q36_PREFILL_INTERVAL_PER_DECODERS", "decoders per extra interval step (0 = q36 default 12)", default=0,
    parse=_int,
)
PREFILL_INTERVAL_MAX = define(
    "VLLM_Q36_PREFILL_INTERVAL_MAX", "upper bound of the adaptive prefill interval (0 = q36 default 8)", default=0,
    parse=_int,
)
PREFILL_INTERVAL_PEAK = define(
    "VLLM_Q36_PREFILL_INTERVAL_PEAK",
    "decoders where the interval peaks, back to 1 at twice this (0 = q36 default 80; -1 = no fall-off)",
    default=0,
    parse=_int,
)
SCHED_LIMITS = define(
    "VLLM_Q36_SCHED_LIMITS",
    "q36 scheduler limits where not given on the command line: --max-num-seqs = VLLM_Q36_MAX_RUNNING (192), "
    "--max-num-batched-tokens = 32768 - max running (q36 --max-running / --max-step-tokens defaults)",
)
MAX_RUNNING = define(
    "VLLM_Q36_MAX_RUNNING",
    'Configure max running.',
    default=0,
    parse=_int,
)
DECODE_LONGEST_FIRST = define(
    "VLLM_Q36_DECODE_LONGEST_FIRST",
    "order the uniform decode rows of a step by KV length, longest first (q36 executor; LPT packing of split-KV CTAs)",
)

LATE_SCHEDULE = define(
    "VLLM_Q36_LATE_SCHEDULE",
    'Configure late schedule.',
)
LATE_SCHEDULE_MARGIN_US = define(
    "VLLM_Q36_LATE_SCHEDULE_MARGIN_US",
    "VLLM_Q36_LATE_SCHEDULE: GPU work (us) left in the queue when the held schedule() starts a mixed-step launch "
    "(0 = 500)",
    default=0,
    parse=_int,
)
LATE_SCHEDULE_SAFETY_PCT = define(
    "VLLM_Q36_LATE_SCHEDULE_SAFETY_PCT",
    "VLLM_Q36_LATE_SCHEDULE: the in-flight step's GPU period is taken as this percentage of its measured EMA, the "
    "mixed-step launch as 100 + (100 - this) percent of its EMA (0 = 85)",
    default=0,
    parse=_int,
)

LATE_ADMIT = define(
    "VLLM_Q36_LATE_ADMIT",
    'Configure late admit.',
)
LATE_ADMIT_MARGIN_US = define(
    "VLLM_Q36_LATE_ADMIT_MARGIN_US",
    "VLLM_Q36_LATE_ADMIT: fixed margin (us) on top of the error quantiles (0 = 300)",
    default=0,
    parse=_int,
)
LATE_ADMIT_QUANTILE_PCT = define(
    "VLLM_Q36_LATE_ADMIT_QUANTILE_PCT",
    "VLLM_Q36_LATE_ADMIT: quantile (percent) of the recent period over-prediction and launch under-prediction errors "
    "subtracted from the deadline (0 = 90)",
    default=0,
    parse=_int,
)
LATE_ADMIT_TAIL_US = define(
    "VLLM_Q36_LATE_ADMIT_TAIL_US",
    "VLLM_Q36_LATE_ADMIT: GPU work assumed after a decode-only step's result event (the MTP draft passes run after "
    "it): this many us + 2 us per decode row (0 = 400; -1 = none)",
    default=0,
    parse=_int,
)

FUSED_DECODE_PREP = define(
    "VLLM_Q36_FUSED_DECODE_PREP",
    "uniform decode steps: build positions, seq lens, input ids, logits indices, block tables and slot mappings in one "
    "kernel (q36: step metadata at captured addresses, one launch before the graph)",
)

STEADY_DECODE_LOOP = define(
    "VLLM_Q36_STEADY_DECODE_LOOP",
    "GIL-released C++ steady-state decode burst loop over whole-step CUDA graphs (0=off, 1=depth-1, 2=hybrid)",
    default=0,
    parse=_int,
)
STEADY_DECODE_MAX_BURST = define(
    "VLLM_Q36_STEADY_DECODE_MAX_BURST",
    "VLLM_Q36_STEADY_DECODE_LOOP: max consecutive decode steps per C++ burst (0 = 128)",
    default=128,
    parse=_int,
)
EARLY_VERIFY_SHM = define(
    "VLLM_Q36_EARLY_VERIFY_SHM",
    "lock-free POSIX SHM SPSC early-verify token ring + 1-byte atomic wake flag between EngineCore and vllm-rs",
)

STEP_TRACE = define(
    "VLLM_Q36_STEP_TRACE",
    "write a per-step CSV (host phases, GPU span and idle gap, composition) to this path ('' = off; q36 --step-trace)",
    default="",
    parse=lambda raw: raw.strip(),
)
