# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

TP4_WAKE = define(
    "VLLM_Q36_R4_TP4_WAKE",
    "TP4 steady decode burst exits on arrival: EngineCore creates a POSIX SHM 'TP line'; its input thread marks it "
    "on every input (the TP1 in-process wake's events); rank 0 reads it after each step and publishes the step's "
    "continue/exit decision in the line's mailbox, which every rank reads before launching the next step, so all "
    "ranks stop at the same step (q36 tp.rs rank mailbox). No vllm-rs change; the early-verify ring stays off. "
    "Runtime only, outputs unchanged",
)
TP4_BURST_CAP = define(
    "VLLM_Q36_R4_TP4_BURST_CAP",
    'Configure r4 tp4 burst cap.',
    default=0,
    parse=_int,
)
TP4_TOKEN_CHECK = define(
    "VLLM_Q36_R4_TP4_TOKEN_CHECK",
    "TP4 steady decode burst: every rank compares its sampled tokens (and its stop decision) with rank 0's in the "
    "TP line mailbox at every step; a divergence ends the burst on all ranks at the next step with exit reason 7 and "
    "the EngineCore raises (q36 b5ff8ab, tp.rs ensure!(a.tokens == b.tokens)). Safety check, outputs unchanged",
)
BURST_NP_RECONCILE = define(
    "VLLM_Q36_R4_BURST_NP_RECONCILE",
    "TP4 steady decode burst: build the intermediate steps' per-request token lists and spec-decode counters with "
    "numpy instead of nested Python loops (same lists and counts, less host time per return to Python)",
)
STEADY_DRY = define(
    "VLLM_Q36_R4_STEADY_DRY",
    "measurement only (never in a recipe): with VLLM_Q36_STEADY_DECODE_LOOP on, keep its scheduling (mode 1: no batch "
    "queue; mode 2: drain to depth 1 for pure decode) but decline every TP1 C++ burst, so an agreement A/B isolates the "
    "C++ loop from the scheduling mode",
)
