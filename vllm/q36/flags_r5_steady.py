# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _str(raw: str) -> str:
    return raw.strip()

STEP_DIFF = define(
    "VLLM_Q36_R5_STEP_DIFF",
    "debug only (never in a recipe): S0 step-input snapshot diff. Value = output JSONL path. At every whole-step "
    "replay the worker synchronizes, snapshots every small live CUDA / pinned-host storage (model weights, KV cache "
    "and GDN state excluded by size / parameter identity) right after the replay and again right before the next "
    "replay, and logs every storage the between-graph work (stock prep, or the F prep) changed, with names and the "
    "first differing elements. Same outputs (only synchronizes); slow",
    default="",
    parse=_str,
)
STEP_DIFF_STEPS = define(
    "VLLM_Q36_R5_STEP_DIFF_STEPS",
    "debug only: with VLLM_Q36_R5_STEP_DIFF, compare at most this many replays (0 = 400)",
    default=0,
    parse=lambda raw: int(raw.strip()),
)
GRAPH_PREP = define(
    "VLLM_Q36_R5_GRAPH_PREP",
    'Configure r5 graph prep.',
)
GRAPH_PREP_CHECK = define(
    "VLLM_Q36_R5_GRAPH_PREP_CHECK",
    "debug only (never in a recipe): with VLLM_Q36_R5_STEP_DIFF, run the stock prep on every step and, at each steady "
    "replay, also the one-kernel prep from the same pre-step state, and log every storage where the two differ "
    "(event 'check'); the replay then uses the stock state. Outputs unchanged",
)
STEADY_PREP = define(
    "VLLM_Q36_R5_STEADY_PREP",
    "TP1 C++ steady decode loop (VLLM_Q36_STEADY_DECODE_LOOP): launch the complete steady prep (q36_ops "
    "graph_prep.cuh, the same kernel as VLLM_Q36_R5_GRAPH_PREP) instead of the minimal steady_decode_prep_kernel "
    "before each C++-launched step (fixes the stale accepted counts / mamba offset / captured idx the S0 diff found), "
    "and set the draft-side host value draft_max_seq_len after a burst as the stock replay of the burst's last step "
    "does (from the counts before that step). The TP4 burst is unchanged",
)
TOKEN_OUT = define(
    "VLLM_Q36_R5_TOKEN_OUT",
    "TP1 async EngineCore (step_with_batch_queue): when the step at the head of the batch queue completes a request's "
    "prefill (its first token), schedule the next step as stock, then wait for / update / emit the head step's output "
    "first, and launch the next step at the start of the next engine step. The scheduler calls (schedule k+1, update k, "
    "schedule k+2, ...) and the worker's inputs are the stock ones in the stock order; only the next step's launch moves "
    "after the first token's emission (TTFT -host launch time; the GPU waits for that launch once per admission). "
    "Outputs bitwise unchanged",
)
