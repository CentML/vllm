# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

DRAIN_NOSLEEP = define(
    "VLLM_Q36_R6_BURST_DRAIN_NOSLEEP",
    'Configure r6 burst drain nosleep.',
)
STREAM = define(
    "VLLM_Q36_R6_BURST_STREAM",
    "TP4 C++ burst: hand each continue-step's tokens to the client while the burst runs (rank 0 appends the step's "
    "accepted tokens to a per-burst token log in the TP line; the engine core polls it during the burst RPC and puts "
    "per-step EngineCoreOutputs on the output queue; the final reconcile emits only the rest). Delivery timing only, "
    "token ids / text / usage / finish reason unchanged",
)
STREAM_FINE = define(
    "VLLM_Q36_R6_BURST_STREAM_FINE",
    'Configure r6 burst stream fine.',
)
DRAIN_PREDICT = define(
    "VLLM_Q36_R6_BURST_DRAIN_PREDICT",
    "TP4 steady loop (mode 2): drain the in-flight decode step for a burst only when the step after it can burst: "
    "skipped only if some running request's next base KV b (any acceptance of the in-flight step) has "
    "b + q >= min(next block boundary, attn_kv_bound_bucket(b + q)) for every b, i.e. maybe_run_tp4_burst would "
    "decline it anyway; that step then runs at the stock depth 2. Runtime only",
)
EARLY_WAKE = define(
    "VLLM_Q36_R6_BURST_EARLY_WAKE",
    "TP4 steady loop: the EngineCore input thread also marks the TP line wake as soon as a message is received, "
    "before it decodes the request and computes its prompt block hashes (the stock wake after the input-queue put "
    "stays, so a burst that cleared the early wake still sees the late one). Ends a running burst sooner on an "
    "arrival. Runtime only",
)
def _float(raw: str) -> float:
    return float(raw.strip())

MQ_BUSY_S = define(
    "VLLM_Q36_R6_BURST_MQ_BUSY_S",
    'Configure r6 burst mq busy s.',
    default=0.0,
    parse=_float,
)
TIMING = define(
    "VLLM_Q36_R6_BURST_TIMING",
    "measurement only (never in a recipe): log one line per TP4 burst that ends a request (exit 1 / 2) with its host "
    "timeline (C++ exit on rank 0, worker return, RPC reply, reconcile, update_from_output, output-queue put, and "
    "the put's unix time), to split the time from the last burst step to the client",
)
