# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

def _str(raw: str) -> str:
    return raw.strip()

PDL = define(
    "VLLM_Q36_PDL",
    "PDL launch attribute on q36 kernels (q36_ops Launch::pdl, vllm.q36.launch_graph.pdl for Triton / CuTe DSL / "
    "FlashInfer launches of the port); off = every q36 launch without it (q36's Q36K_PDL=0)",
)

WHOLE_STEP_GRAPH = define(
    "VLLM_Q36_WHOLE_STEP_GRAPH",
    "one CUDA graph per decode-only step: target forward, verify/sampler, post-update, every MTP draft pass and the "
    "result copy (host-polled event node); stock execution for steps it cannot take",
)
EARLY_RESULT = define(
    "VLLM_Q36_EARLY_RESULT",
    'Configure early result.',
)

GRAPH_PRECAPTURE = define(
    "VLLM_Q36_GRAPH_PRECAPTURE",
    "sampling classes whose whole-step graphs are captured at start (comma list of serving, greedy, filtered, "
    "min-p, all; 'none' = capture on first use only; '' = serving,greedy)",
    default="",
    parse=_str,
)
GRAPH_PRECAPTURE_MAX_B = define(
    "VLLM_Q36_GRAPH_PRECAPTURE_MAX_B",
    "pre-capture every graph key (both parities, every registered KV-split key) of 1..this many decoders "
    "(q36 --graph-precapture-max-b; 0 = 32)",
    default=0,
    parse=_int,
)
GRAPH_PRECAPTURE_EQUAL_MAX_B = define(
    "VLLM_Q36_GRAPH_PRECAPTURE_EQUAL_MAX_B",
    "above PRECAPTURE_MAX_B and up to this many decoders pre-capture the equal-length key only (q36 "
    "--graph-precapture-equal-max-b; 0 = 256, q36's --max-running scale; -1 = max_num_seqs). The larger of the two "
    "bounds every capture (pre-capture or lazy); also bounded by max_num_seqs and GRAPH_MAX_GRAPHS / (2 x classes)",
    default=0,
    parse=_int,
)
GRAPH_NO_LAZY_CAPTURE = define(
    "VLLM_Q36_GRAPH_NO_LAZY_CAPTURE",
    "never capture a whole-step graph inside a serving step: keys missing after pre-capture run stock (default: "
    "capture a key on its second occurrence)",
)
GRAPH_MAX_GRAPHS = define(
    "VLLM_Q36_GRAPH_MAX_GRAPHS",
    "most whole-step graphs kept (pre-captured + lazy); past it, missing keys run stock (0 = 1024)",
    default=0,
    parse=_int,
)
GRAPH_SINGLE_STEP = define(
    "VLLM_Q36_GRAPH_SINGLE_STEP",
    "debug: synchronize the device after every whole-step replay",
)
GRAPH_TIMING = define(
    "VLLM_Q36_GRAPH_TIMING",
    "debug: time every whole-step replay on the GPU (CUDA events) and the step period; reported in stats()",
)
GRAPH_VERIFY = define(
    "VLLM_Q36_GRAPH_VERIFY",
    "debug: check the per-step tensors a whole-step graph treats as constants and the persistent-buffer "
    "assumption at every replay, log each capture's memory and every stock fallback (else once per reason)",
)

GRAPH_AUDIT = define(
    "VLLM_Q36_GRAPH_AUDIT",
    "directory: dump every CUDA graph the process captures (DAG with kernel names and edge types) for the PDL "
    "audit (python -m vllm.q36.launch_graph.audit); empty = off",
    default="",
    parse=_str,
)

KERNEL_PRELOAD = define(
    "VLLM_Q36_KERNEL_PRELOAD",
    "after warm-up and graph capture load every kernel of the q36_ops libraries and the loaded FlashInfer JIT "
    "modules (no lazy CUDA module load inside a serving step; vLLM's own extensions are left lazy)",
)
LAZY_LOAD_MONITOR = define(
    "VLLM_Q36_LAZY_LOAD_MONITOR",
    "after start, log every CUDA graph capture that happens inside a serving step (Triton / CuTe compiles: "
    "nightly's JIT monitor)",
)

STREAM_PRIORITY = define(
    "VLLM_Q36_STREAM_PRIORITY",
    "q36 stream roles and priorities for the port's side streams (vllm.q36.launch_graph.streams): copy and "
    "mixed-step prefill streams high priority, side streams at the main stream's priority (co-residency rule)",
)

RESET_FAST_LAUNCH_GAP = define(
    "VLLM_Q36_RESET_FAST_LAUNCH_GAP",
    "after startup graph capture / serving warmup, run a brief isolated child CUDA context switch to restore "
    "Rubin's fast (~160 ns) inter-kernel CUDA graph launch-gap mode (vllm.q36.launch_graph.launch_gap)",
)
