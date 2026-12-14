# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

TP4_DRAFT_EX = define(
    "VLLM_Q36_TP4_DRAFT_EX",
    "TP4 draft passes (vllm/q36/mtp_sampler/integration.py Q36MtpSampler.draft, q36_ops::tp4_sample_draft_ex): "
    "draft_tp reads vLLM's int64 idx_mapping / positions as they are and writes the drafts as int64 itself (no "
    ".to(int32) x2 / .to(int64) elementwise launches per pass), and takes VLLM_Q36_MTP_DRAFT_LOOP's in-place output "
    "and riders (first pass: the hidden-row copy; last pass: the per-request draft store) so that the round-3 draft "
    "loop runs at TP4 (no first epilogue / transition / advance_meta / store_drafts). Same drafts, laws and keys: "
    "bitwise the same outputs (launch count and bookkeeping only)",
)
TP4_RANK_CPUS = define(
    "VLLM_Q36_TP4_RANK_CPUS",
    "TP4 workers (vllm/q36/tp4/affinity.py, at TP4 comm init): each rank's worker process pins all its threads to its "
    "own GPU's share of the CPUs it may use (the GPU's NUMA node from sysfs; whole cores of the process's affinity on "
    "that node, split evenly in device order among the engine's GPUs there: the launcher's per-GPU worker set) instead "
    "of the union of the four GPUs' sets the C4 launcher gives the engine (q36 --rank-cpus, omp/tp4 da18524). Runtime "
    "placement only (outputs unchanged); disclose the CPU placement",
)
TP4_VERIFY_EX = define(
    "VLLM_Q36_TP4_VERIFY_EX",
    "TP4 verify (vllm/q36/mtp_sampler/integration.py verify_tp4, q36_ops::tp4_sample_verify_ex): the verify kernels "
    "read vLLM's int64 idx_mapping and the drafts as a strided view of the step's input_ids (no .to(int32) / "
    ".contiguous() launches before prep_tp), and finalize writes the int64 committed tokens and num_rejected itself "
    "(no .to(int64) / diff / sub / clamp / clone launches after it). Same values: bitwise the same outputs",
)
TP4_FIRST_ROWS = define(
    "VLLM_Q36_TP4_FIRST_ROWS",
    'Configure tp4 first rows.',
)
TP4_STATS_EARLY = define(
    "VLLM_Q36_TP4_STATS_EARLY",
    "TP4 whole-step graphs (vllm/q36/decode_step/mtp_tail.py, with VLLM_Q36_MTP_TAIL_STATS and "
    "VLLM_Q36_GRAPH_EARLY_COPIES): the per-request drafted / verified draft counts (spec-decode metrics; they read only "
    "the step's inputs and the previous step's draft store) run on the graph's head branch, off the post-verify chain, "
    "into persistent buffers. Same values: bitwise the same outputs",
)
