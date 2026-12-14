# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

EMBED_FIRST = define(
    "VLLM_Q36_R6_SMALL_EMBED_FIRST",
    'Configure r6 small embed first.',
)
LM_HEAD_TP4 = define(
    "VLLM_Q36_R6_SMALL_LM_HEAD_TP4",
    'Configure r6 small lm head tp4.',
)
LM_HEAD_TP4_PDL = define(
    "VLLM_Q36_R6_SMALL_LM_HEAD_TP4_PDL",
    "with VLLM_Q36_R6_SMALL_LM_HEAD_TP4: launch the CuTe lm_head kernel with programmatic dependent launch (as "
    "VLLM_Q36_LM_HEAD_CUTE_PDL does at TP1). Scheduling only",
)
RANK_NUMA_MIGRATE = define(
    "VLLM_Q36_R6_SMALL_RANK_NUMA_MIGRATE",
    "with VLLM_Q36_TP4_RANK_CPUS (vllm/q36/tp4/affinity.py migrate_to_node): right after a TP4 worker pins itself to "
    "its GPU's NUMA-local CPU share (at TP4 comm init, after model loading), move the worker's memory pages from the "
    "other NUMA nodes to that node (migrate_pages(2)), so the rank's host loop does not run on memory first-touched on "
    "the other node before the pinning. Runtime placement only: no effect on outputs (disclosure: CPU / memory "
    "placement per rank). TP4 only",
)
HEAD_AFTER_L0 = define(
    "VLLM_Q36_R6_SMALL_HEAD_AFTER_L0",
    'Configure r6 small head after l0.',
)
