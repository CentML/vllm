# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

R6_MTP_PREP_H_EARLY = define(
    "VLLM_Q36_R6_MTP_PREP_H_EARLY",
    'Configure r6 mtp prep h early.',
)

R6_MTP_COMMIT_LATE = define(
    "VLLM_Q36_R6_MTP_COMMIT_LATE",
    "VLLM_Q36_R5_MTP_SETUP=1 (the GDN boundary commit on a side branch of the whole-step graph): the side branch is "
    "still forked right after the fused setup launch, but its commit kernel is captured after the first draft pass's "
    "input kernel (vllm/q36/decode_step/mtp_prep.py), so that kernel is the setup's first child in the graph and the "
    "graph keeps the draft chain on the setup's stream (previously the commit, captured first, kept the stream and the "
    "first draft pass took a cross-stream edge, ~1.6 us). Both still depend only on the setup launch; join() launches "
    "a commit still kept. Graph shape only (bitwise)",
)
