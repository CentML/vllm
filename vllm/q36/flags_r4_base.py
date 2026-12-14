# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

GDN_SMALL_R8C4 = define(
    "VLLM_Q36_GDN_SMALL_R8C4",
    'Configure gdn small r8c4.',
)
NORM_R8C4_CONSUMER = define(
    "VLLM_Q36_NORM_R8C4_CONSUMER",
    'Configure norm r8c4 consumer.',
)
KV4_FIRST_NO_ZERO = define(
    "VLLM_Q36_KV4_FIRST_NO_ZERO",
    "NVFP4 MTP KV first draft pass (vllm/q36/attention_kv/fi_hooks.py forward_layer): skip the output memset while a "
    "whole-step decode graph is captured (v3 72cf89942c: no padded rows inside those graphs, gather3 reads rows[:n]; "
    "one memset node + 2 edges less per step). Bitwise the same outputs. Always on for TP4 attention layers",
)
