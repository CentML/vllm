# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

KF_GIL = define(
    "VLLM_Q36_R5_KF_GIL",
    'Configure r5 kf gil.',
)
