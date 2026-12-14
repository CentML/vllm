# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _form(raw: str) -> str:
    v = raw.strip().lower()
    if v in ("", "0", "off", "false"):
        return ""
    if v in ("1", "on", "true"):
        return "span"
    if v not in ("q36", "span"):
        raise ValueError("use q36 or span (1 = span; empty / 0 = off)")
    return v

GDN_PF_GRAPH_FORM = define(
    "VLLM_Q36_GDN_PF_GRAPH_FORM",
    'Configure gdn pf graph form.',
    default="",
    parse=_form,
)
MIXED_GDN_DEC_CAP = define(
    "VLLM_Q36_MIXED_GDN_DEC_CAP",
    'Configure mixed gdn dec cap.',
)
