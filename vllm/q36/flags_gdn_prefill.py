# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _force(raw: str) -> str:
    v = raw.strip().lower()
    if v and v not in ("chunked", "fi1", "fi2") and not (v.startswith("cp") and v[2:] in ("3", "4", "5", "6")):
        raise ValueError("use chunked, fi1, fi2 or cp3..cp6 (empty: q36's select_prefill)")
    return v

GDN_PREFILL_Q36 = define(
    "VLLM_Q36_GDN_PREFILL_Q36",
    'Configure gdn prefill q36.',
)
GDN_PREFILL_Q36_FI = define(
    "VLLM_Q36_GDN_PREFILL_Q36_FI",
    "with VLLM_Q36_GDN_PREFILL_Q36: allow the FlashInfer tactics (q36's CuTe DSL kernel, JIT-compiled from "
    "vllm/q36/gdn_prefill/fi_chunked); off = q36's chunk passes for every call (what q36k does without its CuTe set)",
    default=True,
)
GDN_PREFILL_Q36_CP = define(
    "VLLM_Q36_GDN_PREFILL_Q36_CP",
    "with VLLM_Q36_GDN_PREFILL_Q36: allow the context-parallel tactic (one long sequence; q36 default on)",
    default=True,
)
GDN_PREFILL_Q36_GRAPH = define(
    "VLLM_Q36_GDN_PREFILL_Q36_GRAPH",
    "with VLLM_Q36_GDN_PREFILL_Q36 and VLLM_Q36_MIXED_GRAPH_GDN: q36's prefill also inside the mixed steps' CUDA graphs "
    "(16 prefill rows; both FlashInfer forms in their live-count form, the step's choice gets the rows, the other an "
    "empty launch); off = graph-mode steps keep FlashInfer 0.7.6's chain, only eager steps take q36's",
    default=True,
)
GDN_PREFILL_Q36_GRAPH_FI2 = define(
    "VLLM_Q36_GDN_PREFILL_Q36_GRAPH_FI2",
    'Configure gdn prefill q36 graph fi2.',
    default=True,
)
GDN_PREFILL_Q36_MX = define(
    "VLLM_Q36_GDN_PREFILL_Q36_MX",
    "with VLLM_Q36_GDN_PREFILL_Q36 (+ _GRAPH) and gdn-glue's VLLM_Q36_GDN_MIXED_MXFP8_EPI: the q36 chain's gated norm "
    "writes out_proj's MXFP8 input in graph-mode mixed steps (q36's prefill `quant` output; the vendored "
    "gated_norm_kernel<2, U> through the o-row map, bitwise act_quant of the bf16 norm); off = the chain writes bf16 "
    "and those steps skip the MXFP8 epilogue (out_proj quantizes)",
    default=True,
)
GDN_PREFILL_Q36_EAGER_MX = define(
    "VLLM_Q36_GDN_PREFILL_Q36_EAGER_MX",
    "with VLLM_Q36_GDN_PREFILL_Q36 and gdn-glue's VLLM_Q36_GDN_MIXED_MXFP8_EPI: eager mixed steps (outside the mixed "
    "graphs: >= 8,192 tokens, > 16 prefill rows, other refusals; fully eager forward) write out_proj's MXFP8 input "
    "from the q36 decode (spec rows) and the q36 chain's gated norm (prefill rows), as the graph-mode cores do (GG-08, "
    "q36's `quant`); off = bf16 core output and out_proj's act_quant over the step's rows. Bitwise the same input to "
    "out_proj (both round to bf16 first)",
)
GDN_PREFILL_Q36_FORCE = define(
    "VLLM_Q36_GDN_PREFILL_Q36_FORCE",
    "test / A-B: force one tactic of q36's prefill (chunked, fi1, fi2, cp3..cp6; a tactic that does not apply falls "
    "back as q36k prefill_force_tactic does); empty = select_prefill",
    default="",
    parse=_force,
)
