# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

GRAPH_PREP_V2 = define(
    "VLLM_Q36_R6T_GRAPH_PREP_V2",
    "TP1 whole-step decode, with VLLM_Q36_R5_GRAPH_PREP on: a FULL uniform-decode step whose batch differs from the "
    "previous whole-step replay's (an admission, a finish, a reorder, or any step after a mixed / stock step) -- no new "
    "KV block, no KV / mamba block boundary within [n-2, n+q] of the host count of any row, a pre-captured graph for "
    "its key -- is prepared by one kernel (q36_ops::host_graph_prep_v2) that writes the complete write set of the stock "
    "prep of such a step (FusedDecodePrep's buffers incl. the gathered / zeroed block-table rows and pad tails, the "
    "mamba align preprocess without a boundary, the accepted batch, the aligned mamba state indices, the kernel block "
    "tables, the GDN builders' staged spec-decode buffers, the replayed graph's captured idx / expanded idx) instead of "
    "FusedDecodePrep + preprocess_state + prepare_attn + _refresh_inputs. Same scheduler, batch, graph and key: "
    "bitwise (VLLM_Q36_R5_GRAPH_PREP_CHECK covers these steps from a pre-prep snapshot). Other steps unchanged",
)
