# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _str(raw: str) -> str:
    return raw.strip()

MTP_FC = define(
    "VLLM_Q36_BF16_MTP_FC",
    "MTP fc (BF16 [m, 4096] x [2048, 4096]^T) above 24 rows on the bf16_gemm band table (first draft pass over 6B / "
    "P + 6B rows, passes 2-5 over B rows); q36: gemm::bf16 above MTP_FC_SKINNY_MAX_T",
)
ROUTER = define(
    "VLLM_Q36_BF16_ROUTER",
    'Configure bf16 router.',
)
INPROJ_BA = define(
    "VLLM_Q36_BF16_INPROJ_BA",
    "GDN in_proj_ba (BF16 [m, 2048] x [64, 2048]^T) above 24 rows on the bf16_gemm band table (side stream beside "
    "qkvz in captured forwards, serial elsewhere); q36: gemm::bf16 above BA_SKINNY_MAX_T",
)
PDL = define(
    "VLLM_Q36_BF16_GEMM_PDL",
    "launch the table's CuTe DSL bands with programmatic dependent launch (q36: every launch; as they were tuned)",
)
ROUNDING = define(
    "VLLM_Q36_BF16_GEMM_ROUNDING",
    "allow table bands whose outputs differ from the stock call by bf16 rounding: q36's split-K CuTe tactics (t64x32 "
    "k3 / t128x48 k2: in-cluster split-K, deterministic) and unsplit tactics at row counts where cuBLAS's own pick sums "
    "in another order (it splits K at some m). Off (default): bitwise mode, split-K tactics excluded and every other "
    "non-stock band verified bitwise equal to the stock call at bind, per row count (random operands), running stock "
    "where it is not: greedy outputs are those of the flags off",
)
TABLE = define(
    "VLLM_Q36_BF16_GEMM_TABLE",
    "override of the bf16_gemm tables for A/B: ';'-separated <gemm>=<max_m>:<tactic>,... entries (gemm: mtp_fc, "
    "router, in_proj_ba; tactic: 'stock', 'q36' (q36's BF16_SHIPPED pick), a q36 CuTe tactic name, 'lt' or "
    "'lt:<128 hex digits>'; max_m 0 = unbounded), e.g. 'router=0:q36'; a gemm not named keeps its default table "
    "(the VR200-measured table on Vera Rubin GPUs, else the shipped default table)",
    default="",
    parse=_str,
)
