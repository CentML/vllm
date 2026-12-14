# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

from vllm.q36 import flags as qflags
from vllm.q36.gdn import ops as gops

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

_RUNTIME: Q36GdnRuntime | None = None

def decode_enabled() -> bool:
    return bool(qflags.get("VLLM_Q36_GDN_DECODE"))

def get_runtime() -> Q36GdnRuntime | None:
    return _RUNTIME

def layer_supported(layer: Any) -> str | None:

    from vllm.q36.tp4 import runtime as tp4_rt

    is_tp4 = layer.tp_size == 4 and tp4_rt.gdn_enabled()
    if layer.tp_size != 1 and not is_tp4:
        return "tensor parallel > 1 (q36 kernels hard-code 16 k / 32 v heads; set VLLM_Q36_TP4_GDN=1 for TP4)"
    if layer.gqa_interleaved_layout:
        return "interleaved qkvz layout (Qwen3-Next)"
    if (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim, layer.conv_kernel_size) != (
        16, 32, 128, 128, 4
    ):
        return "dims other than Qwen3.6 (16 k heads, 32 v heads, 128, conv 4)"
    if layer.hidden_size != gops.HIDDEN:
        return "hidden size != 2048"
    if layer.speculative_config is None or not (1 <= layer.num_spec <= 5):
        return "needs MTP spec decode with 1..5 drafts"
    if layer.use_replayssm:
        return "vLLM's own ReplaySSM (--use-replayssm) is on"
    if layer.beta_scale != 1.0 or layer.activation != "silu" or layer.norm.activation != "silu":
        return "scaled beta or non-SiLU activations"
    if tuple(layer.get_state_dtype()[:2]) != (torch.bfloat16, torch.bfloat16):
        return f"conv / ssm state dtypes {layer.get_state_dtype()[:2]} (q36 keeps both in bf16)"
    return None

class Q36GdnRuntime:

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        sched = vllm_config.scheduler_config
        cache = vllm_config.cache_config
        self.device = device
        self.max_reqs = sched.max_num_seqs
        self.nreq = self.max_reqs + 1
        self.dummy_rslot = self.max_reqs
        z = lambda n: torch.zeros(n, dtype=torch.int32, device=device)  # noqa: E731

        self.counters = torch.zeros(3, self.nreq, dtype=torch.int32, device=device)
        self.n_commit, self.ring_len, self.decoded = self.counters[0], self.counters[1], self.counters[2]
        self.zero_positions = z(max(sched.max_num_batched_tokens, 1) + 64)
        self.commit_table = z(self.max_reqs * gops.COMMIT_ENTRY_INTS).view(self.max_reqs, gops.COMMIT_ENTRY_INTS)
        self.commit_count = z(2)
        self.layers: list[Any] = []
        self.prefix_caching = bool(cache.enable_prefix_caching)
        self.block: int = 0
        from vllm.q36.tp4 import runtime as tp4_rt

        self.is_tp4 = tp4_rt.gdn_enabled()
        self.hk = 4 if self.is_tp4 else 16
        self.hv = 8 if self.is_tp4 else 32
        self.conv_dim = 2048 if self.is_tp4 else gops.CONV_DIM
        self.ba_dim = 16 if self.is_tp4 else gops.BA_DIM
        self.pend_bytes = (8 * 5440) if self.is_tp4 else gops.PEND_BYTES
        self.param_bytes = (4 * 2048 * 2 + 8 * 4 * 2 + 128 * 4) if self.is_tp4 else gops.PARAM_BYTES
        props = torch.cuda.get_device_properties(device)
        self.sms = props.multi_processor_count
        one_wave = min(max(2 * self.sms // self.hk, 1), 26)
        qkvz_ctas = 24 if self.is_tp4 else 96
        sm_per_seq = self.hk * 4
        small_rule = min(max(-(-max(self.sms - qkvz_ctas, 0) // sm_per_seq), 1), one_wave)
        self.fold_max = qflags.get("VLLM_Q36_GDN_FOLD_MAX") or one_wave
        self.small_max = qflags.get("VLLM_Q36_GDN_SMALL_MAX") or small_rule
        self.use_fold = bool(qflags.get("VLLM_Q36_GDN_BA_FOLD"))
        self.use_small = bool(qflags.get("VLLM_Q36_GDN_SMALL"))
        self.use_prefetch = bool(qflags.get("VLLM_Q36_GDN_PREFETCH"))
        self.pdl = bool(qflags.get("VLLM_Q36_GDN_PDL"))
        self.max_q = 0
        self.layer_table: torch.Tensor | None = None
        self.group_table: torch.Tensor | None = None
        self._table_key: tuple | None = None
        self._group_of: dict[str, int] = {}
        self._block_tables: dict[int, torch.Tensor] = {}
        self.side = torch.cuda.Stream(device=device, priority=0)
        self.use_mixed_fork = bool(qflags.get("VLLM_Q36_GDN_MIXED_FORK"))

        self.use_mxfp8_out = bool(qflags.get("VLLM_Q36_GDN_MXFP8_OUT"))

        self.use_ba_overlap = bool(qflags.get("VLLM_Q36_GDN_BA_OVERLAP"))
        self.use_mixed_mx = bool(qflags.get("VLLM_Q36_GDN_MIXED_MXFP8_EPI"))
        self.glue_stats = {"ba_overlap": 0, "ba_serial": 0, "mixed_mx": 0}

        lo, hi = torch.cuda.Stream.priority_range()
        self.pf = torch.cuda.Stream(device=device, priority=hi)
        self.pf_fork = torch.cuda.Event()
        self.pf_join = torch.cuda.Event()
        self.prefetch_pending: Any = None

        self.pf_late = self.use_prefetch and bool(qflags.get("VLLM_Q36_GDN_PF_LATE")) and _moe_joins_side()
        if self.use_prefetch and bool(qflags.get("VLLM_Q36_GDN_PF_LATE")) and not self.pf_late:
            logger.warning("VLLM_Q36_GDN_PF_LATE needs the q36 MoE (VLLM_Q36_MOE_ROUTER) to join the side stream: off")
        self.mx_lowb = self.use_mxfp8_out and bool(qflags.get("VLLM_Q36_GDN_MX_LOWB"))
        self.mx_late = int(qflags.get("VLLM_Q36_GDN_MX_LATE_TRIGGER")) if self.mx_lowb else 0
        self.advance_side = bool(qflags.get("VLLM_Q36_GDN_ADVANCE_SIDE")) and _moe_joins_side()
        self.stats = {"decode_calls": 0, "mixed_calls": 0, "commits_launched": 0}
        logger.info(
            "q36 GDN decode on: %d request slots, SMs %d, small <= %s, fold <= %s, prefetch %s, PDL %s, MXFP8 out %s, "
            "ba overlap (any rows) %s, mixed MXFP8 epilogue %s, prefetch on the MoE side stream %s, MXFP8 out <= 32 "
            "rows %s (late trigger %s), ring advance on the side stream %s",
            self.nreq, self.sms, self.small_max if self.use_small else "off",
            self.fold_max if self.use_fold else "off", self.use_prefetch, self.pdl, self.use_mxfp8_out,
            self.use_ba_overlap, self.use_mixed_mx, self.pf_late, self.mx_lowb, self.mx_late, self.advance_side,
        )

    def register_layer(self, layer: Any) -> None:

        layer._q36_pend = torch.zeros(self.nreq, self.pend_bytes, dtype=torch.uint8, device=self.device)
        layer._q36_params = torch.zeros(self.param_bytes, dtype=torch.uint8, device=self.device)
        layer._q36_prepared = False

        object.__setattr__(layer, "_q36_next", None)
        layer._q36_last = False
        layer._q36_index = len(self.layers)
        layer._q36_prefetch_done = torch.cuda.Event()
        layer._q36_conv_done = torch.cuda.Event() if qflags.get("VLLM_Q36_GDN_MIXED_FORK") else None
        layer._q36_fork = torch.cuda.Event()
        self.layers.append(layer)
        self.max_q = layer.num_spec + 1
        for i, lyr in enumerate(self.layers):
            object.__setattr__(lyr, "_q36_next", self.layers[i + 1] if i + 1 < len(self.layers) else None)
            lyr._q36_last = i + 1 == len(self.layers)

    def prepare(self, layer: Any) -> None:

        if layer._q36_prepared:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("q36 GDN params must be prepared before CUDA graph capture")
        if self.is_tp4:
            from vllm.q36.tp4.sampler import ensure_tp4_ops

            ensure_tp4_ops(required=True)
            torch.ops.q36_ops.tp4_gdn_prepare_layer(
                layer._q36_params,
                layer.conv1d.weight.to(torch.bfloat16).contiguous(),
                layer.A_log.to(torch.bfloat16).contiguous(),
                layer.dt_bias.to(torch.bfloat16).contiguous(),
                layer.norm.weight.to(torch.bfloat16).contiguous(),
            )
        else:
            gops.prepare_layer(
                layer._q36_params, layer.conv1d.weight, layer.A_log, layer.dt_bias, layer.norm.weight
            )
        w = layer.in_proj_ba.weight
        if w.dtype != torch.bfloat16 or w.shape != (self.ba_dim, gops.HIDDEN) or not w.is_contiguous():
            raise ValueError(f"q36 GDN in_proj_ba fold needs a contiguous bf16 [{self.ba_dim}, 2048] weight, got {w.shape}")
        layer._q36_prepared = True

    def bind(self, kv_cache_config: Any, block_tables: dict[int, torch.Tensor], block_size: int) -> None:

        names = {lyr.prefix: lyr for lyr in self.layers}
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                if name in names:
                    self._group_of[name] = gid
        missing = [n for n in names if n not in self._group_of]
        if missing:
            raise ValueError(f"q36 GDN layers in no KV-cache group: {missing[:3]}")
        self._block_tables = dict(block_tables)
        self.block = block_size if self.prefix_caching else 0
        if self.block:
            logger.info("q36 GDN: boundary commits at %d-token mamba blocks", self.block)

    def _tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(
            (lyr.kv_cache[1].data_ptr(), lyr.kv_cache[1].stride(0), lyr.kv_cache[0].data_ptr(),
             lyr.kv_cache[0].stride(0))
            for lyr in self.layers
        ) + tuple((g, bt.data_ptr(), bt.stride(0)) for g, bt in sorted(self._block_tables.items()))
        if key != self._table_key:
            gids = sorted(set(self._group_of.values()))
            gpos = {g: i for i, g in enumerate(gids)}
            rows = []
            for lyr in self.layers:
                ssm, conv = lyr.kv_cache[1], lyr.kv_cache[0]
                rows.append([ssm.data_ptr(), ssm.stride(0), conv.data_ptr(), conv.stride(0), lyr._q36_pend.data_ptr(),
                             lyr._q36_pend.stride(0), gpos[self._group_of[lyr.prefix]], 0])
            self.layer_table = torch.tensor(rows, dtype=torch.int64, device=self.device)
            self.group_table = torch.tensor(
                [[self._block_tables[g].data_ptr(), self._block_tables[g].stride(0)] for g in gids],
                dtype=torch.int64, device=self.device,
            )
            self._table_key = key
        assert self.layer_table is not None and self.group_table is not None
        return self.layer_table, self.group_table

    def reset_request(self, req_index: int) -> None:

        self.counters[:, req_index].zero_()

    def end_step(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed: torch.Tensor | None,
        state_col: torch.Tensor | None,
    ) -> None:
        rows = idx_mapping.shape[0]
        if rows == 0:
            return
        sampled_t = None if isinstance(num_sampled, int) else num_sampled
        if sampled_t is not None and sampled_t.dtype != torch.int32:
            sampled_t = sampled_t.to(torch.int32)
        block = self.block if (num_computed is not None and state_col is not None) else 0
        nc = num_computed
        if nc is not None and nc.dtype != torch.int32:
            nc = nc.to(torch.int32)

        lazy = idx_mapping.dtype != torch.int32 and r6f_publish_i64()
        idx = idx_mapping if (lazy or idx_mapping.dtype == torch.int32) else idx_mapping.to(torch.int32)

        def _publish():
            gops.publish(
                self.n_commit, self.ring_len, self.decoded, idx_mapping.to(torch.int32) if lazy else idx, sampled_t,
                num_sampled if isinstance(num_sampled, int) else 0, nc if block else None,
                state_col if block else None, self.commit_table, self.commit_count, rows, block,
            )

        commit = None
        if block:
            lt, gt = self._tables()

            def commit():
                gops.commit_all(lt, gt, self.commit_table, self.commit_count, len(self.layers), block, self.sms)

            self.stats["commits_launched"] += 1

        from vllm.q36.mtp_tail2 import setup as _r5_setup

        if _r5_setup.pending() is not None and _r5_setup.defer_publish(
            publish_args(self, idx, sampled_t, nc if block else None, state_col if block else None, rows, block),
            _publish, commit,
        ):
            if lazy:
                from vllm.q36.mixed_step.r6f_log import once

                once("pub", "publish_i64: the fused MTP setup reads the int64 idx_mapping (no int32 cast in the step)")
            return
        _publish()
        if commit is not None:
            commit()

_R6F_PUB_I64: list = []

def r6f_publish_i64() -> bool:

    if not _R6F_PUB_I64:
        from vllm.q36.flags_r6f_prefill2 import R6F_PREFILL2_PUBLISH_I64

        _R6F_PUB_I64.append(bool(R6F_PREFILL2_PUBLISH_I64))
    return _R6F_PUB_I64[0]

def publish_args(rt: Any, idx: torch.Tensor, num_sampled: torch.Tensor | None, num_computed: torch.Tensor | None,
                 state_col: torch.Tensor | None, rows: int, block: int) -> dict:

    return dict(n_commit=rt.n_commit, ring_len=rt.ring_len, decoded=rt.decoded, idx=idx, num_sampled=num_sampled,
                num_computed=num_computed, state_col=state_col, table=rt.commit_table, count=rt.commit_count,
                rows=rows, block=block)

def _moe_joins_side() -> bool:

    try:
        from vllm.q36 import flags_moe_gemm as FMG

        return bool(FMG.MOE_ROUTER.get())
    except Exception:  # noqa: BLE001
        return False

def create_runtime(vllm_config: VllmConfig, device: torch.device) -> Q36GdnRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        gops.ensure()
        _RUNTIME = Q36GdnRuntime(vllm_config, device)
    return _RUNTIME
