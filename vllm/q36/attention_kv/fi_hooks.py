# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.q36 import flags_attention_kv as F
from vllm.q36.attention_kv import split_planner

logger = logging.getLogger(__name__)

from vllm.q36 import flags_r4_base as _R4  # noqa: E402

_KV4_FIRST_NO_ZERO = bool(_R4.KV4_FIRST_NO_ZERO)

_sm_override: int | None = None
_installed = False

def _install_sm_override() -> None:
    global _installed
    if _installed:
        return
    import flashinfer.decode as fi_decode

    orig = fi_decode.get_device_sm_count

    def get_device_sm_count(device):  # noqa: ANN001
        return _sm_override if _sm_override is not None else orig(device)

    get_device_sm_count.__wrapped__ = orig  # type: ignore[attr-defined]
    fi_decode.get_device_sm_count = get_device_sm_count
    _installed = True

def set_decode_sm_count(sm_count: int | None) -> None:

    global _sm_override
    _sm_override = sm_count

_KV4_FIRST_FUSED = False

from vllm.q36 import flags_mixed_graphs as _FG  # noqa: E402

_KF_LAZY = bool(_FG.MIXED_KF_LAZY)

class LazyKfPlan:

    __slots__ = ("fn", "args", "res", "done")

    def __init__(self, fn: Any, args: tuple):
        self.fn, self.args, self.res, self.done = fn, args, None, False

    def get(self) -> Any:
        if not self.done:
            self.res = self.fn(*self.args)
            self.done, self.args = True, None
        return self.res

def resolve_kf(plan: Any) -> Any:
    return plan.get() if isinstance(plan, LazyKfPlan) else plan

def _is_gen(plan: Any) -> bool:

    return type(plan).__name__ == "GenPrefill"

class BuilderHooks:

    def __init__(self, builder: Any):
        self.split_planner = bool(F.SPLIT_PLANNER)
        self.split_cap = F.split_cap()
        self.num_qo_heads = int(builder.num_qo_heads)
        self.num_kv_heads = int(builder.num_kv_heads)
        self.head_dim = int(builder.head_dim)
        self.sms = torch.cuda.get_device_properties(builder.device).multi_processor_count
        from vllm import envs

        self.workspace_bytes = int(envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE)
        self.scratch_bytes = max(0, self.workspace_bytes - split_planner.WORKSPACE_HEADER_BYTES)
        self.stats = {"plans": 0, "split": 0, "capped": 0}
        self.kf = self._kf_runtime(builder) if F.KF_PREFILL else None

        from vllm.q36 import flags_decode_residuals as DR

        self.geom = dict(num_qo_heads=self.num_qo_heads, num_kv_heads=self.num_kv_heads, sms=self.sms,
                         cap=self.split_cap)
        self.one_wave = bool(DR.SPLIT_ONE_WAVE)

        self.k8v4_single = F.K8V4.get() == "single" and self._single_geometry(builder)
        self._img = None

        from vllm.q36 import flags_highconc as _HC

        self.prefill_gen = bool(_HC.PREFILL_GEN) and self.k8v4_single

        self.prefill_gen = self.prefill_gen or (bool(_HC.PREFILL_GEN_FP8) and not self.k8v4_single)
        if self.prefill_gen:
            _install_sm_override()
        if self.split_planner:
            _install_sm_override()
            from vllm.q36 import flags_tp4 as FT
            from vllm.q36.tp4 import runtime as tp4_rt

            self.tp4_kv_bound = tp4_rt.attn_enabled() and bool(FT.TP4_ATTN_KV_BOUND) and self.num_kv_heads == 1
            self.max_model_len = int(getattr(builder.vllm_config.model_config, "max_model_len", 262144))
            if self.tp4_kv_bound:
                from vllm.q36.launch_graph import whole_step as _ws

                mml = self.max_model_len

                def _kv_bound_key(ib, _am):
                    mx = int(ib.seq_lens_np[:ib.num_reqs].max(initial=1)) if hasattr(ib, "seq_lens_np") else mml
                    return tp4_rt.attn_kv_bound_bucket(mx, mml)

                _ws.register_key_provider("tp4_kv_bound", _kv_bound_key)
            logger.info(
                "q36 attention-kv: trtllm-gen split planner on (cap %d, %d SMs, %d q / %d kv heads, tp4_kv_bound=%s)",
                self.split_cap,
                self.sms,
                self.num_qo_heads,
                self.num_kv_heads,
                self.tp4_kv_bound,
            )
    @classmethod
    def create(cls, builder: Any) -> BuilderHooks | None:
        if not (F.SPLIT_PLANNER or F.DIE_ATTN or F.KV4_MTP or F.KF_PREFILL or F.K8V4.get()):
            return None
        return cls(builder)

    @staticmethod
    def _single_geometry(builder: Any) -> bool:
        spec = getattr(builder, "kv_cache_spec", None)
        from vllm.q36.attention_kv import k8v4

        ok = (
            int(builder.num_kv_heads) == k8v4.NUM_KV_HEADS
            and int(builder.head_dim) == k8v4.HEAD_DIM
            and int(builder.page_size) == k8v4.PAGE_TOKENS
            and getattr(spec, "state_content_bytes", None) == k8v4.CONTENT_BYTES
        )
        if not ok:
            raise RuntimeError(f"q36 K8V4 single store: FlashInfer builder outside the format (kv heads "
                               f"{builder.num_kv_heads}, head {builder.head_dim}, page {builder.page_size}, spec "
                               f"content {getattr(spec, 'state_content_bytes', None)})")
        dl_max = 8
        if int(builder.reorder_batch_threshold) > dl_max:
            raise RuntimeError(f"q36 K8V4 single store: decode rows of up to {builder.reorder_batch_threshold} tokens "
                               f"exceed attn::decode_dl's {dl_max}")
        return True

    def build_image(self, cm: Any, num_decodes: int, num_reqs: int) -> Any:

        from vllm.q36.attention_kv import k8v4

        self._img = k8v4.build_step(cm, num_decodes, num_reqs)
        return self._img

    @staticmethod
    def _kf_runtime(builder: Any) -> Any:

        fp8 = torch.float8_e4m3fn
        ok = (
            torch.cuda.get_device_capability(builder.device) == (10, 7)
            and builder.q_data_type_prefill == fp8
            and builder.num_qo_heads == 16
            and builder.num_kv_heads == 2
            and builder.head_dim == 256
            and builder.page_size == 128
            and not getattr(builder, "use_dcp", False)
        )
        if not ok:
            logger.warning("q36 attention-kv: KF prefill outside its contract (q %s, page %s); trtllm-gen prefill",
                           builder.q_data_type_prefill, builder.page_size)
            return None
        from vllm.q36.attention_kv.kf import runtime as kfrt
        from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

        if not kfrt.warmup_runtime(builder.device, _get_trtllm_workspace_buffer(), precise=False):
            return None
        return kfrt.get_runtime(builder.device)

    def plan_kf(self, cm: Any, query_lens_prefill_cpu: torch.Tensor, prefill_start: int, num_reqs: int,
                block_table_tensor: torch.Tensor) -> Any:

        if _KF_LAZY:
            return LazyKfPlan(self._plan_kf_now, (cm, query_lens_prefill_cpu, prefill_start, num_reqs,
                                                  block_table_tensor))
        return self._plan_kf_now(cm, query_lens_prefill_cpu, prefill_start, num_reqs, block_table_tensor)

    def _plan_kf_now(self, cm: Any, query_lens_prefill_cpu: torch.Tensor, prefill_start: int, num_reqs: int,
                     block_table_tensor: torch.Tensor) -> Any:

        from vllm.q36.attention_kv.kf.runtime import MAXP

        ub = cm.seq_lens_cpu_upper_bound
        if self.k8v4_single:

            if self._img is None or self._img.first != prefill_start:
                return None
            block_table_tensor = self._img.pt
        if ub is None or block_table_tensor.shape[1] > MAXP or block_table_tensor.stride(1) != 1:
            return None
        isp = cm.is_prefilling
        plan = self.kf.plan(
            query_lens_prefill_cpu.tolist(),
            ub[prefill_start:num_reqs].tolist(),
            block_table_tensor[prefill_start:num_reqs],
            None if isp is None else isp[prefill_start:num_reqs].tolist(),
        )

        if plan is None and self.prefill_gen:
            from vllm.q36.highconc.prefill_gen import GenPrefill, select_prefill_fmha
            from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

            sm = select_prefill_fmha(query_lens_prefill_cpu.tolist(), ub[prefill_start:num_reqs].tolist(),
                                     _get_trtllm_workspace_buffer().nbytes - (4 << 20), self.sms)
            if sm > 0:
                return GenPrefill(sm)

        return plan

    def plan_decode(self, common_attn_metadata: Any, num_decodes: int, q_len_per_req: int, max_seq_len: int) -> int | None:

        if not self.split_planner or num_decodes <= 0:
            return None
        skew = 0

        if getattr(self, "tp4_kv_bound", False):
            from vllm.q36.tp4 import runtime as tp4_rt

            bounds = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
            if bounds is not None and bounds.numel() >= num_decodes:
                actual_mx = int(bounds[:num_decodes].max().item())
            else:
                actual_mx = int(max_seq_len)
            kv_plan = tp4_rt.attn_kv_bound_bucket(actual_mx, self.max_model_len)
        else:
            kv_plan = 1 if self.one_wave else int(max_seq_len)
        if split_planner.skew_matters(num_decodes, max(1, int(q_len_per_req)), kv_plan, **self.geom):
            bounds = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
            if bounds is not None and bounds.numel() >= num_decodes:
                skew = split_planner.kv_skew_tensor(bounds[:num_decodes])
        plan = split_planner.decode_splits(
            num_decodes,
            max(1, int(q_len_per_req)),
            kv_plan,
            skew,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sms=self.sms,
            scratch_bytes=self.scratch_bytes,
            cap=self.split_cap,
        )
        st = self.stats
        st["plans"] += 1
        st["split"] += plan.splits > 1
        st["capped"] += plan.capped
        if st["plans"] <= 3 or (st["plans"] & (st["plans"] - 1)) == 0 and st["plans"] >= 1024:
            logger.debug(
                "q36 split plan: decodes=%d q=%d max_kv=%d skew=%d -> splits=%d sm_count=%d capped=%s",
                num_decodes, q_len_per_req, max_seq_len, skew, plan.splits, plan.sm_count, plan.capped,
            )
        return plan.sm_count

_workspace: torch.Tensor | None = None
_gen_counters: torch.Tensor | None = None

_draft_rows: tuple[torch.Tensor, torch.Tensor] | None = None

def set_draft_rows_source(last_token_indices: torch.Tensor, positions: torch.Tensor) -> None:
    global _draft_rows
    _draft_rows = (last_token_indices, positions)

def _get_workspace(device: torch.device, max_seqs: int) -> torch.Tensor:

    global _workspace
    if _workspace is None:
        from vllm.q36.attention_kv import ops

        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _workspace = torch.zeros(ops.workspace_bytes(max_seqs, sms, 1), dtype=torch.uint8, device=device)
        logger.info("q36 attention-kv: attention workspace %.1f MiB", _workspace.numel() / (1 << 20))
    return _workspace

class ImplHooks:

    def __init__(self, impl: Any, vllm_config: Any):
        from vllm.q36.attention_kv import die_local, ops

        ops.ensure()
        self.ops = ops
        self.impl = impl
        self.die_attn = bool(F.DIE_ATTN)

        self.min_decoders = 1 if F.K8V4.get() else F.die_min_decoders()
        self.kv4 = bool(F.KV4_MTP)
        max_seqs = vllm_config.scheduler_config.max_num_seqs if vllm_config is not None else 1024
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.ws = _get_workspace(self.device, max_seqs)
        self.rows = torch.arange(max(max_seqs, 1), dtype=torch.int32, device=self.device)
        self.die = die_local

        from vllm.q36 import flags_highconc as HC

        self.dl_pdl = bool(HC.DL_PDL)
        self.dl_const = bool(HC.DL_CONST_STRIPE)

        self.gen_fp8 = bool(HC.PREFILL_GEN_FP8)

        global _gen_counters
        cb = getattr(impl, "_multi_ctas_kv_counter_buffer", None)
        if self.gen_fp8 and cb is not None and (_gen_counters is None or _gen_counters.numel() < cb.numel()):
            _gen_counters = torch.zeros_like(cb)
        pdl_parts = HC.ATTN_PDL.get()
        self.kv4_pdl = "kv4" in pdl_parts
        self.image_pdl = "image" in pdl_parts

        self.kv4_first_pdl = bool(F.KV4_FIRST_PDL)
        self.stats = {"dl": 0, "kv4_decode": 0, "kv4_first": 0, "k8v4_decode": 0, "k8v4_prefill": 0,
                      "k8v4_prefill_kf": 0}
        self._scales_checked = False

        global _KV4_FIRST_FUSED
        from vllm.q36 import flags_decode_residuals as DR

        _KV4_FIRST_FUSED = bool(DR.KV4_FIRST_FUSED)

    @staticmethod
    def check_unit_scales(layer: Any) -> None:

        scales = [float(getattr(layer, n, 1.0)) for n in ("_q_scale_float", "_k_scale_float", "_v_scale_float")]
        if any(s != 1.0 for s in scales):
            raise RuntimeError(f"q36 attention-kv: {getattr(layer, 'layer_name', '?')} has q/k/v scales {scales}; the "
                               "q36 attention kernels need unit scales (no --calculate-kv-scales, no checkpoint KV "
                               "scales): turn the VLLM_Q36_ATTN_* KV flags off")

    @classmethod
    def create(cls, impl: Any, vllm_config: Any) -> ImplHooks | None:
        if not (F.DIE_ATTN or F.KV4_MTP or F.KF_PREFILL or F.K8V4.get()):
            return None
        from vllm.q36.tp4 import runtime as tp4_rt

        is_tp1 = impl.num_heads == 16 and impl.num_kv_heads == 2
        is_tp4 = tp4_rt.attn_enabled() and impl.num_heads == 4 and impl.num_kv_heads == 1
        geom = (
            (is_tp1 or is_tp4)
            and impl.head_size == 256
            and str(impl.kv_cache_dtype) in ("fp8", "fp8_e4m3")
        )
        if not geom:
            logger.warning("q36 attention-kv: FlashInfer layer is not Qwen3.6 FP8 TP1/TP4 geometry; stock decode")
            return None
        return cls(impl, vllm_config)

    def forward_layer(self, layer: Any, query: torch.Tensor, kv_cache: torch.Tensor, md: Any,
                      output: torch.Tensor) -> bool:

        if getattr(layer, "_q36_k8v4", "") == "single":
            return self.forward_single(layer, query, kv_cache, md, output)
        if not getattr(layer, "_q36_kv4", False):
            return False
        if not self._scales_checked:
            self.check_unit_scales(layer)
            self._scales_checked = True
        page_bytes = kv_cache.stride(0) * kv_cache.element_size()
        out = output.view(output.shape[0], -1)
        n_dec, n_pre = md.num_decodes, md.num_prefills
        dec = md.decode
        if n_pre == 0 and dec is not None and dec.q_len_per_req == 1 and dec.q_cu_seq_lens is None:

            if getattr(layer, "_q36_tp4", False):
                torch.ops.q36_ops.tp4_attn_decode_kv4(
                    out, query, kv_cache, page_bytes, dec.block_tables, dec.seq_lens,
                    self.rows[:n_dec], n_dec, self.ws, self.kv4_pdl)
            else:
                self.ops.decode_kv4(out, query, kv_cache, dec.block_tables, dec.seq_lens, self.rows[:n_dec], n_dec,
                                    self.ws, page_bytes=page_bytes, pdl=self.kv4_pdl)
            self.stats["kv4_decode"] += 1
            if self.stats["kv4_decode"] == 1:
                logger.info("q36 attention-kv: first NVFP4 MTP draft decode (attn::decode_kv4, %d requests)", n_dec)
            return True

        from vllm.q36.launch_graph import whole_step as _ws

        if not ((_KV4_FIRST_NO_ZERO or getattr(layer, "_q36_tp4", False)) and _ws.is_capturing()):
            out.zero_()
        n = n_dec + n_pre
        if n == 0:
            return True
        if _draft_rows is None or md.q36_block_table is None or md.q36_seq_lens is None:

            raise RuntimeError("q36 VLLM_Q36_ATTN_KV4_MTP: first draft pass without the speculator's sampled rows "
                               "(set_draft_rows_source: TargetDependentARSpeculator only)")
        lti, pos = _draft_rows
        idx = lti[:n]

        if _KV4_FIRST_FUSED:
            from vllm.q36.decode_residuals.ops import kv4_first_rows

            rows, kv_lens = kv4_first_rows(idx, pos, md.q36_seq_lens, n, out.shape[0] - 1)
        else:
            valid = md.q36_seq_lens[:n] > 0
            rows = torch.where(valid, idx, out.shape[0] - 1).to(torch.int32)
            kv_lens = ((pos.index_select(0, idx) + 1) * valid).to(torch.int32)
        if getattr(layer, "_q36_tp4", False):
            torch.ops.q36_ops.tp4_attn_decode_kv4(
                out, query, kv_cache, page_bytes, md.q36_block_table[:n], kv_lens, rows, n, self.ws, False)
        else:
            self.ops.decode_kv4(out, query, kv_cache, md.q36_block_table[:n], kv_lens, rows, n, self.ws,
                                page_bytes=page_bytes, pdl=self.kv4_first_pdl,
                                late_meta=self.kv4_first_pdl)
        self.stats["kv4_first"] += 1
        if self.stats["kv4_first"] == 1:
            logger.info("q36 attention-kv: first NVFP4 MTP first-pass attention (sampled rows, %d requests)", n)
        return True

    def _dl_args(self, st: Any) -> dict:

        return {"const_stripe": True} if self.dl_const else {}

    def forward_single(self, layer: Any, query: torch.Tensor, kv_cache: torch.Tensor, md: Any,
                       output: torch.Tensor) -> bool:

        from vllm.q36.attention_kv import k8v4

        if not self._scales_checked:
            self.check_unit_scales(layer)
            self._scales_checked = True
        kp, v4, pb = k8v4.pool_views(kv_cache)
        n_dec, n_pre = md.num_decodes, md.num_prefills
        ndt, npt = md.num_decode_tokens, md.num_prefill_tokens
        out2 = output.view(output.shape[0], -1)
        if n_dec > 0:
            dec = md.decode
            if dec is None or md.q36_qo_indptr is None or getattr(dec, "block_tables", None) is None:
                raise RuntimeError("q36 K8V4 single: decode rows without trtllm-gen decode metadata (block tables, "
                                   "query offsets)")
            max_q = max(1, int(dec.q_len_per_req))
            if max_q > self.ops.DL_MAX_Q_LEN:
                raise RuntimeError(f"q36 K8V4 single: decode rows of {max_q} tokens exceed attn::decode_dl's "
                                   f"{self.ops.DL_MAX_Q_LEN}")
            st = self.die.state()
            self.ops.decode_dl(out2[:ndt], query[:ndt], kp, dec.block_tables, dec.seq_lens,
                               md.q36_qo_indptr[: n_dec + 1], self.ws, n_dec, max_q, v4=v4, sm_die=st.sm_die,
                               stripe=st.stripe_pages, chunks_per_sm=1, k_only=True, v4_page_bytes=pb,
                               pdl=self.dl_pdl, **self._dl_args(st))
            self.stats["k8v4_decode"] += 1
            if self.stats["k8v4_decode"] == 1:
                logger.info("q36 attention-kv: first attn::decode_dl_k8v4 launch (%d decoders, q <= %d, page %d B)",
                            n_dec, max_q, pb)
        if n_pre > 0:
            img = md.q36_img
            if img is None or img.first != n_dec or md.prefill is None:
                raise RuntimeError("q36 K8V4 single: prefill rows without the step's image metadata")
            sc = k8v4.state(query.device)

            self.ops.image_k8v4(sc.scratch, img.pt, kp, v4, md.q36_block_table, md.q36_seq_lens, md.q36_qo_indptr,
                                n_dec, n_dec + n_pre, img.max_pages, k_page_bytes=pb, v4_page_bytes=pb,
                                pdl=self.image_pdl)
            pq = query[ndt : ndt + npt]
            po = output[ndt : ndt + npt]
            kv_img = sc.kv_view()
            bmm1, bmm2 = float(self.impl.scale), 1.0
            plan = getattr(md.prefill, "q36_kf", None)
            if plan is not None and self.kf_launch(pq, kv_img, po, plan, bmm1, bmm2):
                self.stats["k8v4_prefill_kf"] += 1
            else:
                self._trtllm_prefill_on_image(pq, kv_img, po, img.pt[n_dec : n_dec + n_pre], md, bmm1, bmm2)
            self.stats["k8v4_prefill"] += 1
            if self.stats["k8v4_prefill"] == 1:
                logger.info("q36 attention-kv: first single-store prefill (%d rows, %d image pages, %s)", n_pre,
                            img.total_pages, "KF" if self.stats["k8v4_prefill_kf"] else "trtllm-gen")
        return True

    def _trtllm_prefill_on_image(self, q: torch.Tensor, kv_img: torch.Tensor, out: torch.Tensor,
                                 block_tables: torch.Tensor, md: Any, bmm1: float, bmm2: float) -> None:

        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
        from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

        pre = md.prefill
        q = canonicalize_singleton_dim_strides(q.contiguous())
        k, v = kv_img.split(self.ops.HEAD_DIM, dim=-1)

        gp = resolve_kf(getattr(pre, "q36_kf", None))
        if _is_gen(gp):
            from flashinfer.decode import trtllm_batch_decode_with_kv_cache

            set_decode_sm_count(gp.sm_count)
            try:
                trtllm_batch_decode_with_kv_cache(
                    query=q, kv_cache=(k, v), workspace_buffer=_get_trtllm_workspace_buffer(),
                    block_tables=block_tables, seq_lens=pre.seq_lens, max_seq_len=pre.max_seq_len,
                    bmm1_scale=bmm1, bmm2_scale=bmm2, out=out.view(out.shape[0], -1, self.ops.HEAD_DIM),
                    kv_layout="HND", backend="trtllm-gen", q_len_per_req=None, max_q_len=pre.max_q_len,
                    cum_seq_lens_q=pre.cum_seq_lens_q,
                    multi_ctas_kv_counter_buffer=self.impl._multi_ctas_kv_counter_buffer)
            finally:
                set_decode_sm_count(None)
            self.stats["k8v4_prefill_gen"] = self.stats.get("k8v4_prefill_gen", 0) + 1
            if self.stats["k8v4_prefill_gen"] == 1:
                logger.info("q36 highconc: first Generation prefill (AG-07, %d rows, sm count %d)", md.num_prefills,
                            gp.sm_count)
            return

        trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=(k, v),
            workspace_buffer=_get_trtllm_workspace_buffer(),
            block_tables=block_tables,
            seq_lens=pre.seq_lens,
            max_q_len=pre.max_q_len,
            max_kv_len=pre.max_seq_len,
            bmm1_scale=bmm1,
            bmm2_scale=bmm2,
            batch_size=md.num_prefills,
            cum_seq_lens_q=pre.cum_seq_lens_q,
            cum_seq_lens_kv=pre.cum_seq_lens_kv,
            window_left=-1,
            sinks=None,
            o_sf_scale=None,
            kv_cache_sf=None,
            multi_ctas_kv_counter_buffer=self.impl._multi_ctas_kv_counter_buffer,
            backend=self.impl._paged_backend,
            causal=True,
            out=out,
        )

    def decode(self, layer: Any, decode_query: torch.Tensor, kv_cache: torch.Tensor, md: Any,
               out: torch.Tensor) -> bool:

        if not self.die_attn or getattr(layer, "_q36_kv4", False):
            return False
        n = md.num_decodes
        dec = md.decode
        if n < self.min_decoders or dec is None or dec.q_len_per_req > 8 or md.q36_qo_indptr is None:
            return False
        if not isinstance(out, torch.Tensor) or out.dtype != torch.bfloat16:
            return False
        if not self._scales_checked:
            self.check_unit_scales(layer)
            self._scales_checked = True
        v4 = getattr(layer, "_q36_v4_cache", None)
        st = self.die.state()
        self.ops.decode_dl(out, decode_query, kv_cache, dec.block_tables, dec.seq_lens, md.q36_qo_indptr[: n + 1],
                           self.ws, n, dec.q_len_per_req, v4=v4, sm_die=st.sm_die, stripe=st.stripe_pages,
                           chunks_per_sm=1, pdl=self.dl_pdl, **self._dl_args(st))
        self.stats["dl"] += 1
        if self.stats["dl"] == 1:
            logger.info("q36 attention-kv: first attn::decode_dl launch (%d decoders, q %d, die table %s, stripe %d)",
                        n, dec.q_len_per_req, st.sm_die is not None, st.stripe_pages)
        return True

    def mixed_fast(self, impl: Any, layer: Any, query: torch.Tensor, kv_cache: torch.Tensor, md: Any,
                   output: torch.Tensor) -> bool:

        st = getattr(md, "_q36_fast", None)
        if st is None:
            st = self._fast_state(impl, md)
            md._q36_fast = st if st is not None else False
        if not st or impl.bmm1_scale is None or impl.bmm2_scale is None:
            return False
        if getattr(layer, "_q36_kv4", False):
            return False
        nd, na, plan, dec, order, fp8, kf_rt, trtllm_ws = st
        from vllm.utils.torch_utils import canonicalize_singleton_dim_strides as canon

        kvc = layer.__dict__.get("_q36_kvp")
        if kvc is None or kvc[0] is not kv_cache:

            kv = kv_cache.view(fp8) if kv_cache.dtype == torch.uint8 else kv_cache
            kvp = canon(kv.permute(*order))
            from vllm.q36.attention_kv.kf.runtime import kf_supported_kv

            kvc = layer.__dict__["_q36_kvp"] = (kv_cache, kvp, kvp.split(impl.head_size, dim=-1),
                                                kf_supported_kv(kvp), kv)
        kvp, kv_tuple = kvc[1], kvc[2]
        if query.dtype != fp8 or output.dtype != torch.bfloat16:
            return False
        q = query[:na]
        out = output[:na]
        if _is_gen(plan):
            self._gen_prefill(impl, canon(q[nd:]), kv_tuple, out[nd:].view(na - nd, 16, 256), md, plan)
        elif not kvc[3] or not kf_rt.launch(plan, canon(q[nd:]), kvp, out[nd:].view(na - nd, 16, 256),
                                                   impl.bmm1_scale, impl.bmm2_scale):
            return False
        if nd:
            dq = canon(query[:nd])
            if self.decode(layer, dq, kvc[4], md, out[:nd]):
                self.stats["fast"] = self.stats.get("fast", 0) + 1
                return True
            from vllm.v1.attention.backends import flashinfer as fib

            (bt, sl, max_seq, q_len, max_q, cu, sm, layout) = dec
            if sm is not None:
                set_decode_sm_count(sm)
            fib.trtllm_batch_decode_with_kv_cache(
                query=dq, kv_cache=kv_tuple, workspace_buffer=trtllm_ws,
                block_tables=bt, seq_lens=sl, max_seq_len=max_seq, bmm1_scale=impl.bmm1_scale,
                bmm2_scale=impl.bmm2_scale, window_left=impl.window_left, sinks=impl.sinks, o_sf_scale=impl.o_sf_scale,
                out=out[:nd], kv_layout=layout, backend=impl._paged_backend, q_len_per_req=q_len, max_q_len=max_q,
                cum_seq_lens_q=cu, kv_cache_sf=None, lse=None, return_lse=impl.need_to_return_lse_for_decode,
                multi_ctas_kv_counter_buffer=impl._multi_ctas_kv_counter_buffer,
            )
            if sm is not None:
                set_decode_sm_count(None)
        self.stats["fast"] = self.stats.get("fast", 0) + 1
        return True

    def _gen_prefill(self, impl: Any, q: torch.Tensor, kv_tuple: tuple, out: torch.Tensor, md: Any, gp: Any) -> None:

        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

        pre = md.prefill
        set_decode_sm_count(gp.sm_count)
        try:
            trtllm_batch_decode_with_kv_cache(
                query=q, kv_cache=kv_tuple, workspace_buffer=_get_trtllm_workspace_buffer(),
                block_tables=pre.block_tables, seq_lens=pre.seq_lens, max_seq_len=pre.max_seq_len,
                bmm1_scale=impl.bmm1_scale, bmm2_scale=impl.bmm2_scale, out=out, kv_layout="HND",
                backend="trtllm-gen", q_len_per_req=None, max_q_len=pre.max_q_len, cum_seq_lens_q=pre.cum_seq_lens_q,
                multi_ctas_kv_counter_buffer=_gen_counters if _gen_counters is not None
                else impl._multi_ctas_kv_counter_buffer)
        finally:
            set_decode_sm_count(None)
        n = self.stats["fp8_prefill_gen"] = self.stats.get("fp8_prefill_gen", 0) + 1
        if n == 1:
            logger.info("q36 highconc: first FP8 Generation prefill (AG-07, %d rows, sm count %d)", md.num_prefills,
                        gp.sm_count)

    def _fast_state(self, impl: Any, md: Any) -> tuple | None:

        from vllm.v1.attention.backends import flashinfer as fib

        if md.num_prefills <= 0 or not isinstance(md.prefill, fib.TRTLLMPrefill) or md.prefill.q36_kf is None:
            return None
        kf_plan = resolve_kf(md.prefill.q36_kf)

        if kf_plan is None or (_is_gen(kf_plan) and not self.gen_fp8):
            return None
        if (
            md.prefill.token_causal is not None
            or md.prefill.variable_window_bounds is not None
            or md.mm_prefix_query_range_tensor is not None
            or impl.is_kvcache_nvfp4
            or getattr(impl, "dcp_world_size", 1) > 1
            or impl.window_left >= 0
            or impl.sinks is not None
            or impl.o_sf_scale is not None
            or md.q_data_type_prefill != torch.float8_e4m3fn
        ):
            return None
        nd = int(md.num_decode_tokens)
        dec = None
        if nd:
            d = md.decode
            if not isinstance(d, fib.FlashInferTrtllmAPIDecode) or d.kernel != fib.FlashInferDecodeKernel.TRTLLM_GEN:
                return None
            if md.q_data_type_decode != torch.float8_e4m3fn or md.num_decodes <= 0:
                return None
            cu = d.q_cu_seq_lens
            if cu is not None:
                q_len, max_q = None, d.q_len_per_req
            elif nd % md.num_decodes:
                return None
            else:
                q_len, max_q = nd // md.num_decodes, None
            dec = (d.block_tables, d.seq_lens, d.max_seq_len, q_len, max_q, cu, d.q36_sm_count,
                   fib.get_flashinfer_layout_string(md.kv_cache_layout))
        from vllm.q36.attention_kv.kf.runtime import get_runtime

        kf_rt = get_runtime(self.device)
        if kf_rt is None:
            return None

        return (nd, int(md.num_actual_tokens), kf_plan, dec, md.kv_cache_layout.layer_view_order,
                torch.float8_e4m3fn, kf_rt, fib._get_trtllm_workspace_buffer() if nd else None)

    def kf_launch(self, query: torch.Tensor, kv: torch.Tensor, out: torch.Tensor, plan: Any, bmm1: float,
                  bmm2: float) -> bool:

        from vllm.q36.attention_kv.kf.runtime import get_runtime, kf_supported_kv

        plan = resolve_kf(plan)
        rt = get_runtime(query.device)
        if plan is None or rt is None or not out.is_contiguous() or not kf_supported_kv(kv):
            return False
        if _is_gen(plan):
            return False
        if bmm1 is None or bmm2 is None:
            return False
        return rt.launch(plan, query, kv, out.view(out.shape[0], 16, 256), bmm1, bmm2)
