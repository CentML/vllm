# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.q36 import flags_gdn030 as F
from vllm.q36.gdn030 import ops as o3

logger = logging.getLogger(__name__)

ALL = frozenset(F.CHOICES)
_RT: Runtime030 | None = None

def families() -> frozenset:
    return F.GDN_DECODE_030.get()

class Runtime030:
    def __init__(self, rt: Any, fams: frozenset):
        from vllm.q36.gdn import layer as L

        self.rt = rt
        self.L = L
        self.fams = fams
        self.bands = F.GDN_DECODE_030_BAND.get() or ()
        self.is_tp4 = bool(getattr(rt, "is_tp4", False))
        if self.is_tp4:
            o3.set_tp4_mode(True)
        self.all = self.is_tp4 or (ALL <= fams and not self.bands)
        self.policy = o3.GdnDecode030.for_sms(rt.sms, hk=getattr(rt, "hk", o3.HK))
        self.proto = torch.zeros(rt.nreq, dtype=torch.int32, device=rt.device)
        if self.all:
            self.proto.fill_(o3.PROTO030)
        self.table_h = torch.zeros(rt.max_reqs + 1, 8, dtype=torch.int32, device=rt.device)
        self.count_h = torch.zeros(2, dtype=torch.int32, device=rt.device)
        self.bt_h: torch.Tensor | None = None
        self.gt_h: torch.Tensor | None = None
        self.group_rep: list[Any] = []
        self.stats = {"steps030": 0, "steps_replay": 0, "handovers": 0}
        o3.ensure()
        self._orig_core = L._core
        self._orig_end_step = rt.end_step
        self._orig_bind = rt.bind
        L._core = self.core
        rt.end_step = self.end_step
        rt.bind = self.bind
        logger.info("q36 GDN 0.3.0 decode generation on for %s (%s); bands %s; policy %s", sorted(fams),
                    "all steps, no hand-over" if self.all else "per-step protocol with hand-over",
                    list(self.bands) or "all", self.policy)

    def bind(self, kv_cache_config, block_tables, block_size) -> None:
        self._orig_bind(kv_cache_config, block_tables, block_size)
        rt = self.rt
        gids = sorted(set(rt._group_of.values()))
        self.group_rep = [next(lyr for lyr in rt.layers if rt._group_of[lyr.prefix] == g) for g in gids]
        self.bt_h = torch.zeros(len(gids), rt.nreq, dtype=torch.int32, device=rt.device)
        self.gt_h = torch.tensor([[self.bt_h[i].data_ptr(), 1] for i in range(len(gids))], dtype=torch.int64,
                                 device=rt.device)
        self._warm_tables()

    def _warm_tables(self) -> None:

        try:
            self.rt._tables()
        except (AttributeError, KeyError, IndexError, TypeError):
            pass

    def step_family(self, md: Any, decode_only: bool) -> tuple[int, bool]:

        if decode_only:
            n = md.q36_slots.shape[0]
            fam, _ = self.policy.family(n, 0, self.rt.max_q)
            in_band = not self.bands or any(lo <= n <= hi for lo, hi in self.bands)
            return fam, in_band and o3.FAMILY_NAMES[fam] in self.fams
        fam, _ = self.policy.family(md.num_spec_decodes, max(md.num_prefills, 1), self.rt.max_q)
        return fam, "mixed" in self.fams

    def handover(self, layer: Any, md: Any, n: int, to: int) -> None:
        if self.all or n == 0:
            return
        rt, L = self.rt, self.L
        gsl = []
        for rep in self.group_rep:
            m = L._metadata(rep) if rep is not layer else md
            gsl.append(m.q36_slots[:n] if m is not None and m.q36_slots is not None else md.q36_slots[:n])
        assert self.bt_h is not None and self.gt_h is not None, "bind() first"
        o3.handover(md.q36_rslots[:n], gsl, self.proto, rt.n_commit, rt.ring_len, self.bt_h, self.table_h,
                    self.count_h, n, to)
        lt, _ = rt._tables()
        if to == o3.PROTO030:
            from vllm.q36.gdn import ops as gops

            gops.commit_all(lt, self.gt_h, self.table_h, self.count_h, len(rt.layers), 0, rt.sms)
        else:
            o3.commit_all(lt, self.gt_h, self.table_h, self.count_h, None, len(rt.layers), 0, rt.sms, True)
        self.stats["handovers"] += 1

    def core(self, layer: Any, qkvz: torch.Tensor, ba: torch.Tensor | None, xn: torch.Tensor | None,
             out: torch.Tensor | None, xq: torch.Tensor | None = None, xsf: torch.Tensor | None = None) -> None:

        L, rt = self.L, self.rt
        md = L._metadata(layer)
        if md is None or md.spec_sequence_masks is None or md.num_spec_decodes == 0 or md.q36_slots is None:
            return self._orig_core(layer, qkvz, ba, xn, out, xq, xsf)
        decode_only = L._decode_only_spec(md)
        fam, use030 = self.step_family(md, decode_only)
        if xq is not None and not decode_only and not self.is_tp4:
            use030 = False
        n = md.q36_slots.shape[0] if decode_only else md.num_spec_decodes
        if layer._q36_index == 0:
            if self.rt._table_key is None and not torch.cuda.is_current_stream_capturing():
                self._warm_tables()
            self.handover(layer, md, n, o3.PROTO030 if use030 else o3.REPLAY)
            self.stats["steps030" if use030 else "steps_replay"] += 1
        if not use030:
            return self._orig_core(layer, qkvz, ba, xn, out, xq, xsf)
        rt.prepare(layer)
        if decode_only:
            mx = (xq, xsf, xq.shape[0]) if xq is not None else getattr(layer, "_q36_mx", None)
            self._decode_only(layer, md, fam, qkvz, ba, xn, out, mx)
        else:
            self._mixed(layer, md, fam, qkvz, ba, xn, out, xq=xq, xsf=xsf)

    def _decode(self, layer: Any, fam: int, q: torch.Tensor, b: torch.Tensor | None, xn: torch.Tensor | None,
                cu: torch.Tensor, slots: torch.Tensor, rslots: torch.Tensor, n: int, out: torch.Tensor | None,
                mx: Any = None) -> None:
        rt = self.rt
        fold = b is None
        if mx is not None:
            from vllm.q36.moe_gemm import ops as _mops

            ql = _mops.sf_layout_of(mx[1], mx[2], mx[0].shape[1])
            quant = dict(xq=mx[0].view(torch.uint8), xsf=mx[1], quant_layout=ql, q_m=mx[2])
        else:
            quant = {}
        o3.decode(qkvz=q, ba=b, xn=xn if fold else None, w_ba=layer.in_proj_ba.weight if fold else None,
                  params=layer._q36_params, ssm=layer.kv_cache[1], conv=layer.kv_cache[0], pend=layer._q36_pend,
                  cu_seqlens=cu, positions=rt.zero_positions, slots=slots, pend_slots=rslots, n_commit=rt.n_commit,
                  num_seqs=n, max_q=rt.max_q, family=fam, out=None if mx is not None else out, pdl=rt.pdl,
                  **quant)
    def _advance(self, layer: Any, cu: torch.Tensor, rslots: torch.Tensor, n: int) -> None:
        if layer._q36_last:
            from vllm.q36.gdn import ops as gops

            rt = self.rt
            gops.step_advance(cu, rslots, rt.n_commit, rt.ring_len, rt.decoded, n, rt.max_q, True)

    def _decode_only(self, layer, md, fam, qkvz, ba, xn, out, mx=None) -> None:
        L, rt = self.L, self.rt
        slots, rslots = md.q36_slots, md.q36_rslots
        n = slots.shape[0]
        cu = md.spec_query_start_loc[: n + 1]
        o2 = out.view(out.shape[0], -1) if out is not None else None
        self._decode(layer, fam, qkvz, ba, xn, cu, slots, rslots, n, o2, mx)
        self._advance(layer, cu, rslots, n)
        nxt = layer._q36_next
        if rt.use_prefetch and fam == o3.SMALL and nxt is not None:
            L._prefetch(rt, layer, nxt, L._metadata(nxt), n)
        rt.stats["decode_calls"] += 1

    def _mixed(self, layer, md, fam, qkvz, ba, xn, out, xq: torch.Tensor | None = None,
               xsf: torch.Tensor | None = None) -> None:

        L, rt = self.L, self.rt
        mx = getattr(layer, "_q36_mx", None)
        eager_mx = xq is not None and xsf is not None
        if out is None:
            out = torch.empty((qkvz.shape[0], layer.num_v_heads // layer.tp_size, layer.head_v_dim),
                              dtype=qkvz.dtype, device=qkvz.device)
        out2 = out.view(out.shape[0], -1)
        if ba is None:
            ba, _ = layer.in_proj_ba(xn)
        ns = md.num_spec_decodes
        ns_tok = md.num_spec_decode_tokens
        mask = md.spec_sequence_masks_cpu
        leading = mask is not None and bool(mask[:ns].all())
        slots, rslots = md.q36_slots, md.q36_rslots
        cu = md.spec_query_start_loc[: ns + 1]
        lean = L._lean()
        st = None
        if lean is not None:
            lean.warmup(layer)
            if leading and md.num_prefills > 0 and not torch.cuda.is_current_stream_capturing():
                st = getattr(md, "_q36_mix030", None)
                if st is None:
                    st = lean.step_prefill(layer, md, ns_tok, qkvz[ns_tok:]) or False
                    md._q36_mix030 = st
                st = st or None
        if leading:
            q_s, ba_s, o_s = qkvz[:ns_tok], ba[:ns_tok], out2[:ns_tok]
        else:
            sidx = md.spec_token_indx
            q_s, ba_s = qkvz.index_select(0, sidx), ba.index_select(0, sidx)
            o_s = torch.empty((sidx.numel(), out2.shape[1]), dtype=out2.dtype, device=out2.device)

        T_all = out2.shape[0]
        use_fused_mx = eager_mx and st is not None and getattr(st, "q36", None) is not None and leading
        pf_mx = (xq, xsf, T_all, ns_tok) if use_fused_mx else None
        dec_mx = (xq, xsf, (T_all + 127) // 128 * 128) if use_fused_mx else None

        def prefill(stream):
            if st is not None:
                lean.run(layer, st, qkvz[ns_tok:], ba[ns_tok:], out[ns_tok:], stream, mx=pf_mx)
            else:
                L._stock_nonspec(layer, md, qkvz, ba, out, ns_tok, leading)

        fork = (rt.use_mixed_fork and md.num_prefills > 0 and layer._q36_conv_done is not None
                and not torch.cuda.is_current_stream_capturing())
        main = torch.cuda.current_stream()
        if fork:
            rt.pf_fork.record(main)
            rt.pf.wait_event(rt.pf_fork)
            torch.cuda.set_stream(rt.pf)
            try:
                prefill(rt.pf)
                rt.pf_join.record(rt.pf)
            finally:
                torch.cuda.set_stream(main)
            main.wait_event(layer._q36_conv_done)
        self._decode(layer, fam, q_s, ba_s, None, cu, slots, rslots, ns, o_s, mx=dec_mx)
        if not leading:
            out2.index_copy_(0, md.spec_token_indx, o_s)
        self._advance(layer, cu, rslots, ns)
        if fork:
            main.wait_event(rt.pf_join)
        elif md.num_prefills > 0:
            prefill(main)
        if eager_mx and not use_fused_mx:
            from vllm.q36.moe_gemm import ops as mops

            mops.act_quant(out2, out2.shape[1], out=(xq, xsf), pdl=True)
        elif not eager_mx:
            L._quant_out(out2, mx)
        rt.stats["mixed_calls"] += 1

    def end_step(self, idx_mapping, num_sampled, num_computed, state_col) -> None:

        from vllm.q36.gdn import ops as gops

        rt = self.rt
        rows = idx_mapping.shape[0]
        if rows == 0:
            return
        sampled_t = None if isinstance(num_sampled, int) else num_sampled
        if sampled_t is not None and sampled_t.dtype != torch.int32:
            sampled_t = sampled_t.to(torch.int32)
        block = rt.block if (num_computed is not None and state_col is not None) else 0
        nc = num_computed
        if nc is not None and nc.dtype != torch.int32:
            nc = nc.to(torch.int32)

        from vllm.q36.gdn.runtime import r6f_publish_i64

        lazy = idx_mapping.dtype != torch.int32 and r6f_publish_i64()
        idx = idx_mapping if (lazy or idx_mapping.dtype == torch.int32) else idx_mapping.to(torch.int32)

        def _publish():
            gops.publish(rt.n_commit, rt.ring_len, rt.decoded, idx_mapping.to(torch.int32) if lazy else idx, sampled_t,
                         num_sampled if isinstance(num_sampled, int) else 0, nc if block else None,
                         state_col if block else None, rt.commit_table, rt.commit_count, rows, block)

        commit = None
        if block:
            lt, gt = rt._tables()
            L = len(rt.layers)

            def commit():
                g = rt.sms
                if self.all:
                    o3.commit_all(lt, gt, rt.commit_table, rt.commit_count, None, L, block, g, True)
                else:
                    o3.commit_all(lt, gt, rt.commit_table, rt.commit_count, self.proto, L, block, g, False)
                    o3.mark_done(rt.commit_table, rt.commit_count, self.proto)
                    gops.commit_all(lt, gt, rt.commit_table, rt.commit_count, L, block, g)

            rt.stats["commits_launched"] += 1

        from vllm.q36.gdn.runtime import publish_args
        from vllm.q36.mtp_tail2 import setup as _r5_setup

        if _r5_setup.pending() is not None and _r5_setup.defer_publish(
            publish_args(rt, idx, sampled_t, nc if block else None, state_col if block else None, rows, block),
            _publish, commit,
        ):
            if lazy:
                from vllm.q36.mixed_step.r6f_log import once

                once("pub", "publish_i64: the fused MTP setup reads the int64 idx_mapping (no int32 cast in the step)")
            return
        _publish()
        if commit is not None:
            commit()

def maybe_install(layer: Any, rt: Any) -> None:

    global _RT
    fams = families() or (ALL if getattr(rt, "is_tp4", False) else frozenset())
    if not fams:
        return
    if _RT is None:
        if rt.max_q > o3.MAX_Q:
            raise ValueError(f"VLLM_Q36_GDN_DECODE_030 needs max_q <= {o3.MAX_Q} (num_spec <= 5), got {rt.max_q}")
        from vllm.q36 import flags_mixed_graphs as FMG

        if FMG.MIXED_GRAPH_GDN.get():

            raise ValueError("VLLM_Q36_GDN_DECODE_030 needs VLLM_Q36_MIXED_GRAPH_GDN off (graph-mode mixed steps "
                             "skip the 0.3.0 -> ReplaySSM hand-over); add --off VLLM_Q36_MIXED_GRAPH_GDN "
                             "--off VLLM_Q36_MIXED_GRAPH_LEAN_META")
        _RT = Runtime030(rt, fams)

def get_runtime() -> Runtime030 | None:
    return _RT
