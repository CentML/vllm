# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36 import flags_mtp_sampler as F
from vllm.q36.flags import get as flag

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

logger = init_logger(__name__)

def _require() -> bool:
    return bool(flag("VLLM_Q36_REQUIRE_OPS"))

def _refuse(piece: str, reason: str) -> None:
    msg = f"q36 {piece} not applied: {reason}"
    if _require():
        raise RuntimeError(msg + " (VLLM_Q36_REQUIRE_OPS=1)")
    logger.warning(msg)

def _own_area_enabled() -> bool:
    return any(
        bool(f.get())
        for f in (F.SAMPLER, F.DRAFT_HEAD_NVFP4, F.DRAFT_HEAD_MXFP8, F.DRAFT_PREFILL_PRUNE, F.MTP_SHARED_FOLD)
    )

def area_enabled() -> bool:

    from vllm.q36.flags_decode_step import MTP_TAIL_STATS
    from vllm.q36.vocab_tail.bind import enabled as vocab_tail_enabled

    from vllm.q36.bf16_gemm.bind import enabled as bf16_gemm_enabled

    return _own_area_enabled() or vocab_tail_enabled() or bool(MTP_TAIL_STATS) or bf16_gemm_enabled()

def bind(runner: Any) -> None:

    from vllm.q36.vocab_tail import bind as vocab_tail

    if vocab_tail.enabled():
        vocab_tail.bind(runner)

    from vllm.q36.flags_decode_step import MTP_TAIL_STATS

    if MTP_TAIL_STATS and getattr(runner, "speculator", None) is not None:
        from vllm.q36.decode_step.mtp_tail import bind_runner

        if bind_runner(runner):
            logger.info("q36 MTP tail: drafted / verified counts in one kernel (VLLM_Q36_MTP_TAIL_STATS=1)")

    from vllm.q36.bf16_gemm import bind as bf16_gemm

    bf16_gemm.bind(runner)
    if not _own_area_enabled():
        return
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import AutoRegressiveSpeculator

    spec = getattr(runner, "speculator", None)
    if not isinstance(spec, AutoRegressiveSpeculator):
        _refuse("mtp-sampler", f"needs an autoregressive (MTP) drafter, got {type(spec).__name__}")
        return
    from vllm.q36.mtp_sampler import ops

    if not ops.ensure(required=_require()):
        _refuse("mtp-sampler", "q36_ops mtp-sampler library not built (extensions/q36_ops/build.sh mtp-sampler)")
        return
    if F.DRAFT_HEAD_NVFP4.get() or F.DRAFT_HEAD_MXFP8.get():
        _bind_draft_head(spec)
    if F.SAMPLER.get():
        _bind_sampler(runner, spec)
    if F.DRAFT_PREFILL_PRUNE.get():
        from vllm.q36.mtp_sampler import prune

        prune.bind(runner, spec)
    if F.MTP_SHARED_FOLD.get():
        from vllm.q36.mtp_sampler import hooks

        hooks.bind(runner, spec)

def _bind_draft_head(spec) -> None:
    from vllm.q36.mtp_sampler.draft_head import CompositeDraftHead, head_weight

    model = spec.model
    lm_head = getattr(model, "lm_head", None)
    weight = head_weight(lm_head) if lm_head is not None else None
    if weight is None:
        _refuse("draft lm_head", "the drafter's lm_head is not an unquantized BF16 head")
        return
    from vllm.q36.tp4 import runtime as tp4_rt

    tp4_head = getattr(lm_head, "tp_size", 1) == 4 and tp4_rt.sampler_enabled()
    if getattr(lm_head, "tp_size", 1) > 1 and not tp4_head:

        _refuse("draft lm_head", f"vocab-parallel lm_head (tp_size {lm_head.tp_size}); TP1 only")
        return
    if getattr(spec, "use_local_argmax_reduction", False):
        _refuse("draft lm_head", "use_local_argmax_reduction bypasses the drafter's logits")
        return
    if weight.shape[0] % 128 != 0 or weight.shape[1] % 512 != 0:
        _refuse("draft lm_head", f"shape {tuple(weight.shape)} (needs vocab % 128 == 0, hidden % 512 == 0)")
        return

    from vllm.q36 import flags_vocab_tail as VT

    pin = None
    if VT.DRAFT_HEAD_PIN.get() and F.DRAFT_HEAD_MXFP8.get():
        from vllm.q36.vocab_tail import draft_pin

        pin = draft_pin.make(weight.device, VT.DRAFT_HEAD_PIN_TABLE.get())

    bf16_fallback = (lambda x: torch.nn.functional.linear(x, weight)) if tp4_head else model.compute_logits
    head = CompositeDraftHead(
        weight,
        bf16_fallback,
        nvfp4_max_m=F.nvfp4_max_m() if F.DRAFT_HEAD_NVFP4.get() else 0,
        mxfp8_max_m=F.mxfp8_max_m() if F.DRAFT_HEAD_MXFP8.get() else 0,
        mxfp8_backend=F.mxfp8_backend(),
        mxfp8_quant_fused=bool(VT.DRAFT_HEAD_QUANT_FUSED.get()),
        mxfp8_pin=pin,
    )

    hidden = weight.shape[1]
    with torch.inference_mode():
        top = max(head.nvfp4_max_m, head.mxfp8_max_m if head.mxfp8 is not None else 0)
        for m in range(1, min(top, spec.max_num_reqs) + 1):
            if head.path(m) != "bf16":
                head(torch.zeros(m, hidden, dtype=weight.dtype, device=weight.device))
    torch.cuda.synchronize()
    spec.q36_draft_head = head

class Q36MtpSampler:

    def __init__(self, runner, spec):
        from vllm.q36.mtp_sampler.state import Q36SamplerState

        sampler = runner.sampler
        self.sampler = sampler
        self.spec = spec
        self.req_states = runner.req_states
        st = sampler.sampling_states
        self.num_steps = spec.num_speculative_steps
        self.state = Q36SamplerState(
            st.max_num_reqs,
            st.vocab_size,
            self.num_steps,
            runner.device,
            greedy_drafts=F.draft_sampling() == "greedy",
        )
        self.in_stock = False
        self.calls = {"verify": 0, "verify_mixed": 0, "verify_stock": 0}

        self.debug = os.environ.get("Q36_SAMPLER_DEBUG", "0") == "1"
        self.added = 0
        self.pdl = bool(F.SAMPLER_PDL.get())

        from vllm.q36 import flags_vocab_tail as VT

        self.fused_gather = bool(VT.VERIFY_FUSED_GATHER.get())
        if self.fused_gather:
            logger.info("q36 native verifier: drafts / positions gathered in-kernel (VLLM_Q36_VERIFY_FUSED_GATHER)")
        from vllm.q36.tp4 import runtime as tp4_rt

        self.tp4_ws = None
        self.tp4_ex = False
        self.tp4_vex = False
        if tp4_rt.sampler_enabled():
            from vllm.q36.tp4 import comm as tp4_comm, sampler as tp4_samp

            tp4_comm.get_comm()
            local_vocab = st.vocab_size // 4
            max_rows = st.max_num_reqs * (self.num_steps + 1)
            self.tp4_ws = tp4_samp.TP4SampleWorkspace(
                st.max_num_reqs, max_rows, local_vocab, self.num_steps, runner.device
            )
            self._tp4_rng = np.random.default_rng(0x51367040)
            pen = self.sampler.penalties_state
            if pen.prompt_bin_mask.shape != self.state.output_bits.shape:
                self.state.output_bits = torch.zeros_like(pen.prompt_bin_mask)
            runner._q36_tp4_sampler = self
            from vllm.q36 import flags_r4_tp4 as R4T

            self.tp4_ex = bool(R4T.TP4_DRAFT_EX) and self.tp4_ws.has_ex
            self.tp4_vex = bool(R4T.TP4_VERIFY_EX) and self.tp4_ws.has_verify_ex
            logger.info("q36 TP4 vocab-parallel sampler active (local_vocab=%d, bits=%s, 1-launch draft_tp + 4-launch "
                        "verify_tp, draft_ex=%s, verify_ex=%s)", local_vocab, tuple(self.state.output_bits.shape), self.tp4_ex,
                        self.tp4_vex)

    def _check_bits(self, input_batch) -> None:
        from vllm.q36.mtp_sampler.state import pack_output_bits
        pen = self.sampler.penalties_state
        idx_np = input_batch.idx_mapping_np
        slots = [int(i) for i in idx_np if pen.use_penalty[i]]
        if not slots:
            return
        idx = torch.tensor(slots, dtype=torch.int64, device=self.state.output_bits.device)
        exp = torch.zeros_like(self.state.output_bits)
        pack_output_bits(pen.output_bin_counts, idx, exp)
        bad = (exp[idx] != self.state.output_bits[idx]).any(dim=1)
        nbad = int(bad.sum())
        logger.info("q36 sampler debug: output bitmask vs output_bin_counts: %d/%d slots differ", nbad, len(slots))

    def add_request(self, req_idx: int, sampling_params) -> None:
        from vllm.v1.worker.gpu.sample.penalties import use_penalty

        if self.tp4_ws is not None and sampling_params.seed is None:
            self.sampler.sampling_states.seeds.np[req_idx] = int(
                self._tp4_rng.integers(-(1 << 62), (1 << 62) - 1)
            )
        top_k = int(self.sampler.sampling_states.top_k.np[req_idx])
        self.state.add_request(req_idx, sampling_params, top_k, use_penalty(sampling_params))
        self.added += 1
        if self.added <= 3 or self.debug:
            logger.info(
                "q36 sampler request slot %d: T=%s top_k=%s (state %d) top_p=%s presence=%s rep=%s -> eligible=%s "
                "draft_top_k=%d",
                req_idx,
                sampling_params.temperature,
                sampling_params.top_k,
                top_k,
                sampling_params.top_p,
                sampling_params.presence_penalty,
                sampling_params.repetition_penalty,
                bool(self.state.eligible_np[req_idx]),
                int(self.state.draft_top_k_np[req_idx]),
            )

    def apply_staged_writes(self) -> None:
        st = self.sampler.sampling_states
        pen = self.sampler.penalties_state
        sources = {
            "temperature": st.temperature.gpu,
            "top_k": st.top_k.gpu,
            "top_p": st.top_p.gpu,
            "presence": pen.presence_penalty.gpu,
            "repetition": pen.repetition_penalty.gpu,
            "seeds": st.seeds.gpu,
            "prefill_len": self.req_states.prefill_len.gpu,
        }
        self.state.apply_staged_writes(sources, pen.output_bin_counts)

    def draft(
        self,
        logits: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_step: torch.Tensor,
        adv: dict | None = None,
        out: torch.Tensor | None = None,
        rider: tuple | None = None,
        tp4_pass: int | None = None,
    ) -> torch.Tensor:
        from vllm.q36.mtp_sampler import ops
        from vllm.q36.flags_mtp_tail2 import q36_draft_sampler_rows

        dev = self.state.dev
        if self.tp4_ws is not None and logits.shape[-1] == self.tp4_ws.local_vocab:
            if tp4_pass is not None and self.tp4_ex:

                dpass = int(tp4_pass)
            else:
                dpass = int(draft_step.item()) if not torch.cuda.is_current_stream_capturing() else int(
                    getattr(self, "_tp4_draft_pass", 0)
                )
            self._tp4_draft_pass = (dpass + 1) % self.num_steps
            prev = self.tp4_ws.prev_drafts_i32 if dpass > 0 else None
            if self.tp4_ex:
                return self.tp4_ws.draft_ex(
                    logits,
                    dpass,
                    idx_mapping,
                    sample_src_positions,
                    prev,
                    dev["temperature"],
                    self.state.draft_top_k,
                    dev["top_p"],
                    dev["presence"],
                    dev["repetition"],
                    dev["seeds"],
                    self.sampler.penalties_state.prompt_bin_mask,
                    self.state.output_bits,
                    out=out,
                    rider=rider,
                    pdl=self.pdl,
                )
            assert out is None and rider is None, "TP4 draft loop needs VLLM_Q36_TP4_DRAFT_EX"
            pos32 = sample_src_positions.to(torch.int32)
            return self.tp4_ws.draft(
                logits,
                dpass,
                idx_mapping.to(torch.int32),
                pos32,
                prev,
                dev["temperature"],
                self.state.draft_top_k,
                dev["top_p"],
                dev["presence"],
                dev["repetition"],
                dev["seeds"],
                self.sampler.penalties_state.prompt_bin_mask,
                self.state.output_bits,
                pdl=self.pdl,
            )
        return ops.draft(
            logits,
            self.spec.draft_tokens,
            sample_src_positions,
            idx_mapping,
            dev["temperature"],
            self.state.draft_top_k,
            dev["top_p"],
            dev["presence"],
            dev["repetition"],
            dev["seeds"],
            self.sampler.penalties_state.prompt_bin_mask,
            self.state.output_bits,
            self.state.law,
            draft_step,
            pdl=self.pdl,
            prep_mode=self._q36_prep_mode(),
            adv=adv,
            out=out,
            q36_max_rows=q36_draft_sampler_rows(),
            rider=rider,
        )

    def can_verify_tp4(self, input_batch: InputBatch) -> bool:
        if self.tp4_ws is None:
            return False
        idx_np = input_batch.idx_mapping_np
        if np.any(idx_np < 0):
            return False
        if not bool(self.state.eligible_np[idx_np].all()):
            return False
        from vllm.q36.tp4 import comm as tp4_comm

        ctx = tp4_comm.get_comm()
        n_logits = int(input_batch.logits_indices.shape[0])
        if n_logits > ctx.sample_xch.max_rows or input_batch.num_reqs > self.tp4_ws.max_reqs:
            return False
        if n_logits > ctx.sample_gch.max_rows:
            st = self.sampler.sampling_states
            temps = st.temperature.np[idx_np]
            tks = st.top_k.np[idx_np]
            if np.any((temps > 0.0) & ((tks <= 0) | (tks > 256))):
                return False
        return True

    def verify_tp4(self, rs, local_logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        from vllm.v1.worker.gpu.metrics.logits import get_num_nans
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        assert self.tp4_ws is not None
        self._tp4_draft_pass = 0
        num_nans = get_num_nans(local_logits) if self.sampler.compute_nans else None
        dev = self.state.dev
        pen = self.sampler.penalties_state
        has_drafts = input_batch.num_draft_tokens > 0 and rs is not None
        max_rows = (rs.num_speculative_steps + 1) if has_drafts else 1
        drafts_i32 = None
        if has_drafts:

            n = input_batch.num_reqs
            k = rs.num_speculative_steps
            if input_batch.num_tokens == n * (k + 1):
                drafts_i32 = input_batch.input_ids[:n * (k + 1)].view(n, k + 1)[:, 1:].to(torch.int32)
                if not self.tp4_vex:
                    drafts_i32 = drafts_i32.contiguous()
            else:
                from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

                ds, _ = gather_draft_sampled(
                    input_batch.input_ids, input_batch.positions, input_batch.logits_indices,
                    input_batch.expanded_idx_mapping, input_batch.expanded_local_pos, dev["prefill_len"],
                )
                cu = input_batch.cu_num_logits
                drafts_i32 = torch.full((n, k), -1, dtype=torch.int32, device=local_logits.device)
                for j in range(k):
                    idx = (cu[:-1] + j).clamp_max(ds.shape[0] - 1)
                    valid = (cu[1:] - cu[:-1]) > (j + 1)
                    drafts_i32[:, j] = torch.where(valid, ds[idx].to(torch.int32), -1)
        n = input_batch.num_reqs
        kv_lens = input_batch.seq_lens[:n].to(torch.int32)
        if self.tp4_vex:
            sampled, num_sampled, num_rejected = self.tp4_ws.verify_ex(
                local_logits,
                input_batch.cu_num_logits[:n + 1].to(torch.int32),
                input_batch.idx_mapping[:n],
                kv_lens,
                drafts_i32,
                dev["temperature"],
                dev["top_k"],
                dev["top_p"],
                dev["presence"],
                dev["repetition"],
                dev["seeds"],
                pen.prompt_bin_mask,
                self.state.output_bits,
                max_rows,
                use_dq=has_drafts,
                pdl=self.pdl,
            )
            self.calls["verify"] += 1
            return SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=num_nans,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            )
        sampled, num_sampled, num_rejected = self.tp4_ws.verify(
            local_logits,
            input_batch.cu_num_logits[:n + 1].to(torch.int32),
            input_batch.idx_mapping[:n].to(torch.int32),
            kv_lens,
            drafts_i32,
            dev["temperature"],
            dev["top_k"],
            dev["top_p"],
            dev["presence"],
            dev["repetition"],
            dev["seeds"],
            pen.prompt_bin_mask,
            self.state.output_bits,
            max_rows,
            use_dq=has_drafts,
            pdl=self.pdl,
        )
        self.calls["verify"] += 1
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )
    @staticmethod
    def _q36_prep_mode() -> int:
        from vllm.q36.flags_mtp_tail2 import mtp_prep_mode

        return mtp_prep_mode()

    def verify(self, rs, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput | None:

        from vllm.q36.mtp_sampler import ops
        from vllm.v1.worker.gpu.metrics.logits import get_num_nans
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

        idx_np = input_batch.idx_mapping_np
        if logits.dtype != torch.bfloat16 or np.any(idx_np < 0):
            return None
        elig = self.state.eligible_np[idx_np]
        if not elig.any():
            self.calls["verify_stock"] += 1
            return None
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        fused = None
        if self.fused_gather and input_batch.logits_indices.dtype == torch.int64:

            draft_sampled, pos = input_batch.input_ids, input_batch.positions
            fused = dict(tok_ids=input_batch.input_ids, tok_pos=input_batch.positions,
                         logit_idx=input_batch.logits_indices)
        else:
            draft_sampled, pos = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.state.dev["prefill_len"],
            )
        st = self.sampler.sampling_states
        pen = self.sampler.penalties_state
        dump = os.environ.get("Q36_SAMPLER_DUMP")
        if dump and self.calls["verify"] == 200 and fused is None:
            torch.save(
                dict(
                    logits=logits, draft_sampled=draft_sampled, cu=input_batch.cu_num_logits, pos=pos,
                    idx=input_batch.idx_mapping, temperature=st.temperature.gpu, top_k=st.top_k.gpu,
                    top_p=st.top_p.gpu, presence=pen.presence_penalty.gpu, repetition=pen.repetition_penalty.gpu,
                    seeds=st.seeds.gpu, prompt_bits=pen.prompt_bin_mask, output_bits=self.state.output_bits,

                    law=self.state.law, max_rows=rs.num_speculative_steps + 1, seq_lens=input_batch.seq_lens,
                    prefill_len=self.req_states.prefill_len.gpu, row_slot=input_batch.expanded_idx_mapping,
                    row_pos=input_batch.expanded_local_pos,
                ),
                dump,
            )
            logger.info("q36 sampler: dumped a verify call to %s", dump)
        dev = self.state.dev
        sampled, num_sampled, num_rejected = ops.verify(
            logits,
            draft_sampled,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            dev["temperature"],
            dev["top_k"],
            dev["top_p"],
            dev["presence"],
            dev["repetition"],
            dev["seeds"],
            pen.prompt_bin_mask,
            self.state.output_bits,
            self.state.law,
            rs.num_speculative_steps + 1,
            seq_lens=input_batch.seq_lens,
            prefill_len=dev["prefill_len"],
            row_slot=input_batch.expanded_idx_mapping,
            row_pos=input_batch.expanded_local_pos,
            pdl=self.pdl,
            **(fused or {}),
        )
        logprobs = None
        if not elig.all():

            self.calls["verify_mixed"] += 1
            if self.calls["verify_mixed"] == 1:
                logger.info("q36 native verifier: first mixed batch (stock verifier for ineligible requests)")
            self.in_stock = True
            try:
                stock = rs(logits, input_batch, None)
            finally:
                self.in_stock = False
            keep = self.state.eligible[input_batch.idx_mapping]
            sampled = torch.where(keep[:, None], sampled, stock.sampled_token_ids)
            num_sampled = torch.where(keep, num_sampled, stock.num_sampled)
            num_rejected = torch.where(keep, num_rejected, stock.num_rejected)
            logprobs = stock.logprobs_tensors
        else:
            self.calls["verify"] += 1
        n = self.calls["verify"] + self.calls["verify_mixed"]
        if n <= 2 or n % 4096 == 0:
            logger.info("q36 native verifier: %s", self.calls)
        if self.debug and n % 64 == 1:
            self._check_bits(input_batch)
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

def _engine_blockers(runner, spec) -> str | None:
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    sampler, rs = runner.sampler, getattr(runner, "rejection_sampler", None)
    sc = runner.vllm_config.speculative_config
    if type(sampler) is not Sampler or type(rs) is not RejectionSampler:
        return "needs the stock Sampler and RejectionSampler (watermarking or a model-state custom sampler is on)"
    if rs.watermark_key is not None or getattr(spec, "draft_watermarker", None) is not None:
        return "watermarking"
    if rs.enable_adaptive_verification or getattr(spec, "acceptance_estimator", None) is not None:
        return "adaptive verification"
    if rs.synthetic_conditional_rates is not None or rs.use_block_verification or rs.fly_window_size:
        return "synthetic / block / FLy verification"
    if getattr(runner, "batch_sharder", None) is not None:
        return "batch-sharded sampling"
    if sampler.trace_replay_state is not None or sampler.return_sampling_mask:
        return "trace replay / sampling-mask output"
    if sampler.use_fp64_gumbel:
        return "fp64 Gumbel sampling"
    if len(sampler.logits_processors) != 3:
        return "custom logits processors"
    if sampler.sampling_states.draft_temperature is not sampler.sampling_states.temperature:
        return "draft_temperature_scale (the law is recorded and read under the target temperature)"
    if getattr(spec, "pcp_manager", None) is not None:
        return "prefill context parallelism"
    if spec.num_speculative_steps + 1 > 16:
        return "more than 15 drafts"
    if sc is not None and sc.draft_sample_method == "probabilistic":
        logger.info("q36 sampler replaces draft_sample_method=probabilistic (sparse law instead of dense logits)")
    return None

def _bind_sampler(runner, spec) -> None:
    reason = _engine_blockers(runner, spec)
    if reason is not None:
        _refuse("native sampler (VLLM_Q36_SAMPLER)", reason)
        return
    q = Q36MtpSampler(runner, spec)

    if spec.draft_logits is not None:
        spec.draft_logits = None
        spec.use_draft_logits = False
    runner.sampler.q36 = q
    runner.rejection_sampler.q36 = q
    spec.q36_sampler = q
    spec._q36_req_drafts = runner.req_states.draft_tokens
    runner.q36_output_bits = q.state.output_bits

    if getattr(runner, "q36_ws", None) is not None:
        from vllm.q36.launch_graph.whole_step import register_key_provider

        def _elig_key(input_batch, _attn_metadata, q=q):
            idx = input_batch.idx_mapping_np
            if np.any(idx < 0):
                return "none"
            e = q.state.eligible_np[idx]
            return "all" if e.all() else ("none" if not e.any() else "mixed")

        register_key_provider("q36_sampler_eligibility", _elig_key)
    _warm_sampler(q)
    logger.info(
        "q36 native MTP sampler on (VLLM_Q36_SAMPLER=1): drafts from the processed distribution (top-k <= 32, "
        "sparse law), fused exact verifier; %d slots x %d drafts",
        q.state.max_num_reqs,
        q.num_steps,
    )

def _warm_sampler(q: Q36MtpSampler) -> None:

    from vllm.q36.mtp_sampler import ops

    st = q.sampler.sampling_states
    pen = q.sampler.penalties_state
    m = q.state.dev
    dev = q.state.output_bits.device
    vocab = st.vocab_size
    logits = torch.zeros(2, vocab, dtype=torch.bfloat16, device=dev)
    idx = torch.full((2,), -1, dtype=torch.int64, device=dev)
    pos = torch.zeros(2, dtype=torch.int64, device=dev)
    step = torch.zeros((), dtype=torch.int64, device=dev)
    ops.draft(logits, q.spec.draft_tokens, pos, idx, m["temperature"], q.state.draft_top_k, m["top_p"],
              m["presence"], m["repetition"], m["seeds"], pen.prompt_bin_mask, q.state.output_bits, q.state.law, step)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    ops.verify(logits, torch.zeros(2, dtype=torch.int32, device=dev), cu, pos, idx, m["temperature"], m["top_k"],
               m["top_p"], m["presence"], m["repetition"], m["seeds"], pen.prompt_bin_mask, q.state.output_bits,
               q.state.law, 1)
    torch.cuda.synchronize()

def tp4_sample(runner: Any, hidden_states: torch.Tensor, input_batch: Any, grammar_output: Any):

    tp4_samp = getattr(runner, "_q36_tp4_sampler", None)
    if (
        tp4_samp is None
        or runner.masked_token_ids is not None
        or grammar_output is not None
        or not input_batch.num_reqs > 0
        or not tp4_samp.can_verify_tp4(input_batch)
    ):
        return None
    model = runner.model

    q36_ws = getattr(runner, "q36_ws", None)
    if q36_ws is not None and q36_ws.capturing and getattr(q36_ws, "direct_logits", False):
        sample_hidden_states = hidden_states[: input_batch.logits_indices.shape[0]]
    else:
        sample_hidden_states = hidden_states[input_batch.logits_indices]
    if hasattr(model, "compute_logits_local"):
        local_logits = model.compute_logits_local(sample_hidden_states)
    else:
        lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "language_model", None), "lm_head", None)
        lp = getattr(model, "logits_processor", None) or getattr(
            getattr(model, "language_model", None), "logits_processor", None
        )
        local_logits = lp(lm_head, sample_hidden_states, skip_gather=True)
    sampler_output = tp4_samp.verify_tp4(runner.rejection_sampler, local_logits, input_batch)
    return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected
