# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class AutoRegressiveSpeculator(DraftModelSpeculator):
    """Shared CUDA graph and decode loop for autoregressive speculators."""

    _q36_tail_ok: bool = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self.current_draft_step = torch.tensor(0, dtype=torch.int64, device=device)
        self.last_token_indices = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.prefill_cudagraph_manager: SpeculatorCudaGraphManager | None = None
        self.decode_cudagraph_manager: SpeculatorCudaGraphManager | None = None

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Subclasses create prefill_cudagraph_manager before calling this.
        # PIECEWISE cudagraphs are not supported for draft decodes.
        decode_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            else CUDAGraphMode.NONE
        )
        self.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            decode_mode,
            decode_query_lens={1: self.max_num_reqs},
            decode_request_sizes=(
                self.vllm_config.get_draft_decode_cudagraph_request_sizes()
            ),
        )

    @abstractmethod
    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Run the draft prefill and sample draft token zero."""

    @abstractmethod
    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        """Generate the current draft token and prepare the next decode step."""

    @abstractmethod
    def _prepare_decode_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
    ) -> None:
        """Prepare initial decode inputs for this speculator."""

    def _prefill_capture_inputs(
        self,
    ) -> tuple[InputBuffers, list[list[AttentionGroup]]]:
        return self.input_buffers, self.attn_groups

    def _prefill_capture_slot_mappings(self) -> torch.Tensor | None:
        return None

    def _configure_decode_metadata_update(self) -> None:
        if self.num_speculative_steps == 1:
            self.supports_decode_metadata_update = False
            return
        super()._configure_decode_metadata_update()

    def on_prefill_begin(self, num_reqs: int) -> None: ...

    def on_prefill_end(self, num_reqs: int) -> None: ...

    def on_multi_step_decode_begin(self, num_reqs: int) -> None: ...

    def on_multi_step_decode_end(self, num_reqs: int) -> None: ...

    @property
    def advance_draft_positions(self) -> bool:
        """Whether each draft step writes a new KV position."""
        return True

    def capture(self) -> None:
        logger.info("Capturing autoregressive speculator...")
        self.last_token_indices.zero_()
        # As in dummy runs, -1 keeps draft steps from writing KV through a
        # request-state row's stale block ids.
        self.idx_mapping.fill_(-1)
        self.current_draft_step.zero_()

        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)

        input_buffers, attn_groups = self._prefill_capture_inputs()
        self.on_prefill_begin(self.max_num_reqs)
        self.prefill_cudagraph_manager.capture(
            self._prefill,
            self.model_state,
            input_buffers,
            self.block_tables,
            attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing prefill CUDA graphs",
            slot_mappings_buffer=self._prefill_capture_slot_mappings(),
        )
        self.on_prefill_end(self.max_num_reqs)

        # Skip decode capture if verification is off or prefill produces the only draft.
        if self.vllm_config.num_spec_tokens_for_verification <= 1:
            return

        assert self.decode_cudagraph_manager is not None
        self.on_multi_step_decode_begin(self.max_num_reqs)
        decode_fn = (
            self._fused_multi_step_decode
            if self.supports_decode_metadata_update
            else self._decode
        )
        self.decode_cudagraph_manager.capture(
            decode_fn,
            self.model_state,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing decode CUDA graphs",
            specialize_spec_tokens=self.supports_decode_metadata_update
            and self.speculative_config.uses_dynamic_speculative_decoding(),
        )
        self.on_multi_step_decode_end(self.max_num_reqs)

    def _run_multi_step_decode(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        dp_sync_state: DPSyncState | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        is_profile: bool,
        num_speculative_steps: int,
    ) -> None:
        decode_batch_sync, num_batch_tokens = None, num_reqs
        if dp_sync_state is not None:
            # Padded dummy batches can exceed the requests the DP sync covers.
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
            decode_batch_sync, num_batch_tokens = self._build_uniform_batch_dp_sync(
                dp_sync_state, num_reqs
            )

        q36_desc = getattr(self, "_q36_dl_desc", None)
        self._q36_dl_desc = None
        if q36_desc is not None and dp_sync_state is None and q36_desc[0] == (num_reqs, is_profile):
            decode_batch_desc, decode_batch_sync = q36_desc[1], None
        else:
            decode_batch_desc, decode_batch_sync = dispatch_cg_and_sync_dp(
                self.decode_cudagraph_manager,
                num_reqs,
                num_batch_tokens,
                uniform_token_count=1,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile,
                dp_sync_state=decode_batch_sync,
                parallel_config=self.vllm_config.parallel_config,
            )
        if self.decode_cudagraph_manager is not None:
            decode_batch_desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                decode_batch_desc, num_speculative_steps
            )

        from vllm.q36.mtp_tail2 import fold as _q36_fold

        q36_dl = not skip_attn and _q36_fold.dl_ok(self)
        if q36_dl:
            n_dec = int(decode_batch_desc.num_reqs or decode_batch_desc.num_tokens or num_reqs)
            if not getattr(self, "_q36_dl_begun", False) or n_dec > getattr(self, "_q36_dl_pad", 0):
                self._q36_dl_begun = False
                _q36_fold.dl_meta(self, input_batch, num_rejected, num_reqs)
        elif _q36_fold.transition_ok(self):
            _q36_fold.transition(self, input_batch, num_rejected, num_reqs, num_speculative_steps)
        else:
            self._prepare_decode_inputs(
                input_batch, num_rejected, num_reqs, skip_attn, decode_batch_desc
            )

        num_tokens_across_dp = (
            decode_batch_sync.num_tokens_across_dp
            if decode_batch_sync is not None
            else None
        )

        self.on_multi_step_decode_begin(num_reqs)
        multi_step_decode_fn = (
            self._run_fused_multi_step_decode
            if self.supports_decode_metadata_update
            else self._multi_step_decode
        )
        self._q36_dl_live = q36_dl

        self._q36_dl_stored = bool(
            q36_dl
            and self._q36_tail_ok
            and getattr(self, "_q36_req_drafts", None) is not None
            and num_speculative_steps == self.draft_tokens.shape[1]
        )
        try:
            multi_step_decode_fn(
                num_reqs,
                skip_attn,
                decode_batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
            )
        finally:
            self._q36_dl_live = False
            self._q36_dl_begun = False
        self.on_multi_step_decode_end(num_reqs)

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
    ) -> None:
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]

        attn_metadata = None
        slot_mappings_by_layer = None
        for step in range(1, num_speculative_steps):
            if not skip_attn and (self.advance_draft_positions or step == 1):
                slot_mappings = self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    batch_desc.num_tokens,
                )
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                attn_metadata = self._build_uniform_attn_metadata(
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    num_query_per_req=1,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                )

            self.current_draft_step.fill_(step)
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.decode_cudagraph_manager is not None
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self._decode(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp,
                    batch_desc.cg_mode,
                    num_speculative_steps,
                )

    def _run_fused_multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
    ) -> None:
        if batch_desc.cg_mode == CUDAGraphMode.FULL:

            from vllm.q36.flags_decode_step import mtp_tail_flags

            if getattr(self, "_q36_dl_begun", False) and getattr(self, "_q36_dl_live", False):
                pass
            elif mtp_tail_flags()[3]:
                self._map_kernel_block_tables(
                    num_rows=batch_desc.num_reqs or batch_desc.num_tokens
                )
            else:
                self._map_kernel_block_tables()
            assert self.decode_cudagraph_manager is not None
            self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            self._q36_t3_ready = False
            return

        attn_metadata = None
        slot_mappings_by_layer = None
        if not skip_attn and getattr(self, "_q36_dl_live", False):

            attn_metadata = self._build_uniform_attn_metadata(
                batch_desc=batch_desc,
                num_reqs=num_reqs,
                num_query_per_req=1,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=1,
            )
        elif not skip_attn:
            slot_mappings = self.block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs],
                self.input_buffers.query_start_loc[: num_reqs + 1],
                self.input_buffers.positions[:num_reqs],
                batch_desc.num_tokens,
            )
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            attn_metadata = self._build_uniform_attn_metadata(
                batch_desc=batch_desc,
                num_reqs=num_reqs,
                num_query_per_req=1,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=1,
            )

        self._fused_multi_step_decode(
            num_reqs,
            batch_desc.num_tokens,
            attn_metadata,
            slot_mappings_by_layer,
            num_tokens_across_dp,
            batch_desc.cg_mode,
            num_speculative_steps,
        )

    def _fused_multi_step_decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:

        from vllm.q36.mtp_tail2 import fold as _q36_fold

        if (
            torch.cuda.is_current_stream_capturing()
            and attn_metadata is not None
            and self._q36_tail_ok
            and not _q36_fold.dl_ok(self)
        ):
            self._q36_dl_ok = False
        if attn_metadata is not None and self._q36_tail_ok and _q36_fold.dl_ok(self):
            if not getattr(self, "_q36_dl_live", False) and not torch.cuda.is_current_stream_capturing():
                _q36_fold.dl_meta(self, None, None, num_reqs, warm=True)
            hid = self.hidden_states

            from vllm.q36.decode_step import mtp_prep as _q36_mp

            _q36_hearly = _q36_mp.h_early_enabled()
            for step in range(1, num_speculative_steps):
                md, sm, ids, pos, key, step_t = _q36_fold.dl_pass(self, attn_metadata, step, num_tokens_padded)
                with _q36_mp.hidden_early(_q36_hearly and step >= 2):
                    hid = self._decode(
                        num_reqs,
                        num_tokens_padded,
                        md,
                        sm,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                        num_speculative_steps,
                        q36_step=step,
                        q36_dl=(ids, pos, hid, key, step_t),
                    )
            return

        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]

        from vllm.q36.flags_decode_step import DRAFT_SLOT_NOPAD, mtp_tail_flags

        q36_fused = False
        if mtp_tail_flags()[0] and attn_metadata is not None and self._q36_tail_ok:
            from vllm.q36.decode_step import mtp_tail as _q36_mt

            q36_fused = _q36_mt.advance_ok(self)

        for step in range(1, num_speculative_steps):
            if q36_fused:
                if step == 1:

                    from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

                    from vllm.q36.mtp_tail2 import fold as _q36_fold

                    if _q36_fold.transition_ok(self) and (
                        torch.cuda.is_current_stream_capturing() or getattr(self, "_q36_t3_ready", False)
                    ):

                        _q36_fold.meta_buffer(self, num_speculative_steps)
                        self._q36_t3_ready = False
                    elif mtp_tail2_flags()[2]:

                        self._q36_t3_ready = False
                        from vllm.q36.mtp_tail2.kernels import meta_slots_and_step

                        meta_slots_and_step(
                            self, idx_mapping, query_start_loc, positions, step, num_speculative_steps
                        )
                    else:
                        _q36_mt.slots_and_step(self, idx_mapping, query_start_loc, positions, step)
                self._update_draft_decode_metadata(attn_metadata, num_reqs)
                self._decode(
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                    num_speculative_steps,
                    q36_step=step,
                )
                continue
            if attn_metadata is not None and (
                self.advance_draft_positions or step == 1
            ):
                self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    num_tokens_padded,
                    pad=step == 1 or not DRAFT_SLOT_NOPAD,
                )
                self._update_draft_decode_metadata(attn_metadata, num_reqs)

            self.current_draft_step.fill_(step)
            self._decode(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )
