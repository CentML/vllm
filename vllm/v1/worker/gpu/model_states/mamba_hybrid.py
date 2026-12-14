# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionMetadata,
    Mamba2AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_groups,
    preprocess_mamba_align_fused_kernel,
    validate_mamba_state_copy_funcs,
)
from vllm.v1.worker.replayssm_utils import assign_replayssm_decode_planners
from vllm.v1.worker.utils import AttentionGroup

_R5_MTP_SETUP: Any = False

from vllm.q36.flags_r6_prefill import R6_PREFILL_PREP_FAST as _R6_PF_FLAG  # noqa: E402

_R6_PREP_FAST = bool(_R6_PF_FLAG)

from vllm.q36.flags_r6f_prefill2 import R6F_PREFILL2_ALIGNED_FAST as _R6F_AF_FLAG  # noqa: E402

_R6F_ALIGNED_FAST = bool(_R6F_AF_FLAG)
_R6F_ALIGNED_FL: list = []

def _r6f_aligned_state_indices(ctx: MambaSpecDecodeGPUContext, seq_lens: torch.Tensor, num_reqs: int) -> torch.Tensor:

    assert ctx.is_initialized
    assert seq_lens.is_cuda or seq_lens.is_xpu
    assert 0 <= num_reqs <= seq_lens.shape[0]
    assert ctx.aligned_state_indices is not None
    assert num_reqs <= ctx.aligned_state_indices.shape[1]
    if num_reqs == 0:
        return ctx.aligned_state_indices[:, :0]
    if not _R6F_ALIGNED_FL:
        from vllm.q36.mixed_step.r6_triton import FastLaunch
        from vllm.v1.worker.mamba_utils import get_aligned_state_indices_multi_group_kernel

        _R6F_ALIGNED_FL.append(FastLaunch(get_aligned_state_indices_multi_group_kernel))
        from vllm.q36.mixed_step.r6f_log import once

        once("aligned", "aligned_fast: aligned state indices through FastLaunch (first step: %d rows)", num_reqs)
    out = ctx.aligned_state_indices
    num_state_slots = out.shape[2]
    block_rows = 32
    _R6F_ALIGNED_FL[0].launch(
        (triton.cdiv(num_reqs, block_rows),), seq_lens.device.index, {"num_warps": 1},
        block_table_ptrs_ptr=ctx.aligned_index_block_table_ptrs, seq_lens_ptr=seq_lens, state_indices_ptr=out,
        block_table_stride_req=ctx.block_table_stride_req, seq_lens_stride=seq_lens.stride(0),
        state_indices_stride_0=out.stride(0), state_indices_stride_1=out.stride(1),
        state_indices_stride_2=out.stride(2), num_requests=num_reqs, CACHE_BLOCK_SIZE=ctx.block_size,
        NUM_GROUPS=ctx.num_groups, BLOCK_GROUPS=triton.next_power_of_2(ctx.num_groups),
        NUM_STATE_SLOTS=num_state_slots, BLOCK_STATE_SLOTS=triton.next_power_of_2(num_state_slots),
        BLOCK_ROWS=block_rows,
    )
    return out[:, :num_reqs]

def _r5_mtp_setup() -> Any:
    global _R5_MTP_SETUP
    if _R5_MTP_SETUP is False:
        try:
            from vllm.q36.mtp_tail2 import setup as m
        except ImportError:
            m = None
        _R5_MTP_SETUP = m
    return _R5_MTP_SETUP

@dataclass
class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    is_prefilling: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None
    mamba_prefill_checkpoints: Mapping[int, dict[int, tuple[int, int]]] | None = None
    q36_req_slots: torch.Tensor | None = None

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"is_prefilling": self.is_prefilling[:num_reqs]}
        if (
            self.mamba_prefill_checkpoints is not None
            and (ckpts := self.mamba_prefill_checkpoints.get(kv_cache_group_id))
            is not None
        ):
            kwargs["mamba_prefill_checkpoints"] = ckpts
        return kwargs

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not isinstance(
            attn_metadata_builder,
            (
                Mamba2AttentionMetadataBuilder,
                GDNAttentionMetadataBuilder,
                ShortConvAttentionMetadataBuilder,
                PleShortConvAttentionMetadataBuilder,
            ),
        ):
            return {}
        kwargs = {
            "num_accepted_tokens": None
            if self.num_accepted_tokens is None
            else self.num_accepted_tokens[:num_reqs],
            "num_decode_draft_tokens_cpu": None
            if self.num_decode_draft_tokens_cpu is None
            else self.num_decode_draft_tokens_cpu[:num_reqs],
        }

        if self.q36_req_slots is not None and isinstance(
            attn_metadata_builder, GDNAttentionMetadataBuilder
        ):
            kwargs["q36_req_slots"] = self.q36_req_slots[:num_reqs]

        return kwargs

class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention + Mamba / linear-attention models."""

    _q36_gdn: Any = None
    _q36_zero_off: torch.Tensor | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self.num_accepted_tokens_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._replayssm_query_start_loc: torch.Tensor | None = None
        # Pre-copy prefix-cache state (V2). The migration of each request's
        # mamba state across block boundaries runs as a fused GPU kernel reusing
        # the postprocess copy machinery, so the per-step src columns and the
        # running state_idx are kept GPU-resident.
        self.prefix_caching = self.cache_config.enable_prefix_caching
        self.num_speculative_tokens = vllm_config.num_spec_tokens_for_verification
        self._mamba_num_accepted_tokens_batch = (
            torch.ones(self.max_num_reqs, dtype=torch.int32, device=self.device)
            if self.prefix_caching and self.num_speculative_tokens > 0
            else None
        )
        self._use_replayssm_trackers = vllm_config.use_replayssm_trackers
        if self._use_replayssm_trackers:
            self._is_prefilling_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.bool, device=self.device
            )
        self.recoverssm = (
            RecoverSSMState() if self.cache_config.use_kda_recoverssm else None
        )

        from vllm.q36.gdn.runtime import get_runtime as _q36_gdn_runtime

        self._q36_gdn = _q36_gdn_runtime()
        self._q36_zero_off = (
            torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)
            if self._q36_gdn is not None
            else None
        )

        from vllm.q36.copy_batch import plan_for as _q36_cb_plan

        self._q36_cb = _q36_cb_plan(self)
        if self.prefix_caching or self._use_replayssm_trackers:
            self._mamba_ctx: MambaSpecDecodeGPUContext | None = None
            self._mamba_state_copy_funcs: MambaStateCopyFuncsByType | None = None
        if self.prefix_caching:
            self._mamba_state_idx_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_src_col_gpu = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self._mamba_src_off_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)

        if self._q36_cb is not None and self._q36_cb.admit(req_index, new_req_data):
            return
        # Must reset the speculative acceptance count in this idx which could be stale.
        self.num_accepted_tokens_gpu[req_index].fill_(1)
        if self._q36_gdn is not None:
            self._q36_gdn.reset_request(req_index)
        if self.prefix_caching:
            # Seed the running state block from the resumed/prefilled position.
            # The column is in mamba blocks. cache_config.block_size is the
            # min over prefix-cacheable groups, so a drafter group with its own
            # smaller block (e.g. DFlash) pulls it below mamba_block_size.
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            self._mamba_state_idx_gpu[req_index].fill_(
                (new_req_data.num_computed_tokens - 1) // mamba_block_size
            )

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        if self.cache_config.use_replayssm:
            assign_replayssm_decode_planners(
                kv_cache_config,
                self.vllm_config.compilation_config.static_forward_context,
            )

        if self._q36_gdn is not None:
            self._q36_gdn.bind(
                kv_cache_config,
                {
                    gid: block_tables.block_tables[gid].gpu
                    for gid in range(len(kv_cache_config.kv_cache_groups))
                },
                self.cache_config.mamba_block_size or 0,
            )

        if not (self.prefix_caching or self._use_replayssm_trackers):
            return
        if self._mamba_state_copy_funcs is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_types = {spec.mamba_type for spec in mamba_groups}
            copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
            validate_mamba_state_copy_funcs(mamba_groups, copy_funcs)
            self._mamba_state_copy_funcs = copy_funcs
        # Both SD and DS conv layouts support a >0 spec-decode shift: the
        # fused pre-copy kernel (``_copy_mamba_state_block``) applies the
        # ``token_bias = num_accepted - 1`` window shift per conv layout
        # (SD: contiguous slice; DS: per-dim-row strided slice), matching
        # the V1 ``get_conv_copy_spec`` semantics.
        self._mamba_ctx = MambaSpecDecodeGPUContext.create(
            max_num_reqs=self.max_num_reqs,
            kv_cache_config=kv_cache_config,
            copy_funcs=self._mamba_state_copy_funcs,
            forward_context=self.vllm_config.compilation_config.static_forward_context,
            device=self.device,
        )
        mamba_group_ids = self._mamba_ctx.mamba_group_ids
        # Under PP a step's postprocess runs after later steps re-gathered the
        # batch-ordered input tables, so state copies read the per-request-slot
        # tables. Aligned state indices are for the current batch only.
        self._mamba_ctx.initialize_from_forward_context(
            kv_cache_config,
            self.vllm_config.compilation_config.static_forward_context,
            self._mamba_state_copy_funcs,
            [block_tables.block_tables[gid].gpu for gid in mamba_group_ids],
            [block_tables.input_block_tables[gid] for gid in mamba_group_ids],
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Prepare each request's Mamba slot before the forward.

        Copy from the worker's previous live column to its actual new column.
        Dummy runs skip this.
        """
        if not self.prefix_caching:
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        ctx = self._mamba_ctx
        assert ctx is not None

        replayssm = ctx.replayssm
        # This decision kernel fast-exits per request when no block boundary is
        # crossed. Avoiding the launch would require a CPU sync under async
        # scheduling.
        block = 256
        grid = (triton.cdiv(num_reqs, block),)

        if _R6_PREP_FAST:
            from vllm.q36.mixed_step.r6_triton import prep_launcher

            prep_launcher("mamba_pre").launch(
                grid, input_batch.idx_mapping.device.index, {}, idx_mapping_ptr=input_batch.idx_mapping,
                state_idx_ptr=self._mamba_state_idx_gpu, num_computed_tokens_ptr=num_computed_tokens,
                query_start_loc_ptr=input_batch.query_start_loc, num_accepted_tokens_ptr=self.num_accepted_tokens_gpu,
                src_col_ptr=self._mamba_src_col_gpu, src_off_ptr=self._mamba_src_off_gpu, num_reqs=num_reqs,
                BLOCK_SIZE=block, MAMBA_BLOCK_SIZE=ctx.block_size,
            )
        else:
            preprocess_mamba_align_fused_kernel[grid](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                input_batch.query_start_loc,
                self.num_accepted_tokens_gpu,
                self._mamba_src_col_gpu,
                self._mamba_src_off_gpu,
                num_reqs,
                BLOCK_SIZE=block,
                MAMBA_BLOCK_SIZE=ctx.block_size,
            )

        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,

            self._mamba_src_off_gpu if self._q36_gdn is None else self._q36_zero_off,
            input_batch.idx_mapping,
        )
        if replayssm is not None:
            # After the pre-copy, which also reads the null block for a missing
            # source: resetting fresh slots last wins.
            replayssm.reset_new_slots(
                idx_mapping=input_batch.idx_mapping,
                src_cols=self._mamba_src_col_gpu,
                dst_cols=self._mamba_state_idx_gpu,
                num_reqs=num_reqs,
            )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported"
        assert model_specific_attn_metadata is None
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        # Prefer the promised bound: a capture dummy's measured max is its even
        # split, not the length the graph must replay.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            # Capture with worst-case max_seq_len so the graph is valid at any replay.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        is_prefilling_np = input_batch.is_prefilling_np
        if input_batch.prefill_runs_as_decode_np is not None:
            # A prompt tail the scheduler padded with placeholder drafts must run
            # as a spec-decode row: the prefill kernels can't roll them back.
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        if not for_capture and self.num_speculative_tokens > 0:
            accepted_batch = self._mamba_num_accepted_tokens_batch
            if accepted_batch is None:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            else:
                num_accepted_tokens = accepted_batch[:num_reqs]
                num_accepted_tokens[input_batch.num_reqs :].fill_(1)
            num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
                input_batch.idx_mapping
            ]

            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel. Decode rows without drafts stay spec rows:
            # only that path applies the previous step's accepted offset.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

        if self.prefix_caching:
            ctx = self._mamba_ctx
            assert ctx is not None
            aligned_index_builders = []
            for group_idx, group_id in enumerate(ctx.mamba_group_ids):
                for group in attn_groups[group_id]:
                    builder = group.get_metadata_builder(0)
                    if hasattr(builder, "mamba_aligned_state_indices"):
                        aligned_index_builders.append((group_idx, builder))
            if aligned_index_builders:
                if _R6F_ALIGNED_FAST:
                    all_group_indices = _r6f_aligned_state_indices(
                        ctx, input_batch.seq_lens, num_reqs
                    )
                else:
                    all_group_indices = ctx.compute_aligned_state_indices(
                        input_batch.seq_lens, num_reqs
                    )
                assert ctx.aligned_state_indices is not None
                for group_idx, builder in aligned_index_builders:
                    aligned = all_group_indices[group_idx]
                    builder.mamba_aligned_state_indices = aligned
                    if isinstance(builder, Mamba2AttentionMetadataBuilder):
                        graph_size = builder.decode_cudagraph_max_bs
                        accepted = self._mamba_num_accepted_tokens_batch
                        builder.bind_mrv2_graph_inputs(
                            ctx.aligned_state_indices[group_idx, :graph_size],
                            None if accepted is None else accepted[:graph_size],
                        )

        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            mamba_prefill_checkpoints=input_batch.mamba_prefill_checkpoints,

            q36_req_slots=None
            if (self._q36_gdn is None or for_capture)
            else input_batch.idx_mapping,
        )
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            model_specific_attn_metadata=mamba_attn_metadata,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
        )
        if self._use_replayssm_trackers:
            self._replayssm_query_start_loc = None
            mamba_metadata = next(
                (
                    metadata
                    for metadata in attn_metadata.values()
                    if isinstance(metadata, Mamba2AttentionMetadata)
                ),
                None,
            )
            # Autotune dummy runs and draft capture can omit Mamba metadata.
            if mamba_metadata is not None:
                self._replayssm_query_start_loc = input_batch.query_start_loc
                replayssm_prefilling = (
                    torch.arange(num_reqs, device="cpu") >= mamba_metadata.num_decodes
                )
                async_tensor_h2d(
                    replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
                )
        if self.recoverssm is not None:
            self.recoverssm.record_step(
                attn_metadata, attn_groups, for_capture=for_capture
            )
        return attn_metadata

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # Chunked prefill does not sample a token, so num_sampled can be 0.
        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            if not isinstance(num_sampled, int):
                # idx_mapping may contain -1 sentinels (filtered rows) under PP; the
                # kernel skips them rather than scattering with a host-side gather.

                _r5_setup = _r5_mtp_setup()

                def _scatter():
                    _scatter_num_accepted_kernel[(num_reqs,)](
                        idx_mapping,
                        num_sampled,
                        self.num_accepted_tokens_gpu,
                    )

                if not (
                    _r5_setup is not None
                    and _r5_setup.pending() is not None
                    and _r5_setup.defer_num_accepted(
                        idx_mapping, num_sampled, self.num_accepted_tokens_gpu, _scatter
                    )
                ):
                    _scatter()
            else:
                # Fill with single value.
                _fill_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    self.num_accepted_tokens_gpu,
                    max(num_sampled, 1),
                )

        if self.recoverssm is not None:
            self.recoverssm.commit_step(
                num_sampled,
                idx_mapping,
                state_indices=(
                    self._mamba_state_idx_gpu if self.prefix_caching else None
                ),
                num_accepted_tokens=self.num_accepted_tokens_gpu,
            )

        if not num_reqs:
            return

        if self._q36_gdn is not None:
            pc = self.prefix_caching and num_computed_tokens is not None
            self._q36_gdn.end_step(
                idx_mapping,
                num_sampled,
                num_computed_tokens if pc else None,
                self._mamba_state_idx_gpu if pc else None,
            )
            return

        # Save the running state at a crossed block boundary when spec-decode
        # acceptance leaves the sequence non-block-aligned. num_computed_tokens
        # already holds the post-step advanced count.
        if (
            self.prefix_caching
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
        ):
            self._mamba_ctx.run_fused_postprocess_align(
                num_reqs,
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
            )

        self._publish_replayssm_trackers(
            idx_mapping,
            num_computed_tokens,
        )

    def _publish_replayssm_trackers(
        self,
        idx_mapping: torch.Tensor,
        num_computed_tokens: torch.Tensor | None,
    ) -> None:
        """Commit the accepted target transition to ReplaySSM trackers."""
        num_reqs = idx_mapping.shape[0]
        if not self._use_replayssm_trackers:
            return

        assert num_computed_tokens is not None
        query_start_loc, self._replayssm_query_start_loc = (
            self._replayssm_query_start_loc,
            None,
        )
        assert query_start_loc is not None, (
            "ReplaySSM postprocess requires the query_start_loc from "
            "the forward that produced this acceptance"
        )
        ctx = self._mamba_ctx
        assert ctx is not None and ctx.is_initialized
        replayssm = ctx.replayssm
        assert replayssm is not None
        replayssm.postprocess(
            idx_mapping=idx_mapping,
            query_metadata=query_start_loc,
            query_metadata_is_cumulative=True,
            num_computed_tokens=num_computed_tokens,
            num_computed_is_post_step=True,
            # Prefix migration can reset the live buffer to one for the
            # next step; use its snapshot in that case. Mode none never
            # runs the migration kernel, so the acceptance buffer is exact.
            num_accepted_tokens=(
                ctx.num_accepted_tokens_snapshot
                if self.prefix_caching
                else self.num_accepted_tokens_gpu
            ),
            is_prefilling=self._is_prefilling_gpu[:num_reqs],
            live_cols=(self._mamba_state_idx_gpu if self.prefix_caching else None),
            num_reqs=num_reqs,
        )


@triton.jit
def _scatter_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_sampled_ptr,  # [num_reqs]
    num_accepted_ptr,  # [max_num_reqs]
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + row)
    tl.store(num_accepted_ptr + req_state_idx, tl.maximum(num_sampled, 1))


@triton.jit
def _fill_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_accepted_ptr,  # [max_num_reqs]
    num_sampled,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    tl.store(num_accepted_ptr + req_state_idx, num_sampled)
