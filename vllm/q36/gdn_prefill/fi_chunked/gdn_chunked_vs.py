# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import math
from typing import Optional, Type, Tuple

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.utils import TensorMapManager, TensorMapUpdateMode
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.cute.testing as testing

try:
    from cutlass.cute.nvgpu.cpasync import TmaInfo
except ImportError:
    from cutlass.base_dsl import (
        extract_mlir_values as _emv,
        new_from_mlir_values as _nfmv,
        extract_mlir_attributes as _ema,
        get_mlir_types as _gmt,
    )

    class TmaInfo:  # type: ignore[no-redef]

        def __init__(self, atom, tma_tensor, smem_layout=None):
            self._atom = atom
            self._tma_tensor = tma_tensor

        @property
        def atom(self):
            return self._atom

        @property
        def tma_tensor(self):
            return self._tma_tensor

        def __extract_mlir_values__(self):
            return _emv(self._atom) + _emv(self._tma_tensor)

        def __extract_mlir_attributes__(self):
            return _ema(self._atom) + _ema(self._tma_tensor)

        def __new_from_mlir_values__(self, values):
            n = len(_gmt(self._atom))
            return TmaInfo(
                _nfmv(self._atom, values[:n]),
                _nfmv(self._tma_tensor, values[n:]),
            )

        def __iter__(self):
            yield self._atom
            yield self._tma_tensor

        def __getitem__(self, i):
            return (self._atom, self._tma_tensor)[i]

        def __len__(self):
            return 2

def _wrap_tma(ret):

    if isinstance(ret, TmaInfo):
        return ret

    return TmaInfo(ret[0], ret[1])

from .gdn_sched_vs import (
    GDNTileSchedulerParams,
    GDNTileScheduler,
)

class GatedDeltaNetChunkedKernel:

    arch = "sm_100"
    bytes_per_tensormap = 128

    q36k_state_dim = 128

    inverse_group_barrier_id = 5

    state_load_l1c_evict_priority = cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE
    num_tensormaps = 4

    def __init__(
        self,
        io_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        state_dtype: Type[cutlass.Numeric],
        mma_tiler_qk: Tuple[int, int, int],
        mma_tiler_qs: Tuple[int, int, int],
        mma_tiler_qkv: Tuple[int, int, int],
        mma_tiler_kv: Tuple[int, int, int],
        max_active_clusters: int,
        num_sm: int,
        is_GQA: bool,
        use_initial_state: bool,
        inverse_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        store_final_state: bool = True,
        enable_checkpoints: bool = False,
        is_persistent: bool = True,
        v_split: int = 1,
        cg0_split: bool = False,
        c1_reorder: bool = False,
        cg1_warpgroups: int = 1,
        o_store: str = "tma",
        live_count: bool = False,
    ):

        assert v_split in (1, 2), v_split
        self.v_split = v_split

        self.cg0_split = bool(cg0_split) and v_split == 2 and use_initial_state

        self.c1_reorder = bool(c1_reorder) and use_initial_state
        self.dv_tile = 128 // v_split

        assert o_store in ("tma", "cg1"), o_store
        assert o_store == "tma" or not self.c1_reorder, "c1_reorder drains O through the O pipeline"
        self.o_store = o_store
        self.io_dtype = io_dtype
        self.acc_dtype = acc_dtype
        self.state_dtype = state_dtype
        self.mma_tiler_qk = mma_tiler_qk
        self.mma_tiler_qs = mma_tiler_qs
        self.mma_tiler_qkv = mma_tiler_qkv
        self.mma_tiler_kv = mma_tiler_kv
        self.max_active_clusters = max_active_clusters
        self.num_sm = num_sm
        self.is_GQA = is_GQA
        self.inverse_dtype = inverse_dtype
        self.use_initial_state = use_initial_state
        self.store_final_state = store_final_state
        self.enable_checkpoints = enable_checkpoints
        self.is_persistent = is_persistent

        self.live_count = live_count

        self.compute_group_0_warp_ids = [0, 1, 2, 3]

        assert cg1_warpgroups in (1, 2), cg1_warpgroups
        self.cg1_warpgroups = cg1_warpgroups
        self.compute_group_1_warp_ids = [4, 5, 6, 7] + ([12, 13, 14, 15] if cg1_warpgroups == 2 else [])
        self.mma_warp_id = 8
        self.tma_qkv_warp_id = 9

        self.mma_cg1_warp_id = 10

        self.epilogue_warp_id = 11

        self.load_gate_beta_warp_id = self.epilogue_warp_id

        self.num_regs_compute_group_0 = 224
        self.num_regs_compute_group_1 = 256
        self.num_regs_other = 24
        if not self.use_initial_state:

            self.num_regs_compute_group_1 = 232
            self.num_regs_other = 48
        if cg1_warpgroups == 2:

            assert self.use_initial_state, "cg1_warpgroups=2 needs use_initial_state"
            self.num_regs_compute_group_1 = 128

        self.threads_per_cta = 32 * (
            len(
                (
                    self.mma_warp_id,
                    self.tma_qkv_warp_id,
                    self.mma_cg1_warp_id,
                    self.epilogue_warp_id,
                )
            )
            + len(self.compute_group_0_warp_ids)
            + len(self.compute_group_1_warp_ids)
        )

        self.use_2cta_instrs = False
        self.cluster_shape_mnk = (1, 1, 1)

        self.launch_cluster = (2, 1, 1) if self.cg0_split else (1, 1, 1)
        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )
        self.occupancy = 1
        self.threads_per_warp = 32
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch)

        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_warp
            * len(
                (
                    self.mma_warp_id,
                    self.mma_cg1_warp_id,
                    *self.compute_group_0_warp_ids,
                    *self.compute_group_1_warp_ids,
                )
            ),
        )
        self.inverse_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp * len(self.compute_group_0_warp_ids),
        )
        self.init_state_store_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp * len(self.compute_group_1_warp_ids),
        )

        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=self.threads_per_warp * len(self.compute_group_1_warp_ids),
        )

    def _setup_attributes(self):

        self.smem_q_stages = 2

        self.smem_k_stages = 4

        self.smem_v_stages = 3

        self.smem_ainv_stages = 3
        self.smem_qk_stages = 2

        self.smem_o_stages = 2

        self.smem_gate_stages = 5

        self.smem_beta_stages = 5

        self.tmem_kv_acc_stages = 1
        self.tmem_q_state_acc_stages = 1
        self.tmem_state_inp_stages = 1
        self.tmem_shared_inp_stages = 2

        self.tmem_cg0_shared_acc_stages = 2
        self.tmem_cg1_shared_acc_stages = 1

        self.tmem_state_offset = 0
        self.tmem_q_state_offset = (
            self.tmem_state_offset + self.tmem_kv_acc_stages * 128
        )
        self.tmem_state_inp_offset = (
            self.tmem_q_state_offset + self.tmem_q_state_acc_stages * 64
        )
        self.tmem_cg0_shared_acc_offset = (
            self.tmem_state_inp_offset + self.tmem_state_inp_stages * 64
        )
        self.tmem_cg1_shared_acc_offset = (
            self.tmem_cg0_shared_acc_offset + self.tmem_cg0_shared_acc_stages * 64
        )
        self.tmem_shared_inp_offset = (
            self.tmem_cg1_shared_acc_offset + self.tmem_cg1_shared_acc_stages * 64
        )

        self.buffer_align_bytes = 1024

    @staticmethod
    def can_implement(
        io_dtype,
        acc_dtype,
        inverse_dtype,
        mma_tiler_qk,
        mma_tiler_qs,
        mma_tiler_qkv,
        mma_tiler_kv,
    ):

        if io_dtype not in [cutlass.Float16, cutlass.BFloat16]:
            raise testing.CantImplementError(
                f"io_dtype={io_dtype} not supported; only Float16 and BFloat16 are supported"
            )
        if acc_dtype != cutlass.Float32:
            raise testing.CantImplementError(
                f"acc_dtype={acc_dtype} not supported; only Float32 is supported"
            )
        if inverse_dtype != io_dtype:
            raise testing.CantImplementError(
                f"inverse_dtype={inverse_dtype} must match io_dtype={io_dtype}"
            )
        if mma_tiler_qk != (64, 64, 128):
            raise testing.CantImplementError(
                f"mma_tiler_qk={mma_tiler_qk} not supported; only (64, 64, 128) is supported"
            )
        if mma_tiler_qs not in ((128, 64, 128), (64, 64, 128)):
            raise testing.CantImplementError(
                f"mma_tiler_qs={mma_tiler_qs} not supported; only (128, 64, 128) is supported"
            )
        if mma_tiler_qkv not in ((128, 64, 64), (64, 64, 64)):
            raise testing.CantImplementError(
                f"mma_tiler_qkv={mma_tiler_qkv} not supported; only (128, 64, 64) is supported"
            )
        if mma_tiler_kv not in ((128, 128, 64), (64, 128, 64)):
            raise testing.CantImplementError(
                f"mma_tiler_kv={mma_tiler_kv} not supported; only (128, 128, 64) is supported"
            )

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        o: cute.Tensor,
        cu_seqlens: cute.Tensor,
        s_in: Optional[cute.Tensor],
        s_out: Optional[cute.Tensor],
        s_indices: Optional[cute.Tensor],
        s_checkpoints: Optional[cute.Tensor],
        cu_checkpoints: Optional[cute.Tensor],
        checkpoint_every_n_tokens: cutlass.Int32,
        scale: cutlass.Float32,
        tensormap_workspace: cute.Tensor,
        stream: cuda.CUstream,
        n_live: Optional[cute.Tensor] = None,
    ):

        self.b_t = 64
        h_q = q.shape[1]
        h_v = v.shape[1]
        batch_size = cu_seqlens.shape[0] // 2

        self._setup_attributes()

        if cutlass.const_expr(self.is_GQA):
            h_r = h_q // h_v
            h_qv = h_v
            q = cute.make_tensor(
                q.iterator,
                cute.make_layout(
                    (q.shape[0], q.shape[2], (h_r, h_v)),
                    stride=(q.stride[0], q.stride[2], (q.stride[1], h_r * q.stride[1])),
                ),
            )
            k = cute.make_tensor(
                k.iterator,
                cute.make_layout(
                    (k.shape[0], k.shape[2], (h_r, h_v)),
                    stride=(k.stride[0], k.stride[2], (0, k.stride[1])),
                ),
            )
            v = cute.make_tensor(
                v.iterator,
                cute.make_layout(
                    (v.shape[2], v.shape[0], (h_r, h_v)),
                    stride=(v.stride[2], v.stride[0], (0, v.stride[1])),
                ),
            )
        else:
            h_r = h_v // h_q
            h_qv = h_q
            q = cute.make_tensor(
                q.iterator,
                cute.make_layout(
                    (q.shape[0], q.shape[2], (h_r, h_q)),
                    stride=(q.stride[0], q.stride[2], (0, q.stride[1])),
                ),
            )
            k = cute.make_tensor(
                k.iterator,
                cute.make_layout(
                    (k.shape[0], k.shape[2], (h_r, h_q)),
                    stride=(k.stride[0], k.stride[2], (0, k.stride[1])),
                ),
            )
            v = cute.make_tensor(
                v.iterator,
                cute.make_layout(
                    (v.shape[2], v.shape[0], (h_r, h_q)),
                    stride=(v.stride[2], v.stride[0], (v.stride[1], h_r * v.stride[1])),
                ),
            )

        gate = cute.make_tensor(
            gate.iterator,
            cute.make_layout(
                (gate.shape[0], (h_r, h_qv)),
                stride=(gate.stride[0], (gate.stride[1], h_r * gate.stride[1])),
            ),
        )
        beta = cute.make_tensor(
            beta.iterator,
            cute.make_layout(
                (beta.shape[0], (h_r, h_qv)),
                stride=(beta.stride[0], (beta.stride[1], h_r * beta.stride[1])),
            ),
        )
        o = cute.make_tensor(
            o.iterator,
            cute.make_layout(
                (o.shape[2], o.shape[0], (h_r, h_qv)),
                stride=(o.stride[2], o.stride[0], (o.stride[1], h_r * o.stride[1])),
            ),
        )

        sd = self.q36k_state_dim
        if cutlass.const_expr(s_in is not None):
            s_in = cute.make_tensor(
                s_in.iterator,
                cute.make_layout(
                    (sd, sd, (h_r, h_qv), s_in.shape[0]),
                    stride=(sd, 1, (sd * sd, h_r * sd * sd), cute.assume(s_in.stride[0], divby=8)),
                ),
            )
        if cutlass.const_expr(s_out is not None):
            s_out = cute.make_tensor(
                s_out.iterator,
                cute.make_layout(
                    (sd, sd, (h_r, h_qv), s_out.shape[0]),
                    stride=(sd, 1, (sd * sd, h_r * sd * sd), cute.assume(s_out.stride[0], divby=8)),
                ),
            )
        if cutlass.const_expr(self.enable_checkpoints):
            s_checkpoints = cute.make_tensor(
                s_checkpoints.iterator,
                cute.make_layout(
                    (sd, sd, (h_r, h_qv), s_checkpoints.shape[0]),
                    stride=(sd, 1, (sd * sd, h_r * sd * sd), cute.assume(s_checkpoints.stride[0], divby=8)),
                ),
            )

        def _mma_op(mma_tiler, a_major, b_major, OperandSourceA):

            return tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (mma_tiler[0], mma_tiler[1], 16),
                self.cta_group,
                OperandSourceA,
                a_major,
                b_major,
            )

        tiled_mma_qk = cute.make_tiled_mma(
            _mma_op(
                self.mma_tiler_qk,
                OperandMajorMode.K,
                OperandMajorMode.K,
                tcgen05.OperandSource.SMEM,
            )
        )

        tiled_mma_qs = cute.make_tiled_mma(
            _mma_op(
                self.mma_tiler_qs,
                OperandMajorMode.K,
                OperandMajorMode.K,
                tcgen05.OperandSource.TMEM,
            )
        )

        tiled_mma_qkv = cute.make_tiled_mma(
            _mma_op(
                self.mma_tiler_qkv,
                OperandMajorMode.K,
                OperandMajorMode.K,
                tcgen05.OperandSource.TMEM,
            )
        )

        tiled_mma_qkv_ring = cute.make_tiled_mma(
            _mma_op(
                (128, 64, 64),
                OperandMajorMode.K,
                OperandMajorMode.K,
                tcgen05.OperandSource.TMEM,
            )
        )

        tiled_mma_qkv_ss = cute.make_tiled_mma(
            _mma_op(
                self.mma_tiler_qkv,
                OperandMajorMode.MN,
                OperandMajorMode.K,
                tcgen05.OperandSource.SMEM,
            )
        )

        tiled_mma_kv = cute.make_tiled_mma(
            _mma_op(
                self.mma_tiler_kv,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                tcgen05.OperandSource.TMEM,
            )
        )

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_qk.thr_id.shape,),
        )

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_qk, self.mma_tiler_qk, self.io_dtype, self.smem_q_stages
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_qk, self.mma_tiler_qk, self.io_dtype, self.smem_k_stages
        )
        k_trans_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_kv, self.mma_tiler_kv, self.io_dtype, self.smem_k_stages
        )

        v_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_qkv_ss, self.mma_tiler_qkv, self.io_dtype, self.smem_v_stages
        )

        ainv_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_qkv,
            self.mma_tiler_qkv,
            self.io_dtype,
            self.smem_ainv_stages,
        )
        ainv_cal_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_qkv,
            self.mma_tiler_qkv,
            self.inverse_dtype,
            self.smem_ainv_stages,
        )
        ainv_cal_smem_elements = (
            0
            if self.inverse_dtype == self.io_dtype
            else cute.cosize(ainv_cal_smem_layout_staged)
        )

        qk_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_qkv, self.mma_tiler_qkv, self.io_dtype, self.smem_qk_stages
        )

        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.io_dtype,
            cutlass.utils.LayoutEnum.from_tensor(o),
            self.mma_tiler_qkv[:2],
            self.smem_o_stages,
        )

        cumsumlog_smem_layout_staged = cute.make_layout(
            (self.b_t, 1, self.smem_gate_stages)
        )
        beta_smem_layout_staged = cute.make_layout((self.b_t, 1, self.smem_beta_stages))

        @cute.struct
        class SharedStorage:

            load_k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.smem_k_stages * 2]

            load_q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.smem_q_stages * 2]

            load_v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.smem_v_stages * 2]

            load_gate_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.smem_gate_stages * 2
            ]

            load_beta_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.smem_beta_stages * 2
            ]

            q_state_acc_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.tmem_q_state_acc_stages * 2
            ]

            kv_acc_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.tmem_kv_acc_stages * 2
            ]

            cg0_shared_acc_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.tmem_cg0_shared_acc_stages * 2
            ]

            cg1_shared_acc_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.tmem_cg1_shared_acc_stages * 2
            ]

            ainv_ready_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.smem_ainv_stages * 2
            ]

            qk_ready_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.smem_qk_stages * 2
            ]
            state_inp_ready_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.tmem_state_inp_stages * 2
            ]

            vks_ready_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            nv_ready_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            decay_v_ready_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]

            o_store_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.smem_o_stages * 2
            ]

            tmem_holding_buf: cutlass.Int32

            sQ: cute.struct.Align[
                cute.struct.MemRange[self.io_dtype, cute.cosize(q_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.io_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

            sV: cute.struct.Align[
                cute.struct.MemRange[self.io_dtype, cute.cosize(v_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

            sAinv: cute.struct.Align[
                cute.struct.MemRange[
                    self.io_dtype, cute.cosize(ainv_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

            sAinvCal: cute.struct.Align[
                cute.struct.MemRange[self.inverse_dtype, ainv_cal_smem_elements],
                self.buffer_align_bytes,
            ]

            sQk: cute.struct.Align[
                cute.struct.MemRange[self.io_dtype, cute.cosize(qk_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sO: cute.struct.Align[
                cute.struct.MemRange[self.io_dtype, cute.cosize(o_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

            cumsumlog: cute.struct.MemRange[
                cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged)
            ]
            cumprod: cute.struct.MemRange[
                cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged)
            ]
            beta: cute.struct.MemRange[
                cutlass.Float32, cute.cosize(beta_smem_layout_staged)
            ]

        self.shared_storage = SharedStorage

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])

        tma_q = _wrap_tma(
            cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                q,
                q_smem_layout,
                self.mma_tiler_qk,
                tiled_mma_qk,
                self.cluster_layout_vmnk.shape,
            )
        )
        tma_k = _wrap_tma(
            cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op,
                k,
                k_smem_layout,
                self.mma_tiler_qk,
                tiled_mma_qk,
                self.cluster_layout_vmnk.shape,
            )
        )
        tma_v = _wrap_tma(
            cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                v,
                v_smem_layout,
                self.mma_tiler_qkv,
                tiled_mma_qkv_ss,
                self.cluster_layout_vmnk.shape,
            )
        )

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_o = _wrap_tma(
            cpasync.make_tiled_tma_atom(
                tma_store_op,
                o,
                o_smem_layout,
                self.mma_tiler_qkv[:2],
            )
        )

        self.tma_q_bytes = cute.size_in_bytes(self.io_dtype, q_smem_layout)
        if cutlass.const_expr(self.cg0_split):

            self.ainv_stage_bytes = cute.size_in_bytes(self.io_dtype, cute.select(ainv_smem_layout_staged, mode=[0, 1, 2]))
            self.qk_stage_bytes = cute.size_in_bytes(self.io_dtype, cute.select(qk_smem_layout_staged, mode=[0, 1, 2]))
        self.tma_k_bytes = cute.size_in_bytes(self.io_dtype, k_smem_layout)
        self.tma_v_bytes = cute.size_in_bytes(self.io_dtype, v_smem_layout)
        self.tma_o_bytes = cute.size_in_bytes(self.io_dtype, o_smem_layout)

        scheduler_params = GDNTileSchedulerParams(
            num_seqs=batch_size,
            num_q_heads=h_q,
            num_v_heads=h_v,
            is_GQA=self.is_GQA,
            is_persistent=self.is_persistent,
            v_split=self.v_split,
        )
        grid_shape = GDNTileScheduler.get_grid_shape(
            scheduler_params, self.max_active_clusters
        )

        self.kernel(
            tiled_mma_qk,
            tiled_mma_qkv_ring,
            tiled_mma_qs,
            tiled_mma_qkv,
            tiled_mma_qkv_ss,
            tiled_mma_kv,
            tma_q,
            tma_k,
            tma_v,
            gate,
            beta,
            tma_o,
            cu_seqlens,
            s_in,
            s_out,
            s_indices,
            s_checkpoints,
            cu_checkpoints,
            checkpoint_every_n_tokens,
            scale,
            q_smem_layout_staged,
            k_smem_layout_staged,
            k_trans_smem_layout_staged,
            v_smem_layout_staged,
            cumsumlog_smem_layout_staged,
            beta_smem_layout_staged,
            ainv_smem_layout_staged,
            ainv_cal_smem_layout_staged,
            qk_smem_layout_staged,
            o_smem_layout_staged,
            scheduler_params,
            q,
            k,
            v,
            o,
            tensormap_workspace,
            n_live,
        ).launch(
            grid=grid_shape,
            block=(self.threads_per_cta, 1, 1),
            cluster=self.launch_cluster,
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,

        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qkv_ring: cute.TiledMma,

        tiled_mma_qs: cute.TiledMma,

        tiled_mma_qkv: cute.TiledMma,

        tiled_mma_qkv_ss: cute.TiledMma,

        tiled_mma_kv: cute.TiledMma,

        tma_q: TmaInfo,
        tma_k: TmaInfo,
        tma_v: TmaInfo,
        mGate: cute.Tensor,
        mBeta: cute.Tensor,
        tma_o: TmaInfo,

        cu_seqlens: cute.Tensor,

        mS_init: Optional[cute.Tensor],

        mS_out: Optional[cute.Tensor],
        mS_indices: Optional[cute.Tensor],
        mS_checkpoints: Optional[cute.Tensor],
        cu_checkpoints: Optional[cute.Tensor],
        checkpoint_every_n_tokens: cutlass.Int32,
        scale: cutlass.Float32,

        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        k_trans_smem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        cumsumlog_smem_layout_staged: cute.Layout,
        beta_smem_layout_staged: cute.Layout,
        ainv_smem_layout_staged: cute.ComposedLayout,
        ainv_cal_smem_layout_staged: cute.ComposedLayout,
        qk_smem_layout_staged: cute.ComposedLayout,
        o_smem_layout_staged: cute.ComposedLayout,

        scheduler_params: GDNTileSchedulerParams,

        mQ,
        mK,
        mV,

        mO,

        tensormap_workspace: cute.Tensor,

        n_live: Optional[cute.Tensor],
    ):

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, bidz = cute.arch.block_idx()
        grid_dim = cute.arch.grid_dim()

        if cutlass.const_expr(self.live_count):
            assert n_live is not None, "n_live must be provided if live_count is True"
            live_seqs = cutlass.Int32(n_live[0])
            scheduler_params = GDNTileSchedulerParams(
                scheduler_params.num_seqs,
                scheduler_params.num_q_heads,
                scheduler_params.num_v_heads,
                scheduler_params.is_GQA,
                scheduler_params.is_persistent,
                live_seqs * (scheduler_params.num_o_heads * self.v_split),
                scheduler_params.num_seqs_fdd,
                scheduler_params.num_heads_fdd,
                v_split=self.v_split,
            )

        if cutlass.const_expr(self.use_initial_state):
            assert mS_init is not None, (
                "mS_init must be provided if use_initial_state is True"
            )
        else:
            assert mS_init is None, "mS_init must be None if use_initial_state is False"
        if cutlass.const_expr(self.store_final_state):
            assert mS_out is not None, (
                "mS_out must be provided if store_final_state is True"
            )
        else:
            assert mS_out is None, "mS_out must be None if store_final_state is False"

        cta_linear_idx = bidz * grid_dim[1] * grid_dim[0] + bidy * grid_dim[0] + bidx

        tensormap_manager = TensorMapManager(
            TensorMapUpdateMode.GMEM, self.bytes_per_tensormap
        )

        tensormap_workspace = self.initialize_workspace(tensormap_workspace, grid_dim)
        tensormap_q_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 0, None)].iterator
        )
        tensormap_k_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 1, None)].iterator
        )
        tensormap_v_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 2, None)].iterator
        )
        tensormap_o_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 3, None)].iterator
        )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        sQ = storage.sQ.get_tensor(
            q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner
        )
        sK = storage.sK.get_tensor(
            k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner
        )
        sK_trans = storage.sK.get_tensor(
            k_trans_smem_layout_staged.outer, swizzle=k_trans_smem_layout_staged.inner
        )
        sV = storage.sV.get_tensor(
            v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner
        )

        sAinv = storage.sAinv.get_tensor(
            ainv_smem_layout_staged.outer, swizzle=ainv_smem_layout_staged.inner
        )
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            sAinvCal = sAinv
        else:
            sAinvCal = storage.sAinvCal.get_tensor(
                ainv_cal_smem_layout_staged.outer,
                swizzle=ainv_cal_smem_layout_staged.inner,
            )

        sQk = storage.sQk.get_tensor(
            qk_smem_layout_staged.outer, swizzle=qk_smem_layout_staged.inner
        )
        sO = storage.sO.get_tensor(
            o_smem_layout_staged.outer, swizzle=o_smem_layout_staged.inner
        )

        sCumsumlog = storage.cumsumlog.get_tensor(cumsumlog_smem_layout_staged)
        sCumprod = storage.cumprod.get_tensor(cumsumlog_smem_layout_staged)
        sBeta = storage.beta.get_tensor(beta_smem_layout_staged)

        if warp_idx == self.mma_warp_id:
            cpasync.prefetch_descriptor(tma_q.atom)
            cpasync.prefetch_descriptor(tma_k.atom)
            cpasync.prefetch_descriptor(tma_v.atom)
            cpasync.prefetch_descriptor(tma_o.atom)

        tmem = cutlass.utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,

            allocator_warp_id=self.compute_group_1_warp_ids[0],
        )

        def _cg(num_threads):
            return pipeline.CooperativeGroup(pipeline.Agent.Thread, num_threads)

        cg_tma = _cg(len([self.tma_qkv_warp_id]))

        cg_gate = _cg(self.threads_per_warp * len([self.load_gate_beta_warp_id]))

        cg_mma = _cg(len([self.mma_warp_id]))
        cg_mma_both = _cg(len([self.mma_warp_id, self.mma_cg1_warp_id]))

        cg_cg0 = _cg(self.threads_per_warp * len(self.compute_group_0_warp_ids))

        cg_cg1 = _cg(self.threads_per_warp * len(self.compute_group_1_warp_ids))

        cg_cg1_v = _cg(len(self.compute_group_1_warp_ids))

        cg_both = _cg(
            self.threads_per_warp * len(self.compute_group_0_warp_ids)
            + self.threads_per_warp * len(self.compute_group_1_warp_ids)
        )

        cg_epi = _cg(self.threads_per_warp * len([self.epilogue_warp_id]))

        load_k_producer, load_k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.smem_k_stages,
            producer_group=cg_tma,
            consumer_group=cg_mma_both,
            tx_count=self.tma_k_bytes,
            barrier_storage=storage.load_k_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.smem_q_stages,
            producer_group=cg_tma,
            consumer_group=cg_mma_both,
            tx_count=self.tma_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_v_producer, load_v_consumer = pipeline.PipelineTmaAsync.create(
            num_stages=self.smem_v_stages,
            producer_group=cg_tma,
            consumer_group=cg_cg1_v,
            tx_count=self.tma_v_bytes,
            barrier_storage=storage.load_v_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        load_gate_producer, load_gate_consumer = pipeline.PipelineAsync.create(
            num_stages=self.smem_gate_stages,
            producer_group=cg_gate,
            consumer_group=cg_both,
            barrier_storage=storage.load_gate_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        load_beta_producer, load_beta_consumer = pipeline.PipelineCpAsync.create(
            num_stages=self.smem_beta_stages,
            producer_group=cg_gate,
            consumer_group=cg_cg0,
            barrier_storage=storage.load_beta_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        kv_acc_producer, kv_acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.tmem_kv_acc_stages,
            producer_group=cg_mma,
            consumer_group=cg_cg1,
            barrier_storage=storage.kv_acc_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        q_state_acc_producer, q_state_acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.tmem_q_state_acc_stages,
            producer_group=cg_mma,
            consumer_group=cg_cg1,
            barrier_storage=storage.q_state_acc_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        cg0_shared_acc_producer, cg0_shared_acc_consumer = (
            pipeline.PipelineUmmaAsync.create(
                num_stages=self.tmem_cg0_shared_acc_stages,
                producer_group=cg_mma,
                consumer_group=cg_cg0,
                barrier_storage=storage.cg0_shared_acc_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )

        cg1_shared_acc_producer, cg1_shared_acc_consumer = (
            pipeline.PipelineUmmaAsync.create(
                num_stages=self.tmem_cg1_shared_acc_stages,
                producer_group=cg_mma,
                consumer_group=cg_cg1,
                barrier_storage=storage.cg1_shared_acc_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )

        a_inv_ready_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=self.smem_ainv_stages,
            producer_group=(_cg(1) if self.cg0_split else cg_cg0),
            consumer_group=(_cg(2) if self.cg0_split else cg_mma),
            barrier_storage=storage.ainv_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        if cutlass.const_expr(self.cg0_split):

            a_inv_ready_pipe = pipeline.PipelineAsyncUmma(
                a_inv_ready_pipe.sync_object_full,
                a_inv_ready_pipe.sync_object_empty,
                a_inv_ready_pipe.num_stages,
                None,
                3,
                a_inv_ready_pipe.cta_group,
            )
        self._a_inv_ready_pipe = a_inv_ready_pipe
        a_inv_ready_producer, a_inv_ready_consumer = a_inv_ready_pipe.make_participants()

        qk_ready_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=self.smem_qk_stages,
            producer_group=(_cg(1) if self.cg0_split else cg_cg0),
            consumer_group=(_cg(2) if self.cg0_split else cg_mma),
            barrier_storage=storage.qk_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        if cutlass.const_expr(self.cg0_split):

            qk_ready_pipe = pipeline.PipelineAsyncUmma(
                qk_ready_pipe.sync_object_full,
                qk_ready_pipe.sync_object_empty,
                qk_ready_pipe.num_stages,
                None,
                3,
                qk_ready_pipe.cta_group,
            )
        self._qk_ready_pipe = qk_ready_pipe
        qk_ready_producer, qk_ready_consumer = qk_ready_pipe.make_participants()

        state_inp_ready_producer, state_inp_ready_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=self.tmem_state_inp_stages,
                producer_group=cg_cg1,
                consumer_group=cg_mma,
                barrier_storage=storage.state_inp_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )

        vks_ready_producer, vks_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=cg_cg1,
            consumer_group=cg_mma,
            barrier_storage=storage.vks_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        nv_ready_producer, nv_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=cg_cg1,
            consumer_group=cg_mma,
            barrier_storage=storage.nv_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        decay_v_ready_producer, decay_v_ready_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg_cg1,
                consumer_group=cg_mma,
                barrier_storage=storage.decay_v_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )

        o_store_producer, o_store_consumer = pipeline.PipelineAsync.create(
            num_stages=self.smem_o_stages,
            producer_group=cg_cg1,
            consumer_group=cg_epi,
            barrier_storage=storage.o_store_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        if cutlass.const_expr(self.cg0_split):
            pipeline_init_arrive(cluster_shape_mn=cute.make_layout((2, 1)), is_relaxed=True)
        else:
            pipeline_init_arrive(is_relaxed=True)

        if cutlass.const_expr(self.cg0_split):
            pipeline_init_wait(cluster_shape_mn=cute.make_layout((2, 1)))
        else:
            pipeline_init_wait()
        if cutlass.const_expr(self.cg0_split):

            self._sAinv_base = storage.sAinv.data_ptr()
            self._sQk_base = storage.sQk.data_ptr()

            self._cta_rank = cute.arch.make_warp_uniform(bidx % 2)
            self._peer = 1 - self._cta_rank

        if (
            warp_idx >= self.compute_group_0_warp_ids[0]
            and warp_idx <= self.compute_group_0_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_compute_group_0)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, head_idx, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx] - batch_start)
                num_pairs = 2
                num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * num_pairs)

                sQk_pisl = self._transform_to_position_independent_layout(
                    sQk, qk_smem_layout_staged.inner
                )
                sAinv_pisl = self._transform_to_position_independent_layout(
                    sAinv, ainv_smem_layout_staged.inner
                )
                cg0_smem_args = (
                    sCumsumlog,
                    sBeta,
                    sAinv_pisl,
                    sAinvCal,
                    sQk_pisl,
                )

                for pair_idx in cutlass.range(num_pairs_b):
                    if cutlass.const_expr(self.cg0_split):
                        if (pair_idx & 1) == self._cta_rank:
                            (
                                load_gate_consumer,
                                load_beta_consumer,
                                cg0_shared_acc_consumer,
                                a_inv_ready_producer,
                                qk_ready_producer,
                            ) = self.compute_group_0_pair(
                                tidx,
                                tmem_ptr,
                                scale,
                                (tiled_mma_qk,),
                                cg0_smem_args,
                                (
                                    load_gate_consumer,
                                    load_beta_consumer,
                                    cg0_shared_acc_consumer,
                                    a_inv_ready_producer,
                                    qk_ready_producer,
                                ),
                                (pair_idx == 0, pair_idx < num_pairs_b - 1),
                            )
                        else:
                            (
                                load_gate_consumer,
                                load_beta_consumer,
                                cg0_shared_acc_consumer,
                                a_inv_ready_producer,
                                qk_ready_producer,
                            ) = self.cg0_skip_pair(
                                (
                                    load_gate_consumer,
                                    load_beta_consumer,
                                    cg0_shared_acc_consumer,
                                    a_inv_ready_producer,
                                    qk_ready_producer,
                                )
                            )
                    else:
                        (
                            load_gate_consumer,
                            load_beta_consumer,
                            cg0_shared_acc_consumer,
                            a_inv_ready_producer,
                            qk_ready_producer,
                        ) = self.compute_group_0_pair(
                            tidx,
                            tmem_ptr,
                            scale,
                            (tiled_mma_qk,),
                            cg0_smem_args,
                            (
                                load_gate_consumer,
                                load_beta_consumer,
                                cg0_shared_acc_consumer,
                                a_inv_ready_producer,
                                qk_ready_producer,
                            ),
                            (pair_idx == 0, pair_idx < num_pairs_b - 1),
                        )

                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            a_inv_ready_producer.tail()
            qk_ready_producer.tail()

        if (warp_idx % 8 >= 4) and (warp_idx < 8 * self.cg1_warpgroups):
            cute.arch.setmaxregister_increase(self.num_regs_compute_group_1)

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, head_idx, v_slice = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx] - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                if num_chunks_b > 0:
                    checkpoint_offset = 0
                    if cutlass.const_expr(self.enable_checkpoints):
                        checkpoint_offset = cu_checkpoints[batch_idx]
                    if cutlass.const_expr(self.use_initial_state):
                        kv_acc_producer = self._load_initial_state(
                            tidx,
                            mS_init,
                            mS_indices,
                            head_idx,
                            (batch_idx, v_slice),
                            tmem_ptr,
                            tiled_mma_kv,
                            kv_acc_producer,
                        )
                    sV_pisl = self._transform_to_position_independent_layout(
                        sV, v_smem_layout_staged.inner
                    )
                    sO_pisl = self._transform_to_position_independent_layout(
                        sO, o_smem_layout_staged.inner
                    )
                    num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * 2)
                    num_chunks_padded = num_pairs_b * 2
                    is_first_chunk = True
                    for chunk_iter in cutlass.range(num_chunks_padded):
                        (
                            load_v_consumer,
                            load_gate_consumer,
                            cg1_shared_acc_consumer,
                            kv_acc_consumer,
                            q_state_acc_consumer,
                            kv_acc_producer,
                            state_inp_ready_producer,
                            vks_ready_producer,
                            nv_ready_producer,
                            decay_v_ready_producer,
                            o_store_producer,
                            checkpoint_offset,
                        ) = self.compute_group_1_chunk(
                            tidx,
                            tmem_ptr,
                            scale,
                            (tiled_mma_kv, tiled_mma_qs, tiled_mma_qkv),
                            (sV_pisl, sCumsumlog, sCumprod, sBeta, sO_pisl),
                            (
                                mS_checkpoints,
                                checkpoint_offset,
                                checkpoint_every_n_tokens,
                                cu_checkpoints,
                                v_slice,
                            ),
                            (
                                load_v_consumer,
                                load_gate_consumer,
                                cg1_shared_acc_consumer,
                                kv_acc_consumer,
                                q_state_acc_consumer,
                                kv_acc_producer,
                                state_inp_ready_producer,
                                vks_ready_producer,
                                nv_ready_producer,
                                decay_v_ready_producer,
                                o_store_producer,
                            ),
                            (
                                chunk_iter,
                                num_pairs_b,
                                head_idx,
                                seqlen_b,
                                is_first_chunk,

                                (storage.sO.data_ptr(), mO, batch_start),
                            ),
                        )
                        is_first_chunk = False
                    if cutlass.const_expr(self.o_store == "cg1"):

                        self._cg1_o_store(
                            tidx, (num_chunks_padded - 1) & 1, num_chunks_padded - 1, seqlen_b, head_idx, v_slice,
                            (storage.sO.data_ptr(), mO, batch_start),
                        )
                    if cutlass.const_expr(self.c1_reorder):
                        q_state_acc_consumer, o_store_producer = self._cg1_o_drain(
                            tidx, tmem_ptr, tiled_mma_qs, sO_pisl, q_state_acc_consumer, o_store_producer
                        )
                    if cutlass.const_expr(
                        self.store_final_state or self.enable_checkpoints
                    ):
                        kv_acc_consumer = self._store_final_state(
                            tidx,
                            mS_out,
                            mS_indices,
                            head_idx,
                            (batch_idx, v_slice),
                            tmem_ptr,
                            tiled_mma_kv,
                            kv_acc_consumer,
                            seqlen_b,
                            mS_checkpoints,
                            checkpoint_offset,
                            checkpoint_every_n_tokens,
                            cu_checkpoints,
                        )
                    else:
                        kv_acc_handle = kv_acc_consumer.wait_and_advance()
                        kv_acc_handle.release()
                elif cutlass.const_expr(
                    self.store_final_state and self.use_initial_state
                ):
                    self._store_empty_final_state(
                        tidx,
                        mS_init,
                        mS_out,
                        mS_indices,
                        head_idx,
                        (batch_idx, v_slice),
                    )

                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()

            cute.arch.fence_view_async_tmem_load()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

            if cutlass.const_expr(self.o_store == "tma"):
                o_store_producer.tail()
            state_inp_ready_producer.tail()

        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, _, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx] - batch_start)
                num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * 2)
                for _pair_idx in cutlass.range(num_pairs_b):
                    if cutlass.const_expr(self.cg0_split):
                        if (_pair_idx & 1) == self._cta_rank:
                            (
                                cg0_shared_acc_producer,
                                load_k_consumer,
                                load_q_consumer,
                            ) = self.mma_cg0_pair(
                                tmem_ptr,
                                (tiled_mma_qk, tiled_mma_qkv_ring),
                                (sQ, sK),
                                (
                                    cg0_shared_acc_producer,
                                    load_k_consumer,
                                    load_q_consumer,
                                ),
                            )
                        else:

                            k0_h = load_k_consumer.wait_and_advance()
                            k1_h = load_k_consumer.wait_and_advance()
                            q0_h = load_q_consumer.wait_and_advance()
                            q1_h = load_q_consumer.wait_and_advance()
                            q0_h.release()
                            q1_h.release()
                            k0_h.release()
                            k1_h.release()
                    else:
                        (
                            cg0_shared_acc_producer,
                            load_k_consumer,
                            load_q_consumer,
                        ) = self.mma_cg0_pair(
                            tmem_ptr,
                            (tiled_mma_qk, tiled_mma_qkv_ring),
                            (sQ, sK),
                            (
                                cg0_shared_acc_producer,
                                load_k_consumer,
                                load_q_consumer,
                            ),
                        )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()

            cg0_shared_acc_producer.tail()

        elif warp_idx == self.mma_cg1_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, _, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx] - batch_start)
                num_chunks = cute.ceil_div(seqlen_b, self.b_t * 2) * 2

                run_cg1_mma = num_chunks > 0
                if cutlass.const_expr(self.use_initial_state):
                    run_cg1_mma = True
                if run_cg1_mma:
                    first_loop_chunk = 0
                    if cutlass.const_expr(not self.use_initial_state):
                        (
                            cg1_shared_acc_producer,
                            q_state_acc_producer,
                            kv_acc_producer,
                            load_k_consumer,
                            load_q_consumer,
                            a_inv_ready_consumer,
                            qk_ready_consumer,
                            state_inp_ready_consumer,
                            vks_ready_consumer,
                            nv_ready_consumer,
                            decay_v_ready_consumer,
                        ) = self.mma_cg1_chunk(
                            tmem_ptr,
                            (
                                tiled_mma_qs,
                                tiled_mma_qkv,
                                tiled_mma_qkv_ss,
                                tiled_mma_kv,
                            ),
                            (sQ, sK, sK_trans, sV, sAinv, sQk),
                            (
                                cg1_shared_acc_producer,
                                q_state_acc_producer,
                                kv_acc_producer,
                                load_k_consumer,
                                load_q_consumer,
                                a_inv_ready_consumer,
                                qk_ready_consumer,
                                state_inp_ready_consumer,
                                vks_ready_consumer,
                                nv_ready_consumer,
                                decay_v_ready_consumer,
                            ),
                            True,
                        )
                        first_loop_chunk = 1

                    for chunk_idx in cutlass.range(first_loop_chunk, num_chunks):
                        is_first_chunk = False
                        if cutlass.const_expr(self.use_initial_state):
                            is_first_chunk = chunk_idx == 0
                        (
                            cg1_shared_acc_producer,
                            q_state_acc_producer,
                            kv_acc_producer,
                            load_k_consumer,
                            load_q_consumer,
                            a_inv_ready_consumer,
                            qk_ready_consumer,
                            state_inp_ready_consumer,
                            vks_ready_consumer,
                            nv_ready_consumer,
                            decay_v_ready_consumer,
                        ) = self.mma_cg1_chunk(
                            tmem_ptr,
                            (
                                tiled_mma_qs,
                                tiled_mma_qkv,
                                tiled_mma_qkv_ss,
                                tiled_mma_kv,
                            ),
                            (sQ, sK, sK_trans, sV, sAinv, sQk),
                            (
                                cg1_shared_acc_producer,
                                q_state_acc_producer,
                                kv_acc_producer,
                                load_k_consumer,
                                load_q_consumer,
                                a_inv_ready_consumer,
                                qk_ready_consumer,
                                state_inp_ready_consumer,
                                vks_ready_consumer,
                                nv_ready_consumer,
                                decay_v_ready_consumer,
                            ),
                            is_first_chunk,
                        )

                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()

            cg1_shared_acc_producer.tail()
            q_state_acc_producer.tail()
            kv_acc_producer.tail()

        elif warp_idx == self.tma_qkv_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()

            if work.is_valid_tile:
                tensormap_manager.init_tensormap_from_atom(
                    tma_q.atom, tensormap_q_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.init_tensormap_from_atom(
                    tma_k.atom, tensormap_k_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.init_tensormap_from_atom(
                    tma_v.atom, tensormap_v_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.fence_tensormap_initialization()

            while work.is_valid_tile:
                batch_idx, head_idx, v_slice = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                batch_end = cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx]
                seqlen_b = cutlass.Int32(batch_end - batch_start)
                num_pairs = 2
                num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * num_pairs)
                num_chunks_b = num_pairs_b * num_pairs

                if num_chunks_b > 0:

                    bounded_q = cute.make_tensor(
                        mQ.iterator,
                        cute.make_layout(
                            (batch_end, mQ.shape[1], mQ.shape[2]),
                            stride=(mQ.stride[0], mQ.stride[1], mQ.stride[2]),
                        ),
                    )
                    bounded_k = cute.make_tensor(
                        mK.iterator,
                        cute.make_layout(
                            (batch_end, mK.shape[1], mK.shape[2]),
                            stride=(mK.stride[0], mK.stride[1], mK.stride[2]),
                        ),
                    )
                    bounded_v = cute.make_tensor(
                        mV.iterator,
                        cute.make_layout(
                            (mV.shape[0], batch_end, mV.shape[2]),
                            stride=(mV.stride[0], mV.stride[1], mV.stride[2]),
                        ),
                    )
                    tensormap_manager.update_tensormap(
                        (bounded_q, bounded_k, bounded_v),
                        (tma_q.atom, tma_k.atom, tma_v.atom),
                        (tensormap_q_ptr, tensormap_k_ptr, tensormap_v_ptr),
                        self.tma_qkv_warp_id,
                        (None, None, None),
                    )

                    num_valid_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                    for chunk_idx in cutlass.range(num_valid_chunks_b - 1):
                        chunk_offset = batch_start + chunk_idx * self.b_t
                        load_q_producer, load_k_producer, load_v_producer = (
                            self.tma_qkv_warp(
                                (tiled_mma_qk, tiled_mma_qkv_ss, tiled_mma_kv),
                                (tma_q, tma_k, tma_v),
                                (sQ, sK, sV),
                                (load_q_producer, load_k_producer, load_v_producer),
                                (chunk_offset, chunk_idx, (batch_idx, v_slice), head_idx),
                                (
                                    tensormap_manager,
                                    tensormap_q_ptr,
                                    tensormap_k_ptr,
                                    tensormap_v_ptr,
                                ),
                            )
                        )
                    chunk_idx = num_valid_chunks_b - 1
                    chunk_offset = batch_start + chunk_idx * self.b_t
                    load_q_producer, load_k_producer, load_v_producer = (
                        self.tma_qkv_warp(
                            (tiled_mma_qk, tiled_mma_qkv_ss, tiled_mma_kv),
                            (tma_q, tma_k, tma_v),
                            (sQ, sK, sV),
                            (load_q_producer, load_k_producer, load_v_producer),
                            (chunk_offset, chunk_idx, (batch_idx, v_slice), head_idx),
                            (
                                tensormap_manager,
                                tensormap_q_ptr,
                                tensormap_k_ptr,
                                tensormap_v_ptr,
                            ),
                        )
                    )
                    for chunk_idx in cutlass.range(num_valid_chunks_b, num_chunks_b):
                        chunk_offset = batch_start + chunk_idx * self.b_t
                        load_q_producer, load_k_producer, load_v_producer = (
                            self.tma_qkv_warp(
                                (tiled_mma_qk, tiled_mma_qkv_ss, tiled_mma_kv),
                                (tma_q, tma_k, tma_v),
                                (sQ, sK, sV),
                                (load_q_producer, load_k_producer, load_v_producer),
                                (chunk_offset, chunk_idx, (batch_idx, v_slice), head_idx),
                                (
                                    tensormap_manager,
                                    tensormap_q_ptr,
                                    tensormap_k_ptr,
                                    tensormap_v_ptr,
                                ),
                            )
                        )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()

            load_q_producer.tail()
            load_k_producer.tail()
            load_v_producer.tail()

        if warp_idx == self.epilogue_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()

            if cutlass.const_expr(self.o_store == "tma"):
                if work.is_valid_tile:
                    tensormap_manager.init_tensormap_from_atom(
                        tma_o.atom, tensormap_o_ptr, self.epilogue_warp_id
                    )
                    tensormap_manager.fence_tensormap_initialization()

            while work.is_valid_tile:
                batch_idx, head_idx, v_slice = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                batch_end = cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx]
                seqlen_b = cutlass.Int32(batch_end - batch_start)
                num_pairs = 2
                num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * num_pairs)
                num_chunks_b = num_pairs_b * num_pairs

                if num_chunks_b > 0:
                    num_valid_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                    if cutlass.const_expr(self.o_store == "tma"):
                        bounded_o = cute.make_tensor(
                            mO.iterator,
                            cute.make_layout(
                                (mO.shape[0], batch_end, mO.shape[2]),
                                stride=(mO.stride[0], mO.stride[1], mO.stride[2]),
                            ),
                        )
                        tensormap_manager.update_tensormap(
                            (bounded_o,),
                            (tma_o.atom,),
                            (tensormap_o_ptr,),
                            self.epilogue_warp_id,
                            (None,),
                        )
                        tensormap_manager.fence_tensormap_update(tensormap_o_ptr)

                    for prefetch_idx in range(2):
                        prefetch_offset = batch_start + prefetch_idx * self.b_t
                        is_last_tile = prefetch_idx >= num_valid_chunks_b - 1
                        load_gate_producer, load_beta_producer = (
                            self.load_gate_beta_warp(
                                tidx,
                                (mGate, mBeta),
                                (sCumsumlog, sCumprod, sBeta),
                                (load_gate_producer, load_beta_producer),
                                (
                                    prefetch_offset,
                                    head_idx,
                                    is_last_tile,
                                    batch_end,
                                ),
                            )
                        )

                    if num_chunks_b > 2:
                        for prefetch_idx in range(2, 4):
                            prefetch_offset = batch_start + prefetch_idx * self.b_t
                            is_last_tile = prefetch_idx >= num_valid_chunks_b - 1
                            load_gate_producer, load_beta_producer = (
                                self.load_gate_beta_warp(
                                    tidx,
                                    (mGate, mBeta),
                                    (sCumsumlog, sCumprod, sBeta),
                                    (load_gate_producer, load_beta_producer),
                                    (
                                        prefetch_offset,
                                        head_idx,
                                        is_last_tile,
                                        batch_end,
                                    ),
                                )
                            )

                    for chunk_idx in cutlass.range(num_chunks_b):
                        prefetch_idx = chunk_idx + 4
                        if prefetch_idx < num_chunks_b:
                            prefetch_offset = batch_start + prefetch_idx * self.b_t
                            is_last_tile = prefetch_idx >= num_valid_chunks_b - 1
                            load_gate_producer, load_beta_producer = (
                                self.load_gate_beta_warp(
                                    tidx,
                                    (mGate, mBeta),
                                    (sCumsumlog, sCumprod, sBeta),
                                    (load_gate_producer, load_beta_producer),
                                    (
                                        prefetch_offset,
                                        head_idx,
                                        is_last_tile,
                                        batch_end,
                                    ),
                                )
                            )
                        if cutlass.const_expr(self.o_store == "tma"):
                            chunk_offset = batch_start + chunk_idx * self.b_t
                            o_store_consumer = self.epilogue_warp(
                                (sO,),
                                (tma_o,),
                                (o_store_consumer,),
                                (head_idx, chunk_offset, v_slice),
                                (tensormap_manager, tensormap_o_ptr),
                            )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()

            load_gate_producer.tail()
            load_beta_producer.tail()

        if cutlass.const_expr(self.cg0_split):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    @cute.jit
    def tma_qkv_warp(
        self,
        mma_args: tuple,
        tma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
        tensormap_args: tuple,
    ) -> tuple[
        pipeline.PipelineProducer, pipeline.PipelineProducer, pipeline.PipelineProducer
    ]:

        tiled_mma_qk, tiled_mma_qkv_ss, tiled_mma_kv = mma_args
        tma_q, tma_k, tma_v = tma_args
        sQ, sK, sV = smem_args
        load_q_producer, load_k_producer, load_v_producer = pipeline_args
        chunk_offset, chunk_idx, (batch_idx, v_slice), head_idx = work_args
        tensormap_manager, tensormap_q_ptr, tensormap_k_ptr, tensormap_v_ptr = (
            tensormap_args
        )

        cta_layout = cute.make_layout(1)

        thr_mma_qk = tiled_mma_qk.get_slice(0)
        thr_mma_qkv_ss = tiled_mma_qkv_ss.get_slice(0)

        qk_tile = cute.select(self.mma_tiler_qk, mode=[0, 2])

        v_tile = cute.select(self.mma_tiler_qkv, mode=[0, 2])

        mK = cute.domain_offset(
            (chunk_offset, cutlass.Int32(0)), tma_k.tma_tensor[None, None, head_idx]
        )

        gK = cute.flat_divide(mK, qk_tile)
        tCgK = thr_mma_qk.partition_B(gK)
        tKsK, tKgK = cpasync.tma_partition(
            tma_k.atom,
            0,
            cta_layout,
            cute.group_modes(sK, 0, 3),
            cute.group_modes(tCgK, 0, 3),
        )

        k_handle = load_k_producer.acquire_and_advance()
        if chunk_idx == 0:
            tensormap_manager.fence_tensormap_update(tensormap_k_ptr)

        cute.copy(
            tma_k.atom,
            tKgK[(None, 0, 0)],
            tKsK[(None, k_handle.index)],
            tma_bar_ptr=k_handle.barrier,
            tma_desc_ptr=tensormap_manager.get_tensormap_ptr(
                tensormap_k_ptr, cute.AddressSpace.generic
            ),
        )

        mQ = cute.domain_offset(
            (chunk_offset, cutlass.Int32(0)), tma_q.tma_tensor[None, None, head_idx]
        )
        gQ = cute.flat_divide(mQ, qk_tile)
        tCgQ = thr_mma_qk.partition_A(gQ)
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_q.atom,
            0,
            cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tCgQ, 0, 3),
        )

        q_handle = load_q_producer.acquire_and_advance()
        if chunk_idx == 0:
            tensormap_manager.fence_tensormap_update(tensormap_q_ptr)
        cute.copy(
            tma_q.atom,
            tQgQ[(None, 0, 0)],
            tQsQ[(None, q_handle.index)],
            tma_bar_ptr=q_handle.barrier,
            tma_desc_ptr=tensormap_manager.get_tensormap_ptr(
                tensormap_q_ptr, cute.AddressSpace.generic
            ),
        )

        mV = cute.domain_offset(
            (cutlass.Int32(0), chunk_offset), tma_v.tma_tensor[None, None, head_idx]
        )
        gV = cute.flat_divide(mV, v_tile)
        tCgV = thr_mma_qkv_ss.partition_A(gV)
        tVsV, tVgV = cpasync.tma_partition(
            tma_v.atom,
            0,
            cta_layout,
            cute.group_modes(sV, 0, 3),
            cute.group_modes(tCgV, 0, 3),
        )

        v_handle = load_v_producer.acquire_and_advance()
        if chunk_idx == 0:
            tensormap_manager.fence_tensormap_update(tensormap_v_ptr)
        cute.copy(
            tma_v.atom,
            tVgV[(None, v_slice, 0)],
            tVsV[(None, v_handle.index)],
            tma_bar_ptr=v_handle.barrier,
            tma_desc_ptr=tensormap_manager.get_tensormap_ptr(
                tensormap_v_ptr, cute.AddressSpace.generic
            ),
        )

        return load_q_producer, load_k_producer, load_v_producer

    @cute.jit
    def load_gate_beta_warp(
        self,
        tidx: cutlass.Int32,
        gmem_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
    ) -> tuple[pipeline.PipelineProducer, pipeline.PipelineProducer]:

        gate, beta = gmem_args
        sCumsumlog, sCumprod, sBeta = smem_args
        load_gate_producer, load_beta_producer = pipeline_args
        chunk_offset, head_idx, is_last_tile, batch_end = work_args

        lidx = tidx % self.threads_per_warp

        gGate = cute.domain_offset((chunk_offset,), gate[None, head_idx])
        cGate = cute.domain_offset(
            (chunk_offset,), cute.make_identity_tensor(gate[None, head_idx].shape)
        )
        gBeta = cute.domain_offset((chunk_offset,), beta[None, head_idx])
        gGate = cute.flat_divide(gGate, (self.b_t,))[None, 0]
        cGate = cute.flat_divide(cGate, (self.b_t,))[None, 0]
        gBeta = cute.flat_divide(gBeta, (self.b_t,))[None, 0]

        thread_layout = cute.make_layout((self.threads_per_warp,), stride=(1,))
        value_layout = cute.make_layout((1,), stride=(1,))

        atom_gate_g2r = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=32
        )
        tiled_copy_gate_g2r = cute.make_tiled_copy_tv(
            atom_gate_g2r, thread_layout, value_layout
        )

        atom_beta_g2s = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS),
            cutlass.Float32,
            num_bits_per_copy=32,
        )
        tiled_copy_beta_g2s = cute.make_tiled_copy_tv(
            atom_beta_g2s, thread_layout, value_layout
        )

        thr_copy_gate_g2r = tiled_copy_gate_g2r.get_slice(lidx)
        tGgGate = thr_copy_gate_g2r.partition_S(gGate)
        tGsCumsumlog = thr_copy_gate_g2r.partition_D(sCumsumlog)
        tGsCumprod = thr_copy_gate_g2r.partition_D(sCumprod)

        thr_copy_beta_g2s = tiled_copy_beta_g2s.get_slice(lidx)
        tBgBeta = thr_copy_beta_g2s.partition_S(gBeta)
        tBsBeta = thr_copy_beta_g2s.partition_D(sBeta)

        rGate = cute.make_rmem_tensor_like(tGgGate, self.acc_dtype)
        tGrGate = tiled_copy_gate_g2r.retile(rGate)
        rCumprod = cute.make_rmem_tensor_like(tGgGate, self.acc_dtype)
        tGrCumprod = tiled_copy_gate_g2r.retile(rCumprod)

        tGcGate = thr_copy_gate_g2r.partition_S(cGate)
        tGpGate = cute.make_rmem_tensor(
            ((tGcGate.shape[0][1],), tGcGate.shape[1]), cutlass.Boolean
        )
        if is_last_tile:
            for i in range(cute.size(tGpGate)):
                tGpGate[i] = cute.elem_less(tGcGate[i][0], batch_end)

        if is_last_tile:

            tGrGate.fill(1.0)
            cute.copy(tiled_copy_gate_g2r, tGgGate, tGrGate, pred=tGpGate)
        else:
            cute.copy(tiled_copy_gate_g2r, tGgGate, tGrGate)

        for i in range(cute.size(tGrGate)):
            tGrGate[i] = cute.math.log2(tGrGate[i] + 1e-10, fastmath=True)
        for offset in [1, 2, 4, 8, 16]:
            for col in range(cute.size(tGrGate)):
                n = cute.arch.shuffle_sync_up(
                    tGrGate[col], offset, mask=0xFFFFFFFF, mask_and_clamp=0
                )
                if lidx >= offset:
                    tGrGate[col] = tGrGate[col] + n
        for col in range(1, cute.size(tGrGate)):
            last_v = cute.arch.shuffle_sync(
                tGrGate[col - 1],
                self.threads_per_warp - 1,
                mask=0xFFFFFFFF,
                mask_and_clamp=self.threads_per_warp - 1,
            )
            tGrGate[col] += last_v
        for col in range(cute.size(tGrGate)):
            tGrCumprod[col] = cute.math.exp2(tGrGate[col], fastmath=True)

        gate_handle = load_gate_producer.acquire_and_advance()
        cute.copy(
            tiled_copy_gate_g2r, tGrGate, tGsCumsumlog[None, None, 0, gate_handle.index]
        )
        cute.copy(
            tiled_copy_gate_g2r,
            tGrCumprod,
            tGsCumprod[None, None, 0, gate_handle.index],
        )

        gate_handle.commit()

        beta_handle = load_beta_producer.acquire_and_advance()
        if is_last_tile:

            tBsBeta[None, None, 0, beta_handle.index].fill(0.0)
            cute.copy(
                tiled_copy_beta_g2s,
                tBgBeta,
                tBsBeta[None, None, 0, beta_handle.index],
                pred=tGpGate,
            )
        else:
            cute.copy(
                tiled_copy_beta_g2s, tBgBeta, tBsBeta[None, None, 0, beta_handle.index]
            )
        beta_handle.commit()

        return load_gate_producer, load_beta_producer

    @cute.jit
    def mma_cg0_pair(
        self,
        tmem_ptr: cutlass.Int64,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
    ) -> tuple[
        pipeline.PipelineProducer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
    ]:

        tiled_mma_qk, tiled_mma_qkv = mma_args
        sQ, sK = smem_args
        (
            cg0_acc_producer,
            load_k_consumer,
            load_q_consumer,
        ) = pipeline_args

        acc_shape = tiled_mma_qkv.partition_shape_C((128, 64))
        tCtAcc_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg0_shared_acc_stages)
        )
        tCtAcc = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tCtAcc_fake.layout
        )
        tCrK_A = tiled_mma_qk.make_fragment_A(sK)
        tCrK_B = tiled_mma_qk.make_fragment_B(sK)
        tCrQ_A = tiled_mma_qk.make_fragment_A(sQ)
        num_kphases = cute.size(tCrK_A, mode=[2])

        kk0_handle = cg0_acc_producer.acquire_and_advance()
        k0_handle = load_k_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, kk0_handle.index],
                tCrK_A[None, None, kphase_idx, k0_handle.index],
                tCrK_B[None, None, kphase_idx, k0_handle.index],
                tCtAcc[None, None, None, kk0_handle.index],
            )
        kk0_handle.commit()

        kk1_handle = cg0_acc_producer.acquire_and_advance()
        k1_handle = load_k_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, kk1_handle.index],
                tCrK_A[None, None, kphase_idx, k1_handle.index],
                tCrK_B[None, None, kphase_idx, k1_handle.index],
                tCtAcc[None, None, None, kk1_handle.index],
            )
        kk1_handle.commit()

        q0_handle = load_q_consumer.wait_and_advance()
        qk0_handle = cg0_acc_producer.acquire_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, qk0_handle.index],
                tCrQ_A[None, None, kphase_idx, q0_handle.index],
                tCrK_B[None, None, kphase_idx, k0_handle.index],
                tCtAcc[None, None, None, qk0_handle.index],
            )
        qk0_handle.commit()

        q1_handle = load_q_consumer.wait_and_advance()
        qk1_handle = cg0_acc_producer.acquire_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, qk1_handle.index],
                tCrQ_A[None, None, kphase_idx, q1_handle.index],
                tCrK_B[None, None, kphase_idx, k1_handle.index],
                tCtAcc[None, None, None, qk1_handle.index],
            )
        qk1_handle.commit()

        q0_handle.release()
        q1_handle.release()
        k0_handle.release()
        k1_handle.release()

        return (
            cg0_acc_producer,
            load_k_consumer,
            load_q_consumer,
        )

    @cute.jit
    def mma_cg1_chunk(
        self,
        tmem_ptr: cutlass.Int64,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        is_first_chunk: cutlass.Boolean,
    ) -> tuple:

        tiled_mma_qs, tiled_mma_qkv, _, tiled_mma_kv = mma_args
        sQ, sK, sK_trans, sV, sAinv, sQk = smem_args
        (
            cg1_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_q_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        ) = pipeline_args

        acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtShared_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg1_shared_acc_stages)
        )
        tCtShared = cute.make_tensor(
            tmem_ptr + self.tmem_cg1_shared_acc_offset, tCtShared_fake.layout
        )

        shared_inp_shape = tiled_mma_qkv.partition_shape_A(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        tCtSharedInp_fake = tiled_mma_qkv.make_fragment_A(
            cute.append(shared_inp_shape, self.tmem_shared_inp_stages)
        )
        tCtSharedInp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_shared_inp_offset, dtype=self.io_dtype
            ),
            tCtSharedInp_fake.layout,
        )

        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )

        state_inp_shape = tiled_mma_qs.partition_shape_A(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        tCtStateInp_fake = tiled_mma_qs.make_fragment_A(
            cute.append(state_inp_shape, self.tmem_state_inp_stages)
        )
        tCtStateInp = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_state_inp_offset, dtype=self.io_dtype),
            tCtStateInp_fake.layout,
        )

        tCrK_B_qs = tiled_mma_qs.make_fragment_B(sK)
        tCrQ_B_qs = tiled_mma_qs.make_fragment_B(sQ)
        tCrAinv_B = tiled_mma_qkv.make_fragment_B(sAinv)
        tCrNv_B = tiled_mma_qkv.make_fragment_B(sQk)
        tCrKt_B = tiled_mma_kv.make_fragment_B(sK_trans)
        num_kphases_qs = cute.size(tCtStateInp, mode=[2])
        num_kphases_qkv = cute.size(tCrAinv_B, mode=[2])
        num_kphases_kv = cute.size(tCrKt_B, mode=[2])

        k_handle = load_k_consumer.wait_and_advance()
        q_handle = load_q_consumer.wait_and_advance()
        valid_state = is_first_chunk == False  # noqa: E712
        if cutlass.const_expr(self.use_initial_state):
            valid_state = True

        if valid_state:
            ks_handle = cg1_acc_producer.acquire_and_advance()
            state_handle = state_inp_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
                tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qs,
                    tCtShared[None, None, None, ks_handle.index],
                    tCtStateInp[None, None, kphase_idx, state_handle.index],
                    tCrK_B_qs[None, None, kphase_idx, k_handle.index],
                    tCtShared[None, None, None, ks_handle.index],
                )
            ks_handle.commit()

            qs_handle = q_state_acc_producer.acquire_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
                tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qs,
                    tCtQState[None, None, None, qs_handle.index],
                    tCtStateInp[None, None, kphase_idx, state_handle.index],
                    tCrQ_B_qs[None, None, kphase_idx, q_handle.index],
                    tCtQState[None, None, None, qs_handle.index],
                )
            qs_handle.commit()
            state_handle.release()

        q_handle.release()

        nv_handle = cg1_acc_producer.acquire_and_advance()
        vks_ready_consumer.wait_and_advance()
        ainv_handle = a_inv_ready_consumer.wait_and_advance()
        if valid_state:
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qkv,
                    tCtShared[None, None, None, nv_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 0],
                    tCrAinv_B[None, None, kphase_idx, ainv_handle.index],
                    tCtShared[None, None, None, nv_handle.index],
                )
        else:
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qkv,
                    tCtShared[None, None, None, nv_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 0],
                    tCrAinv_B[None, None, kphase_idx, ainv_handle.index],
                    tCtShared[None, None, None, nv_handle.index],
                )
        nv_handle.commit()
        ainv_handle.release()

        if cutlass.const_expr(self.c1_reorder):
            if cutlass.const_expr(self.use_initial_state):
                if is_first_chunk:
                    kv_acc_producer.advance()
            kv_handle = kv_acc_producer.acquire_and_advance()
            decay_v_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_kv, unroll_full=True):
                tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0))
                cute.gemm(
                    tiled_mma_kv,
                    tCtState[None, None, None, kv_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 1],
                    tCrKt_B[None, None, kphase_idx, k_handle.index],
                    tCtState[None, None, None, kv_handle.index],
                )
            kv_handle.commit()

            q_state_handle = q_state_acc_producer.acquire_and_advance()
            qk_handle = qk_ready_consumer.wait_and_advance()
            nv_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv.set(
                    tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0)
                )
                cute.gemm(
                    tiled_mma_qkv,
                    tCtQState[None, None, None, q_state_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 0],
                    tCrNv_B[None, None, kphase_idx, qk_handle.index],
                    tCtQState[None, None, None, q_state_handle.index],
                )
            qk_handle.release()
            q_state_handle.commit()

        else:
            q_state_handle = q_state_acc_producer.acquire_and_advance()
            qk_handle = qk_ready_consumer.wait_and_advance()
            nv_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv.set(
                    tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0)
                )
                cute.gemm(
                    tiled_mma_qkv,
                    tCtQState[None, None, None, q_state_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 0],
                    tCrNv_B[None, None, kphase_idx, qk_handle.index],
                    tCtQState[None, None, None, q_state_handle.index],
                )
            qk_handle.release()
            q_state_handle.commit()

            if cutlass.const_expr(self.use_initial_state):
                if is_first_chunk:
                    kv_acc_producer.advance()
            kv_handle = kv_acc_producer.acquire_and_advance()
            decay_v_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_kv, unroll_full=True):
                tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0))
                cute.gemm(
                    tiled_mma_kv,
                    tCtState[None, None, None, kv_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 1],
                    tCrKt_B[None, None, kphase_idx, k_handle.index],
                    tCtState[None, None, None, kv_handle.index],
                )
            kv_handle.commit()

        k_handle.release()

        return (
            cg1_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_q_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        )

    @cute.jit
    def mma_issuer_warp(
        self,
        tmem_ptr: cutlass.Int64,
        scheduler_params: GDNTileSchedulerParams,
        block_coord: tuple,
        grid_dim: tuple,
        cu_seqlens: cute.Tensor,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
    ):

        (
            cg0_shared_acc_producer,
            cg1_shared_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_q_consumer,
            load_v_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        ) = pipeline_args
        load_k_releaser = load_k_consumer.clone()
        load_q_releaser = load_q_consumer.clone()
        scheduler = GDNTileScheduler.create(scheduler_params, block_coord, grid_dim)
        work = scheduler.initial_work_tile_info()

        while work.is_valid_tile:
            batch_idx, _, _ = work.tile_idx
            batch_start = cu_seqlens[batch_idx]
            seqlen_b = cutlass.Int32(cu_seqlens[cu_seqlens.shape[0] // 2 + batch_idx] - batch_start)
            num_pairs_b = cute.ceil_div(seqlen_b, self.b_t * 2)
            num_chunks_padded = num_pairs_b * 2
            first_loop_chunk = 0

            if cutlass.const_expr(not self.use_initial_state):
                (
                    cg0_shared_acc_producer,
                    cg1_shared_acc_producer,
                    q_state_acc_producer,
                    kv_acc_producer,
                    load_k_consumer,
                    load_k_releaser,
                    load_q_consumer,
                    load_q_releaser,
                    load_v_consumer,
                    a_inv_ready_consumer,
                    qk_ready_consumer,
                    state_inp_ready_consumer,
                    vks_ready_consumer,
                    nv_ready_consumer,
                    decay_v_ready_consumer,
                ) = self.mma_warp_chunk(
                    tmem_ptr,
                    mma_args,
                    smem_args,
                    (
                        cg0_shared_acc_producer,
                        cg1_shared_acc_producer,
                        q_state_acc_producer,
                        kv_acc_producer,
                        load_k_consumer,
                        load_k_releaser,
                        load_q_consumer,
                        load_q_releaser,
                        load_v_consumer,
                        a_inv_ready_consumer,
                        qk_ready_consumer,
                        state_inp_ready_consumer,
                        vks_ready_consumer,
                        nv_ready_consumer,
                        decay_v_ready_consumer,
                    ),
                    (0, num_pairs_b, True),
                )
                first_loop_chunk = 1

            for chunk_iter in cutlass.range(first_loop_chunk, num_chunks_padded):
                loop_is_first_chunk = False
                if cutlass.const_expr(self.use_initial_state):
                    loop_is_first_chunk = chunk_iter == 0
                (
                    cg0_shared_acc_producer,
                    cg1_shared_acc_producer,
                    q_state_acc_producer,
                    kv_acc_producer,
                    load_k_consumer,
                    load_k_releaser,
                    load_q_consumer,
                    load_q_releaser,
                    load_v_consumer,
                    a_inv_ready_consumer,
                    qk_ready_consumer,
                    state_inp_ready_consumer,
                    vks_ready_consumer,
                    nv_ready_consumer,
                    decay_v_ready_consumer,
                ) = self.mma_warp_chunk(
                    tmem_ptr,
                    mma_args,
                    smem_args,
                    (
                        cg0_shared_acc_producer,
                        cg1_shared_acc_producer,
                        q_state_acc_producer,
                        kv_acc_producer,
                        load_k_consumer,
                        load_k_releaser,
                        load_q_consumer,
                        load_q_releaser,
                        load_v_consumer,
                        a_inv_ready_consumer,
                        qk_ready_consumer,
                        state_inp_ready_consumer,
                        vks_ready_consumer,
                        nv_ready_consumer,
                        decay_v_ready_consumer,
                    ),
                    (chunk_iter, num_pairs_b, loop_is_first_chunk),
                )

            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()

        cg0_shared_acc_producer.tail()
        cg1_shared_acc_producer.tail()
        q_state_acc_producer.tail()
        kv_acc_producer.tail()

    @cute.jit
    def mma_warp_chunk(
        self,
        tmem_ptr: cutlass.Int64,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
    ) -> tuple[
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
    ]:

        tiled_mma_qk, tiled_mma_qs, tiled_mma_qkv, tiled_mma_qkv_ss, tiled_mma_kv = (
            mma_args
        )
        sQ, sK, sK_trans, sV, sAinv, sQk = smem_args
        (
            cg0_shared_acc_producer,
            cg1_shared_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_k_releaser,
            load_q_consumer,
            load_q_releaser,
            load_v_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        ) = pipeline_args
        chunk_iter, num_pairs_b, is_first_chunk = work_args

        acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtCg0Shared_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg0_shared_acc_stages)
        )
        tCtCg0Shared = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tCtCg0Shared_fake.layout
        )
        tCtCg1Shared_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg1_shared_acc_stages)
        )
        tCtCg1Shared = cute.make_tensor(
            tmem_ptr + self.tmem_cg1_shared_acc_offset, tCtCg1Shared_fake.layout
        )

        shared_inp_shape = tiled_mma_qkv.partition_shape_A(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        tCtShared_inp_fake = tiled_mma_qkv.make_fragment_A(
            cute.append(shared_inp_shape, self.tmem_shared_inp_stages)
        )
        tCtShared_inp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_shared_inp_offset, dtype=self.io_dtype
            ),
            tCtShared_inp_fake.layout,
        )

        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )

        state_inp_shape = tiled_mma_qs.partition_shape_A(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        tCtState_inp_fake = tiled_mma_qs.make_fragment_A(
            cute.append(state_inp_shape, self.tmem_state_inp_stages)
        )
        tCtState_inp = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_state_inp_offset, dtype=self.io_dtype),
            tCtState_inp_fake.layout,
        )

        tCrK_A = tiled_mma_qk.make_fragment_A(sK)
        tCrK_B = tiled_mma_qk.make_fragment_B(sK)
        tCrQ_A = tiled_mma_qk.make_fragment_A(sQ)
        tCrS_A = tCtState_inp
        tCrQ_B_qs = tiled_mma_qs.make_fragment_B(sQ)
        tCrK_B_qs = tiled_mma_qs.make_fragment_B(sK)
        tCrAinv_B = tiled_mma_qkv.make_fragment_B(sAinv)
        tCrQkv_A = tCtShared_inp
        tCrNv_B = tiled_mma_qkv.make_fragment_B(sQk)
        tCrDecayV_A = tCtShared_inp
        tCrKt_B = tiled_mma_kv.make_fragment_B(sK_trans)

        tCrV_A_0_ss = tiled_mma_qkv_ss.make_fragment_A(sV)

        num_kphases = cute.size(tCrK_A, mode=[2])
        num_kphases_qs = cute.size(tCrS_A, mode=[2])
        num_kphases_qkv = cute.size(tCrAinv_B, mode=[2])
        num_kphases_kv = cute.size(tCrKt_B, mode=[2])

        is_pair_first = (chunk_iter & 1) == 0
        has_next_pair = chunk_iter < num_pairs_b * 2 - 2

        if is_pair_first:
            k0_cursor = load_k_releaser.clone()
            k0_ready_handle = k0_cursor.current_handle()
            k1_cursor = k0_cursor.clone()
            k1_cursor.advance()
            k1_ready_handle = k1_cursor.current_handle()

            if is_first_chunk:
                kk0_handle = cg0_shared_acc_producer.acquire_and_advance()
                k0_ready_handle = load_k_consumer.wait_and_advance()
                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                    cute.gemm(
                        tiled_mma_qk,
                        tCtCg0Shared[None, None, None, kk0_handle.index],
                        tCrK_A[None, None, kphase_idx, k0_ready_handle.index],
                        tCrK_B[None, None, kphase_idx, k0_ready_handle.index],
                        tCtCg0Shared[None, None, None, kk0_handle.index],
                    )
                kk0_handle.commit()

                kk1_handle = cg0_shared_acc_producer.acquire_and_advance()
                k1_ready_handle = load_k_consumer.wait_and_advance()
                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                    cute.gemm(
                        tiled_mma_qk,
                        tCtCg0Shared[None, None, None, kk1_handle.index],
                        tCrK_A[None, None, kphase_idx, k1_ready_handle.index],
                        tCrK_B[None, None, kphase_idx, k1_ready_handle.index],
                        tCtCg0Shared[None, None, None, kk1_handle.index],
                    )
                kk1_handle.commit()

            qk0_handle = cg0_shared_acc_producer.acquire_and_advance()
            q0_ready_handle = load_q_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qk,
                    tCtCg0Shared[None, None, None, qk0_handle.index],
                    tCrQ_A[None, None, kphase_idx, q0_ready_handle.index],
                    tCrK_B[None, None, kphase_idx, k0_ready_handle.index],
                    tCtCg0Shared[None, None, None, qk0_handle.index],
                )
            qk0_handle.commit()

            qk1_handle = cg0_shared_acc_producer.acquire_and_advance()
            q1_ready_handle = load_q_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qk,
                    tCtCg0Shared[None, None, None, qk1_handle.index],
                    tCrQ_A[None, None, kphase_idx, q1_ready_handle.index],
                    tCrK_B[None, None, kphase_idx, k1_ready_handle.index],
                    tCtCg0Shared[None, None, None, qk1_handle.index],
                )
            qk1_handle.commit()

        k_release_handle = load_k_releaser.current_handle()
        q_release_handle = load_q_releaser.current_handle()
        k_stage = k_release_handle.index
        q_stage = q_release_handle.index

        valid_state = is_first_chunk == False  # noqa: E712
        if cutlass.const_expr(self.use_initial_state):
            valid_state = True

        if valid_state:
            ks_handle = cg1_shared_acc_producer.acquire_and_advance()
            state_handle = state_inp_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
                tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qs,
                    tCtCg1Shared[None, None, None, ks_handle.index],
                    tCrS_A[None, None, kphase_idx, state_handle.index],
                    tCrK_B_qs[None, None, kphase_idx, k_stage],
                    tCtCg1Shared[None, None, None, ks_handle.index],
                )
            ks_handle.commit()

            qs_handle = q_state_acc_producer.acquire_and_advance()
            for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
                tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qs,
                    tCtQState[None, None, None, qs_handle.index],
                    tCrS_A[None, None, kphase_idx, state_handle.index],
                    tCrQ_B_qs[None, None, kphase_idx, q_stage],
                    tCtQState[None, None, None, qs_handle.index],
                )
            qs_handle.commit()
            state_handle.release()

        q_release_handle.release()
        load_q_releaser.advance()

        nv_handle = cg1_shared_acc_producer.acquire_and_advance()
        vks_ready_consumer.wait_and_advance()
        ainv_handle = a_inv_ready_consumer.wait_and_advance()
        if valid_state:
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qkv,
                    tCtCg1Shared[None, None, None, nv_handle.index],
                    tCtShared_inp[None, None, kphase_idx, 0],
                    tCrAinv_B[None, None, kphase_idx, ainv_handle.index],
                    tCtCg1Shared[None, None, None, nv_handle.index],
                )
        else:
            for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
                tiled_mma_qkv_ss.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                cute.gemm(
                    tiled_mma_qkv_ss,
                    tCtCg1Shared[None, None, None, nv_handle.index],
                    tCrV_A_0_ss[None, None, kphase_idx, 0],
                    tCrAinv_B[None, None, kphase_idx, ainv_handle.index],
                    tCtCg1Shared[None, None, None, nv_handle.index],
                )
        nv_handle.commit()
        ainv_handle.release()

        if is_pair_first:
            if has_next_pair:
                pf_kk0_handle = cg0_shared_acc_producer.acquire_and_advance()
                pf_k0_handle = load_k_consumer.wait_and_advance()
                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                    cute.gemm(
                        tiled_mma_qk,
                        tCtCg0Shared[None, None, None, pf_kk0_handle.index],
                        tCrK_A[None, None, kphase_idx, pf_k0_handle.index],
                        tCrK_B[None, None, kphase_idx, pf_k0_handle.index],
                        tCtCg0Shared[None, None, None, pf_kk0_handle.index],
                    )
                pf_kk0_handle.commit()

                pf_kk1_handle = cg0_shared_acc_producer.acquire_and_advance()
                pf_k1_handle = load_k_consumer.wait_and_advance()
                for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                    cute.gemm(
                        tiled_mma_qk,
                        tCtCg0Shared[None, None, None, pf_kk1_handle.index],
                        tCrK_A[None, None, kphase_idx, pf_k1_handle.index],
                        tCrK_B[None, None, kphase_idx, pf_k1_handle.index],
                        tCtCg0Shared[None, None, None, pf_kk1_handle.index],
                    )
                pf_kk1_handle.commit()

        q_state_handle = q_state_acc_producer.acquire_and_advance()
        qkv_qk_handle = qk_ready_consumer.wait_and_advance()
        nv_ready_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
            if valid_state:
                tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, True)
            else:
                tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qkv,
                tCtQState[None, None, None, q_state_handle.index],
                tCrQkv_A[None, None, kphase_idx, 0],
                tCrNv_B[None, None, kphase_idx, qkv_qk_handle.index],
                tCtQState[None, None, None, q_state_handle.index],
            )
        qkv_qk_handle.release()
        q_state_handle.commit()

        if cutlass.const_expr(self.use_initial_state):
            if is_first_chunk:
                kv_acc_producer.advance()
        kv_handle = kv_acc_producer.acquire_and_advance()
        decay_v_ready_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases_kv, unroll_full=True):
            if valid_state:
                tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, True)
            else:
                tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_kv,
                tCtState[None, None, None, kv_handle.index],
                tCrDecayV_A[None, None, kphase_idx, 1],
                tCrKt_B[None, None, kphase_idx, k_stage],
                tCtState[None, None, None, kv_handle.index],
            )
        kv_handle.commit()
        k_release_handle.release()
        load_k_releaser.advance()

        return (
            cg0_shared_acc_producer,
            cg1_shared_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_k_releaser,
            load_q_consumer,
            load_q_releaser,
            load_v_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        )

    @cute.jit
    def compute_group_0_pair(
        self,
        tidx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
    ) -> tuple[
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:

        (tiled_mma_qk,) = mma_args
        sCumsumlog, sBeta, sAinv, sAinvCal, sQk = smem_args
        (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        ) = pipeline_args
        _, _ = work_args

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0

        tAcc_shape = tiled_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tAcc_wo_stages = tiled_mma_qk.make_fragment_C(tAcc_shape)
        tAcc = cute.make_tensor(
            tAcc_wo_stages.iterator,
            cute.flat_product(
                tAcc_wo_stages.layout,
                cute.make_layout((self.tmem_cg0_shared_acc_stages,), stride=(1,)),
            ),
        )
        tStS_staged = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tAcc.layout
        )
        tStS_staged_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tStS_staged
        )
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tStS_for_t2r = tStS_staged[(None, None), 0, 0, 0]
        atom_shared_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(16)), self.acc_dtype
        )
        tiled_shared_t2r = tcgen05.make_tmem_copy(atom_shared_t2r, tStS_for_t2r)
        thr_shared_t2r = tiled_shared_t2r.get_slice(cg0_tidx)

        tTR_tStS = thr_shared_t2r.partition_S(tStS_staged_mn_view)
        tTR_tScS = thr_shared_t2r.partition_D(cS)

        atom_ainv_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.io_dtype,
            num_bits_per_copy=128,
        )
        tiled_ainv_r2s = cute.make_tiled_copy_D(atom_ainv_r2s, tiled_shared_t2r)
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
                sAinvCal
            )
            tiled_ainv_cal_r2s = tiled_ainv_r2s
            tCsAICal = tiled_ainv_cal_r2s.get_slice(cg0_tidx).partition_D(
                sAinvCal_mn_view
            )
        else:
            atom_ainv_cal_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.inverse_dtype,
                num_bits_per_copy=128,
            )
            tiled_ainv_cal_r2s = cute.make_tiled_copy_D(
                atom_ainv_cal_r2s, tiled_shared_t2r
            )
            sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
                sAinvCal
            )
            tCsAICal = tiled_ainv_cal_r2s.get_slice(cg0_tidx).partition_D(
                sAinvCal_mn_view
            )

        atom_qk_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.io_dtype,
            num_bits_per_copy=128,
        )
        tiled_qk_r2s = cute.make_tiled_copy_D(atom_qk_r2s, tiled_shared_t2r)
        sQk_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sQk)
        tCsQK = tiled_qk_r2s.get_slice(cg0_tidx).partition_D(sQk_mn_view)

        gate0_handle = load_gate_consumer.wait_and_advance()
        sCumsumlog0 = sCumsumlog[None, 0, gate0_handle.index]
        row_coord = tTR_tScS[0][0]
        row_cumsumlog0 = sCumsumlog0[row_coord]
        tGrCumsumlog_0 = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        gate1_handle = load_gate_consumer.wait_and_advance()
        sCumsumlog1 = sCumsumlog[None, 0, gate1_handle.index]
        row_cumsumlog1 = sCumsumlog1[row_coord]
        tGrCumsumlog_1 = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)

        for k in cutlass.range_constexpr(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            is_lower = row_coord >= coord[1]
            tGrCumsumlog_0[k] = (
                cute.math.exp2(
                    row_cumsumlog0 - sCumsumlog0[coord[1]],
                    fastmath=True,
                )
                if is_lower
                else 0.0
            )
            tGrCumsumlog_1[k] = (
                cute.math.exp2(
                    row_cumsumlog1 - sCumsumlog1[coord[1]],
                    fastmath=True,
                )
                if is_lower
                else 0.0
            )
        gate0_handle.release()
        gate1_handle.release()

        beta0_handle = load_beta_consumer.wait_and_advance()
        tGrBeta_0 = sBeta[tTR_tScS[0][0], 0, beta0_handle.index]
        beta1_handle = load_beta_consumer.wait_and_advance()
        tGrBeta_1 = sBeta[tTR_tScS[0][0], 0, beta1_handle.index]

        ainv0_handle = a_inv_ready_producer.acquire_and_advance()

        kk_copy_args = (tiled_shared_t2r, tTR_tStS, tTR_tScS, tiled_ainv_cal_r2s, tCsAICal)
        cg0_shared_acc_consumer = self._cg0_kk_epi(
            kk_copy_args, tGrCumsumlog_0, tGrBeta_0, ainv0_handle, cg0_shared_acc_consumer
        )
        ainv1_handle = a_inv_ready_producer.acquire_and_advance()

        ainv_copy_args = (tiled_shared_t2r, tTR_tScS)
        qk_copy_args = (tiled_shared_t2r, tTR_tStS, tTR_tScS, tiled_qk_r2s, tCsQK)
        if cutlass.const_expr(self.cg0_split):

            self._single_inverse(tidx, sAinvCal, ainv0_handle, 0)
            self._publish_ainv(tidx, (sBeta, sAinv, sAinvCal), ainv_copy_args, ainv0_handle, beta0_handle)
            cg0_shared_acc_consumer = self._cg0_kk_epi(
                kk_copy_args, tGrCumsumlog_1, tGrBeta_1, ainv1_handle, cg0_shared_acc_consumer
            )
            qk_ready_producer, cg0_shared_acc_consumer = self._cg0_qk_epi(
                tidx, qk_copy_args, tGrCumsumlog_0, scale, (qk_ready_producer, cg0_shared_acc_consumer)
            )
            self._single_inverse(tidx, sAinvCal, ainv1_handle, 1)
            self._publish_ainv(tidx, (sBeta, sAinv, sAinvCal), ainv_copy_args, ainv1_handle, beta1_handle)
        else:
            cg0_shared_acc_consumer = self._cg0_kk_epi(
                kk_copy_args, tGrCumsumlog_1, tGrBeta_1, ainv1_handle, cg0_shared_acc_consumer
            )

            self._pair_inverse(tidx, sAinvCal, ainv0_handle, ainv1_handle)
            self._publish_ainv(tidx, (sBeta, sAinv, sAinvCal), ainv_copy_args, ainv0_handle, beta0_handle)
            qk_ready_producer, cg0_shared_acc_consumer = self._cg0_qk_epi(
                tidx, qk_copy_args, tGrCumsumlog_0, scale, (qk_ready_producer, cg0_shared_acc_consumer)
            )
            self._publish_ainv(tidx, (sBeta, sAinv, sAinvCal), ainv_copy_args, ainv1_handle, beta1_handle)
        qk_ready_producer, cg0_shared_acc_consumer = self._cg0_qk_epi(
            tidx, qk_copy_args, tGrCumsumlog_1, scale, (qk_ready_producer, cg0_shared_acc_consumer)
        )

        return (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        )

    @cute.jit
    def _cg0_kk_epi(self, copy_args, tGrCumsumlog, tGrBeta, ainv_handle, cg0_shared_acc_consumer):

        tiled_shared_t2r, tTR_tStS, tTR_tScS, tiled_ainv_cal_r2s, tCsAICal = copy_args
        tKKrKK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tKKrKK_out_cal = cute.make_rmem_tensor_like(tKKrKK, self.inverse_dtype)
        tCrAICal = tiled_ainv_cal_r2s.retile(tKKrKK_out_cal)
        kk_handle = cg0_shared_acc_consumer.wait_and_advance()
        for sub in cutlass.range(tKKrKK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, kk_handle.index],
                tKKrKK[None, 0, sub],
            )
        cute.arch.fence_view_async_tmem_load()
        kk_handle.release()
        for sub in cutlass.range(tKKrKK.shape[2]):

            self._scale_convert_shared_acc_fragment(
                tKKrKK,
                tGrCumsumlog,
                tGrBeta,
                tKKrKK_out_cal,
                self.inverse_dtype,
                sub,
            )
            cute.copy(
                tiled_ainv_cal_r2s,
                tCrAICal[None, 0, sub],
                tCsAICal[None, 0, sub, ainv_handle.index],
            )
        return cg0_shared_acc_consumer

    @cute.jit
    def _scale_convert_shared_acc_fragment(
        self, frag, tGr, scalar, out_frag, out_dtype, sub
    ):

        for k in cutlass.range(
            cute.size(tGr.shape[0]), vectorize=True, unroll_full=True
        ):
            frag[k, 0, sub] = frag[k, 0, sub] * tGr[k, 0, sub] * scalar
        out_frag[None, 0, sub].store(frag[None, 0, sub].load().to(out_dtype))

    @cute.jit
    def _apply_beta_upconvert_ainv(self, tCrAICal, tKKrBeta, tCrAIAcc):

        tCrAIAcc.store(tCrAICal.load().to(self.acc_dtype))
        for k in cutlass.range(cute.size(tCrAIAcc), vectorize=True, unroll_full=True):
            tCrAIAcc[k] = tCrAIAcc[k] * tKKrBeta[k]

    @cute.jit
    def cg0_skip_pair(self, pipeline_args: tuple) -> tuple:

        (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        ) = pipeline_args
        gate0_handle = load_gate_consumer.wait_and_advance()
        gate1_handle = load_gate_consumer.wait_and_advance()
        gate0_handle.release()
        gate1_handle.release()
        beta0_handle = load_beta_consumer.wait_and_advance()
        beta1_handle = load_beta_consumer.wait_and_advance()
        beta0_handle.release()
        beta1_handle.release()
        a_inv_ready_producer.advance()
        a_inv_ready_producer.advance()
        qk_ready_producer.advance()
        qk_ready_producer.advance()
        return (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        )

    @cute.jit
    def _cg1_o_drain(self, tidx, tmem_ptr, tiled_mma_qs, sO, q_state_acc_consumer, o_store_producer):

        cg1_tidx, g = self._cg1_thread(tidx)
        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )
        tCtQState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtQState
        )
        tCcQState = cute.make_identity_tensor(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_for_t2r = tCtQState[(None, None), 0, 0, 0]
        atom_o_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        tiled_o_t2r = tcgen05.make_tmem_copy(atom_o_t2r, tCtQState_for_t2r)
        thr_o_t2r = tiled_o_t2r.get_slice(cg1_tidx)
        tTR_tOtO = thr_o_t2r.partition_S(self._cg1_cols(tCtQState_mn_view, g))
        tTR_tOcO = thr_o_t2r.partition_D(self._cg1_cols(tCcQState, g))
        atom_o_r2s = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=True),
            self.io_dtype,
        )
        tiled_o_r2s = cute.make_tiled_copy_D(atom_o_r2s, tiled_o_t2r)
        thr_o_r2s = tiled_o_r2s.get_slice(cg1_tidx)
        tCsO = thr_o_r2s.partition_D(sO)
        o_handle = o_store_producer.acquire_and_advance()
        o_qs_handle = q_state_acc_consumer.wait_and_advance()
        tTR_tOrO = cute.make_rmem_tensor_like(tTR_tOcO, self.acc_dtype)
        tTR_rO_out = cute.make_rmem_tensor_like(tTR_tOrO, self.io_dtype)
        tRS_tOrO = tiled_o_r2s.retile(tTR_rO_out)
        cute.copy(
            tiled_o_t2r,
            tTR_tOtO[None, None, None, o_qs_handle.index],
            tTR_tOrO,
        )
        tTR_rO_out.store(tTR_tOrO.load().to(self.io_dtype))
        cute.copy(
            tiled_o_r2s,
            tRS_tOrO[None, None, 0],
            tCsO[None, None, g, o_handle.index],
        )
        cute.arch.fence_view_async_shared()
        o_qs_handle.release()
        o_handle.commit()
        return q_state_acc_consumer, o_store_producer

    @cute.jit
    def _gdnc_ship(self, pipe, base_ptr, stage_idx, stage_bytes: int, tidx):

        self.inverse_barrier.arrive_and_wait()
        cg0_tidx = tidx % (self.threads_per_warp * len(self.compute_group_0_warp_ids))
        if cg0_tidx == 0:
            full = pipe.sync_object_full.get_barrier(stage_idx)
            cute.arch.mbarrier_arrive(full)
            cute.arch.mbarrier_arrive_and_expect_tx(full, stage_bytes, self._peer)
            src = base_ptr + stage_idx * (stage_bytes // (self.io_dtype.width // 8))
            dst = cute.arch.map_dsmem_ptr(src, self._peer)
            rmbar = cute.arch.map_dsmem_ptr(full, self._peer)
            cute.arch.inline_ptx(
                "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], "
                + str(stage_bytes) + ", [{$r2}];",
                read_only_args=[dst, src, rmbar],
            )

    @cute.jit
    def _pair_inverse(
        self,
        tidx: cutlass.Int32,
        sAinvCal: cute.Tensor,
        ainv0_handle,
        ainv1_handle,
    ):

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0
        warp_id = cg0_tidx // 32
        lane_id = cg0_tidx % 32
        inverse_group = warp_id // 2
        inverse_local_warp = warp_id % 2
        sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            sAinvCal
        )
        sA0Work = sAinvCal_mn_view[None, None, ainv0_handle.index]
        sA1Work = sAinvCal_mn_view[None, None, ainv1_handle.index]

        inverse_stage = ainv0_handle.index
        if inverse_group == 1:
            inverse_stage = ainv1_handle.index
        sAWork = sAinvCal_mn_view[None, None, inverse_stage]

        sM_8x8 = cute.flat_divide(sAWork, (8, 8))
        self.inverse_barrier.arrive_and_wait()
        idx_8x8 = (inverse_local_warp * self.threads_per_warp + lane_id) // 8
        self._invert_diagonal_NxN_by_columns(sM_8x8[None, None, idx_8x8, idx_8x8], cg0_tidx, 8)
        self.inverse_barrier.arrive_and_wait()

        sM0_16x16 = cute.flat_divide(sA0Work, (16, 16))
        sM1_16x16 = cute.flat_divide(sA1Work, (16, 16))
        self._blockwise_diagonal_8x8_to_16x16(
            sM0_16x16[None, None, warp_id, warp_id], lane_id
        )
        self._blockwise_diagonal_8x8_to_16x16(
            sM1_16x16[None, None, warp_id, warp_id], lane_id
        )
        self.inverse_barrier.arrive_and_wait()

        sM_32x32 = cute.flat_divide(sAWork, (32, 32))
        self._blockwise_diagonal_16x16_to_32x32(
            sM_32x32[None, None, inverse_local_warp, inverse_local_warp], lane_id
        )
        self.inverse_barrier.arrive_and_wait()
        sM_64x64 = cute.flat_divide(sAWork, (64, 64))
        self._blockwise_diagonal_32x32_to_64x64(
            sM_64x64[None, None, 0, 0], inverse_local_warp, lane_id
        )
        self.inverse_barrier.arrive_and_wait()

    @cute.jit
    def _single_inverse(self, tidx: cutlass.Int32, sAinvCal: cute.Tensor, ainv_handle, group: int):

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0
        warp_id = cg0_tidx // 32
        lane_id = cg0_tidx % 32
        inverse_local_warp = warp_id % 2
        sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            sAinvCal
        )
        sAWork = sAinvCal_mn_view[None, None, ainv_handle.index]

        group_barrier = (self.inverse_group_barrier_id + group, 2 * self.threads_per_warp)

        self.inverse_barrier.arrive_and_wait()
        if warp_id // 2 == group:
            sM_8x8 = cute.flat_divide(sAWork, (8, 8))
            idx_8x8 = (inverse_local_warp * self.threads_per_warp + lane_id) // 8

            self._invert_diagonal_NxN(sM_8x8[None, None, idx_8x8, idx_8x8], cg0_tidx, 8)
            cute.arch.sync_warp()
            sM_16x16 = cute.flat_divide(sAWork, (16, 16))
            for t in cutlass.range_constexpr(2):
                tile = inverse_local_warp * 2 + t
                self._blockwise_diagonal_8x8_to_16x16(sM_16x16[None, None, tile, tile], lane_id)
            cute.arch.sync_warp()
            sM_32x32 = cute.flat_divide(sAWork, (32, 32))
            self._blockwise_diagonal_16x16_to_32x32(
                sM_32x32[None, None, inverse_local_warp, inverse_local_warp], lane_id
            )
            cute.arch.barrier(barrier_id=group_barrier[0], number_of_threads=group_barrier[1])
            sM_64x64 = cute.flat_divide(sAWork, (64, 64))
            self._blockwise_diagonal_32x32_to_64x64(
                sM_64x64[None, None, 0, 0], inverse_local_warp, lane_id, group_barrier
            )

        self.inverse_barrier.arrive_and_wait()

    @cute.jit
    def _publish_ainv(
        self,
        tidx: cutlass.Int32,
        smem_args: tuple,
        copy_args: tuple,
        ainv_handle,
        beta_handle,
    ):

        sBeta, sAinv, sAinvCal = smem_args
        tiled_shared_t2r, tTR_tScS = copy_args

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0

        sAinv_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sAinv)
        sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            sAinvCal
        )
        atom_ainv_s2r = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
        )
        tiled_ainv_s2r = cute.make_tiled_copy_D(atom_ainv_s2r, tiled_shared_t2r)
        thr_ainv_s2r = tiled_ainv_s2r.get_slice(cg0_tidx)
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            tiled_ainv_cal_s2r = tiled_ainv_s2r
            thr_ainv_cal_s2r = thr_ainv_s2r
        else:
            atom_ainv_cal_s2r = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.inverse_dtype,
                num_bits_per_copy=128,
            )
            tiled_ainv_cal_s2r = cute.make_tiled_copy_D(
                atom_ainv_cal_s2r, tiled_shared_t2r
            )
            thr_ainv_cal_s2r = tiled_ainv_cal_s2r.get_slice(cg0_tidx)
        tKKrBeta = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)

        tCsAI = thr_ainv_s2r.partition_S(sAinv_mn_view)[
            None, None, None, ainv_handle.index
        ]
        tCsAICal = thr_ainv_cal_s2r.partition_S(sAinvCal_mn_view)[
            None, None, None, ainv_handle.index
        ]
        tCrAI = cute.make_rmem_tensor_like(tCsAI, self.io_dtype)
        tCrAIAcc = cute.make_rmem_tensor_like(tCrAI, self.acc_dtype)
        tCrAICal = cute.make_rmem_tensor_like(tCsAICal, self.inverse_dtype)
        for k in cutlass.range(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            tKKrBeta[k] = sBeta[coord[1], 0, beta_handle.index]
        cute.copy(tiled_ainv_cal_s2r, tCsAICal, tCrAICal)
        self._apply_beta_upconvert_ainv(tCrAICal, tKKrBeta, tCrAIAcc)
        tCrAI.store(tCrAIAcc.load().to(self.io_dtype))
        cute.copy(tiled_ainv_s2r, tCrAI, tCsAI)
        cute.arch.fence_view_async_shared()
        if cutlass.const_expr(self.cg0_split):
            self._gdnc_ship(self._a_inv_ready_pipe, self._sAinv_base, ainv_handle.index, self.ainv_stage_bytes, tidx)
        else:
            ainv_handle.commit()
        beta_handle.release()

    @cute.jit
    def _cg0_qk_epi(self, tidx, copy_args, tGrCumsumlog, scale, pipeline_args):

        tiled_shared_t2r, tTR_tStS, tTR_tScS, tiled_qk_r2s, tCsQK = copy_args
        qk_ready_producer, cg0_shared_acc_consumer = pipeline_args
        qk_ready_handle = qk_ready_producer.acquire_and_advance()
        qk_handle = cg0_shared_acc_consumer.wait_and_advance()
        tQKrQK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tQKrQK_out = cute.make_rmem_tensor_like(tQKrQK, self.io_dtype)
        tCrQK = tiled_qk_r2s.retile(tQKrQK_out)
        for sub in cutlass.range(tQKrQK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, qk_handle.index],
                tQKrQK[None, 0, sub],
            )

            self._scale_convert_shared_acc_fragment(
                tQKrQK, tGrCumsumlog, scale, tQKrQK_out, self.io_dtype, sub
            )
            cute.copy(
                tiled_qk_r2s,
                tCrQK[None, 0, sub],
                tCsQK[None, 0, sub, qk_ready_handle.index],
            )
        cute.arch.fence_view_async_shared()
        cute.arch.fence_view_async_tmem_load()
        qk_handle.release()
        if cutlass.const_expr(self.cg0_split):
            self._gdnc_ship(self._qk_ready_pipe, self._sQk_base, qk_ready_handle.index, self.qk_stage_bytes, tidx)
        else:
            qk_ready_handle.commit()
        return qk_ready_producer, cg0_shared_acc_consumer

    def _make_acc_tensor_into_a_view(self, acc: cute.Tensor) -> cute.Tensor:

        acc_layout_divided = cute.logical_divide(acc.layout, (None, None, 2))
        acc_layout_a = cute.make_layout(
            (
                (acc_layout_divided.shape[0], acc_layout_divided.shape[2][0]),
                acc_layout_divided.shape[1],
                acc_layout_divided.shape[2][1],
            ),
            stride=(
                (acc_layout_divided.stride[0], acc_layout_divided.stride[2][0]),
                acc_layout_divided.stride[1],
                acc_layout_divided.stride[2][1],
            ),
        )
        return cute.make_tensor(acc.iterator, acc_layout_a)

    def _convert_f32_fragment_to_tf32_operand(
        self, fragment: cute.Tensor
    ) -> cute.Tensor:
        fragment_values = fragment.load()
        fragment_tf32 = cute.make_rmem_tensor_like(fragment, cutlass.Int32)
        for i in range(cute.size(fragment)):
            fragment_tf32[i] = cute.arch.cvt_f32_tf32(fragment_values[i])
        return fragment_tf32

    def _assume_tensor_iterator_alignment(
        self, tensor: cute.Tensor, alignment: int
    ) -> cute.Tensor:
        return cute.make_tensor(tensor.iterator.align(alignment), tensor.layout)

    @cute.jit
    def _invert_diagonal_NxN(self, mat_NxN, tidx, N: int = 8):

        tidx_in_group = tidx % N
        row_storage = cute.make_rmem_tensor((N,), mat_NxN.element_type)
        cute.autovec_copy(mat_NxN[tidx_in_group, None], row_storage)
        row = cute.make_rmem_tensor_like(row_storage, self.acc_dtype)
        row.store(row_storage.load().to(cutlass.Float32))

        for i in cutlass.range_constexpr(N):
            row[i] = 1.0 if tidx_in_group == i else row[i]
        for src_row in cutlass.range_constexpr(N - 1):
            row_scale = -row[src_row]
            for i in cutlass.range_constexpr(src_row):
                shfl_val = cute.arch.shuffle_sync(
                    row[i], src_row, mask=0xFFFFFFFF, mask_and_clamp=0b1100000011111
                )
                row[i] = (
                    row[i] + row_scale * shfl_val if tidx_in_group > src_row else row[i]
                )
            row[src_row] = row_scale if tidx_in_group > src_row else row[src_row]

        row_storage.store(row.load().to(mat_NxN.element_type))
        cute.autovec_copy(row_storage, mat_NxN[tidx_in_group, None])

    @cute.jit
    def _invert_diagonal_NxN_by_columns(self, mat_NxN, tidx, N: int = 8):

        j = tidx % N
        rows = cute.make_rmem_tensor((N, N), self.acc_dtype)
        for r in cutlass.range_constexpr(N):
            row_storage = cute.make_rmem_tensor((N,), mat_NxN.element_type)
            cute.autovec_copy(mat_NxN[r, None], row_storage)
            rows[r, None].store(row_storage.load().to(cutlass.Float32))
        col = cute.make_rmem_tensor((N,), self.acc_dtype)
        for r in cutlass.range_constexpr(N):
            col[r] = cutlass.Float32(mat_NxN[r, j])

        cute.arch.sync_warp()
        x = cute.make_rmem_tensor((N,), self.acc_dtype)
        for r in cutlass.range_constexpr(N):
            acc = -col[r]
            for s in cutlass.range_constexpr(r):
                row_scale = -rows[r, s]
                acc = acc + row_scale * x[s] if s > j else acc
            x[r] = acc if r > j else (1.0 if r == j else col[r])
        out = cute.make_rmem_tensor((N,), mat_NxN.element_type)
        out.store(x.load().to(mat_NxN.element_type))
        for r in cutlass.range_constexpr(N):
            if r >= j:
                mat_NxN[r, j] = out[r]

    @cute.jit
    def _blockwise_diagonal_8x8_to_16x16(self, mat_16x16, lane_id):

        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            mma_atom = cute.nvgpu.warp.MmaTF32Op((16, 8, 8))
        else:
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(
                mat_16x16.element_type, self.acc_dtype, (16, 8, 8)
            )
        tiled_mma = cute.make_tiled_mma(mma_atom, cute.make_layout((1, 1, 1)))
        thr_mma = tiled_mma.get_slice(lane_id)

        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=False),
                    cutlass.Float32,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=64,
                ),
                tiled_mma,
            )
        else:
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=False),
                    mat_16x16.element_type,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=True),
                    mat_16x16.element_type,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=True),
                    mat_16x16.element_type,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=1, transpose=False),
                    mat_16x16.element_type,
                ),
                tiled_mma,
            )

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        mat_8x8_2x2 = cute.flat_divide(mat_16x16, (8, 8))
        sDinv = mat_8x8_2x2[None, None, 1, 1]
        sC = mat_8x8_2x2[None, None, 1, 0]
        sC = cute.make_tensor(sC.iterator, cute.select(sC.layout, mode=[1, 0]))
        sAinv = mat_8x8_2x2[None, None, 0, 0]
        sAinv = cute.make_tensor(sAinv.iterator, cute.select(sAinv.layout, mode=[1, 0]))
        sO = mat_8x8_2x2[None, None, 1, 0]

        sDinv_m_bcast = cute.make_tensor(
            sDinv.iterator,
            cute.logical_product(sDinv.layout, (cute.make_layout((2,), stride=(0,)),)),
        )
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            sDinv_m_bcast = self._assume_tensor_iterator_alignment(sDinv_m_bcast, 16)
        sO_m_bcast = cute.make_tensor(
            sO.iterator,
            cute.logical_product(sO.layout, (cute.make_layout((2,), stride=(0,)),)),
        )
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            sO_m_bcast = self._assume_tensor_iterator_alignment(sO_m_bcast, 16)

        tOrDinv = tiled_mma.make_fragment_A(thr_mma.partition_A(sDinv_m_bcast))
        tOrC = tiled_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = tiled_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            tOrDinv_load = cute.make_rmem_tensor_like(tOrDinv, cutlass.Float32)
            tOrC_load = cute.make_rmem_tensor_like(tOrC, cutlass.Float32)
            tOrAinv_load = cute.make_rmem_tensor_like(tOrAinv, cutlass.Float32)
        else:
            tOrDinv_load = tOrDinv
            tOrC_load = tOrC
            tOrAinv_load = tOrAinv
        tDCrDC = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 8)))
        tOrO = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 8)))

        tOsDinv = D_thr_copy.partition_S(sDinv_m_bcast)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv_load)
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            tOsDinv = self._assume_tensor_iterator_alignment(tOsDinv, 16)
        if cutlass.const_expr(mat_16x16.element_type != cutlass.Float32):
            tOsDinv = cute.logical_divide(tOsDinv, (tOsDinv.shape[0], None, None))
            tOrDinv_cv = cute.logical_divide(
                tOrDinv_cv, (tOrDinv_cv.shape[0], None, None)
            )
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC_load)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv_load)
        tOsO = O_thr_copy.partition_D(sO_m_bcast)
        tOsO_full = tOsO
        tOsO = cute.logical_divide(tOsO, (tOsO.shape[0], None, None))
        tOrO_cv = O_thr_copy.retile(tOrO)
        tOrO_cv_full = tOrO_cv
        tOrO_cv = cute.logical_divide(tOrO_cv, (tOrO_cv.shape[0], None, None))
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        else:
            cute.copy(
                D_tiled_copy,
                tOsDinv[(None, 0), None, None],
                tOrDinv_cv[(None, 0), None, None],
            )
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        if cutlass.const_expr(mat_16x16.element_type == cutlass.Float32):
            tOrDinv = self._convert_f32_fragment_to_tf32_operand(tOrDinv_load)
            tOrC = self._convert_f32_fragment_to_tf32_operand(tOrC_load)
            tDCrDC.fill(0.0)
            cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)

            tDCrDC_cv = O_thr_copy.retile(tDCrDC)
            tDCrDC_store = cute.make_rmem_tensor_like(tDCrDC_cv, cutlass.Float32)
            tDCrDC_store.store(cutlass.Float32(0.0) - tDCrDC_cv.load())
            cute.copy(O_tiled_copy, tDCrDC_store, tOsO_full)
            cute.arch.sync_warp()

            tOsDC = D_thr_copy.partition_S(sO_m_bcast)
            tOrDC_load = cute.make_rmem_tensor_like(tOrDinv_load, cutlass.Float32)
            tOrDC_cv = D_thr_copy.retile(tOrDC_load)
            tOsDC = self._assume_tensor_iterator_alignment(tOsDC, 16)
            cute.copy(D_tiled_copy, tOsDC, tOrDC_cv)
            tOrDC = self._convert_f32_fragment_to_tf32_operand(tOrDC_load)

            cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
            tOrAinv = self._convert_f32_fragment_to_tf32_operand(tOrAinv_load)
            tOrO.fill(0.0)
            cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

            cute.copy(O_tiled_copy, tOrO_cv_full, tOsO_full)
        else:
            tDCrDC.fill(0.0)
            cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)
            tDCrDC.store(cutlass.Float32(0.0) - tDCrDC.load())
            tDCrDC_a = self._make_acc_tensor_into_a_view(tDCrDC)
            tOrDC = cute.make_rmem_tensor_like(tDCrDC_a, mat_16x16.element_type)
            tOrDC.store(tDCrDC_a.load().to(mat_16x16.element_type))

            cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
            tOrO.fill(0.0)
            cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

            tOrO_cv_cvt = cute.make_rmem_tensor_like(
                tOrO_cv[(None, 0), None, None], mat_16x16.element_type
            )
            tOrO_cv_cvt.store(
                tOrO_cv[(None, 0), None, None].load().to(mat_16x16.element_type)
            )
            cute.copy(O_tiled_copy, tOrO_cv_cvt, tOsO[(None, 0), None, None])

    @cute.jit
    def _blockwise_diagonal_16x16_to_32x32(self, mat_32x32, lane_id):

        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            mma_atom = cute.nvgpu.warp.MmaTF32Op((16, 8, 8))
        else:
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(
                mat_32x32.element_type, self.acc_dtype, (16, 8, 16)
            )
        tiled_mma = cute.make_tiled_mma(
            mma_atom, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
        )
        thr_mma = tiled_mma.get_slice(lane_id)

        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    cutlass.Float32,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=64,
                ),
                tiled_mma,
            )
        else:
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    mat_32x32.element_type,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    mat_32x32.element_type,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    mat_32x32.element_type,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    mat_32x32.element_type,
                ),
                tiled_mma,
            )

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        mat_16x16_2x2 = cute.flat_divide(mat_32x32, (16, 16))
        sDinv = mat_16x16_2x2[None, None, 1, 1]
        sC = mat_16x16_2x2[None, None, 1, 0]
        sC = cute.make_tensor(sC.iterator, cute.select(sC.layout, mode=[1, 0]))
        sAinv = mat_16x16_2x2[None, None, 0, 0]
        sAinv = cute.make_tensor(sAinv.iterator, cute.select(sAinv.layout, mode=[1, 0]))
        sO = mat_16x16_2x2[None, None, 1, 0]

        tOrDinv = tiled_mma.make_fragment_A(thr_mma.partition_A(sDinv))
        tOrC = tiled_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = tiled_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            tOrDinv_load = cute.make_rmem_tensor_like(tOrDinv, cutlass.Float32)
            tOrC_load = cute.make_rmem_tensor_like(tOrC, cutlass.Float32)
            tOrAinv_load = cute.make_rmem_tensor_like(tOrAinv, cutlass.Float32)
        else:
            tOrDinv_load = tOrDinv
            tOrC_load = tOrC
            tOrAinv_load = tOrAinv
        tDCrDC = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16)))
        tOrO = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16)))

        tOsDinv = D_thr_copy.partition_S(sDinv)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv_load)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC_load)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv_load)
        tOsO = O_thr_copy.partition_D(sO)
        tOrO_cv = O_thr_copy.retile(tOrO)

        cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            tOrDinv = self._convert_f32_fragment_to_tf32_operand(tOrDinv_load)
            tOrC = self._convert_f32_fragment_to_tf32_operand(tOrC_load)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)

        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            tDCrDC_cv = O_thr_copy.retile(tDCrDC)
            tDCrDC_store = cute.make_rmem_tensor_like(tDCrDC_cv, cutlass.Float32)
            tDCrDC_store.store(cutlass.Float32(0.0) - tDCrDC_cv.load())
            cute.copy(O_tiled_copy, tDCrDC_store, tOsO)
            cute.arch.sync_warp()

            tOsDC = D_thr_copy.partition_S(sO)
            tOrDC_load = cute.make_rmem_tensor_like(tOrDinv_load, cutlass.Float32)
            tOrDC_cv = D_thr_copy.retile(tOrDC_load)
            cute.copy(D_tiled_copy, tOsDC, tOrDC_cv)
            tOrDC = self._convert_f32_fragment_to_tf32_operand(tOrDC_load)
        else:
            tDCrDC.store(-tDCrDC.load())
            tDCrDC_a = self._make_acc_tensor_into_a_view(tDCrDC)
            tOrDC = cute.make_rmem_tensor_like(tDCrDC_a, mat_32x32.element_type)
            tOrDC.store(tDCrDC_a.load().to(mat_32x32.element_type))

        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        if cutlass.const_expr(mat_32x32.element_type == cutlass.Float32):
            tOrAinv = self._convert_f32_fragment_to_tf32_operand(tOrAinv_load)
        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        tOrO_cv_cvt = cute.make_rmem_tensor_like(tOrO_cv, mat_32x32.element_type)
        tOrO_cv_cvt.store(tOrO_cv.load().to(mat_32x32.element_type))
        cute.copy(O_tiled_copy, tOrO_cv_cvt, tOsO)

    @cute.jit
    def _blockwise_diagonal_32x32_to_64x64(self, mat_64x64, local_warp_id, lane_id, group_barrier=None):

        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            mma_atom = cute.nvgpu.warp.MmaTF32Op((16, 8, 8))
        else:
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(
                mat_64x64.element_type, self.acc_dtype, (16, 8, 16)
            )
        tiled_mma = cute.make_tiled_mma(
            mma_atom, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 32, 32)
        )
        thr_mma = tiled_mma.get_slice(lane_id)

        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    cutlass.Float32,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=32,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.Float32,
                    num_bits_per_copy=64,
                ),
                tiled_mma,
            )
        else:
            D_tiled_copy = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    mat_64x64.element_type,
                ),
                tiled_mma,
            )
            C_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    mat_64x64.element_type,
                ),
                tiled_mma,
            )
            A_tiled_copy = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    mat_64x64.element_type,
                ),
                tiled_mma,
            )
            O_tiled_copy = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    mat_64x64.element_type,
                ),
                tiled_mma,
            )

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        mat_32x32_2x2 = cute.flat_divide(mat_64x64, (32, 32))
        sDinv_full = mat_32x32_2x2[None, None, 1, 1]
        sC_full = mat_32x32_2x2[None, None, 1, 0]
        sAinv_full = mat_32x32_2x2[None, None, 0, 0]

        sDinv = cute.flat_divide(sDinv_full, (16, 32))[None, None, local_warp_id, 0]
        sC = cute.make_tensor(
            sC_full.iterator, cute.select(sC_full.layout, mode=[1, 0])
        )
        sAinv = cute.make_tensor(
            sAinv_full.iterator, cute.select(sAinv_full.layout, mode=[1, 0])
        )
        sO = cute.flat_divide(sC_full, (16, 32))[None, None, local_warp_id, 0]

        tOrDinv = tiled_mma.make_fragment_A(thr_mma.partition_A(sDinv))
        tOrC = tiled_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = tiled_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            tOrDinv_load = cute.make_rmem_tensor_like(tOrDinv, cutlass.Float32)
            tOrC_load = cute.make_rmem_tensor_like(tOrC, cutlass.Float32)
            tOrAinv_load = cute.make_rmem_tensor_like(tOrAinv, cutlass.Float32)
        else:
            tOrDinv_load = tOrDinv
            tOrC_load = tOrC
            tOrAinv_load = tOrAinv
        tDCrDC = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 32)))
        tOrO = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 32)))

        tOsDinv = D_thr_copy.partition_S(sDinv)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv_load)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC_load)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv_load)
        tOsO = O_thr_copy.partition_D(sO)
        tOrO_cv = O_thr_copy.retile(tOrO)

        cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            tOrDinv = self._convert_f32_fragment_to_tf32_operand(tOrDinv_load)
            tOrC = self._convert_f32_fragment_to_tf32_operand(tOrC_load)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)

        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            tDCrDC_cv = O_thr_copy.retile(tDCrDC)
            tDCrDC_store = cute.make_rmem_tensor_like(tDCrDC_cv, cutlass.Float32)
            tDCrDC_store.store(cutlass.Float32(0.0) - tDCrDC_cv.load())
            cute.copy(O_tiled_copy, tDCrDC_store, tOsO)
            if cutlass.const_expr(group_barrier is None):
                self.inverse_barrier.arrive_and_wait()
            else:
                cute.arch.barrier(barrier_id=group_barrier[0], number_of_threads=group_barrier[1])

            tOsDC = D_thr_copy.partition_S(sO)
            tOrDC_load = cute.make_rmem_tensor_like(tOrDinv_load, cutlass.Float32)
            tOrDC_cv = D_thr_copy.retile(tOrDC_load)
            cute.copy(D_tiled_copy, tOsDC, tOrDC_cv)
            tOrDC = self._convert_f32_fragment_to_tf32_operand(tOrDC_load)
        else:
            tDCrDC.store(-tDCrDC.load())
            tDCrDC_a = self._make_acc_tensor_into_a_view(tDCrDC)
            tOrDC = cute.make_rmem_tensor_like(tDCrDC_a, mat_64x64.element_type)
            tOrDC.store(tDCrDC_a.load().to(mat_64x64.element_type))

        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        if cutlass.const_expr(mat_64x64.element_type == cutlass.Float32):
            tOrAinv = self._convert_f32_fragment_to_tf32_operand(tOrAinv_load)
        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        tOrO_cv_cvt = cute.make_rmem_tensor_like(tOrO_cv, mat_64x64.element_type)
        tOrO_cv_cvt.store(tOrO_cv.load().to(mat_64x64.element_type))
        if cutlass.const_expr(group_barrier is None):
            self.inverse_barrier.arrive_and_wait()
        else:
            cute.arch.barrier(barrier_id=group_barrier[0], number_of_threads=group_barrier[1])
        cute.copy(O_tiled_copy, tOrO_cv_cvt, tOsO)

    def _state_ld_op(self):
        if self.dv_tile == 128:
            return tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32))
        return tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8))

    def _state_st_op(self):
        if self.dv_tile == 128:
            return tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32))
        return tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(8))

    def _state_inp_st_op(self):
        if self.dv_tile == 128:
            return tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16))
        return tcgen05.copy.St16x128bOp(tcgen05.copy.Repetition(8))

    def _cg1_thread(self, tidx):

        g = 0
        if cutlass.const_expr(self.cg1_warpgroups == 2):
            g = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // 8
        return tidx % (self.threads_per_warp * 4), g

    def _cg1_cols(self, t, g):

        if cutlass.const_expr(self.cg1_warpgroups == 1):
            return t
        d = cute.flat_divide(t, (cute.size(t, mode=[0]), cute.size(t, mode=[1]) // self.cg1_warpgroups))
        if cutlass.const_expr(cute.rank(t) == 2):
            return d[None, None, 0, g]
        return d[None, None, 0, g, None]

    def _cg1_tile_rep(self):

        return tcgen05.copy.Repetition(8 // self.cg1_warpgroups)

    @cute.jit
    def _load_initial_state(
        self,
        tidx,
        mS_init,
        mS_indices,
        head_idx,
        batch_idx,
        tmem_ptr,
        tiled_mma_kv,
        kv_acc_producer,
    ) -> pipeline.PipelineProducer:

        cg1_tidx, g = self._cg1_thread(tidx)

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        state_r2t_atom = cute.make_copy_atom(self._state_st_op(), self.acc_dtype)
        cState = cute.make_identity_tensor((self.mma_tiler_kv[0], self.mma_tiler_kv[1]))
        tCtState_for_r2t = tCtState[(None, None), 0, 0, 0]
        tiled_state_r2t = tcgen05.make_tmem_copy(state_r2t_atom, tCtState_for_r2t)
        thr_state_r2t = tiled_state_r2t.get_slice(cg1_tidx)
        tRT_tCtState = thr_state_r2t.partition_D(self._cg1_cols(tCtState_mn_view, g))
        tRT_tCcState = thr_state_r2t.partition_S(self._cg1_cols(cState, g))
        tRT_tCrState = cute.make_rmem_tensor_like(tRT_tCcState, self.acc_dtype)
        tGR_tCrState = cute.make_rmem_tensor_like(tRT_tCcState, self.state_dtype)

        batch_idx, v_slice = batch_idx
        if cutlass.const_expr(mS_indices is not None):
            state_row = cutlass.Int32(mS_indices[batch_idx])
        else:
            state_row = batch_idx
        gS_init = cute.flat_divide(
            mS_init[None, None, head_idx, state_row],
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
        )[None, None, v_slice, 0]
        tGR_tCgState = thr_state_r2t.partition_S(self._cg1_cols(gS_init, g))
        kv_acc_handle = kv_acc_producer.acquire_and_advance()
        for sub in cutlass.range(tGR_tCrState.shape[2]):

            cute.autovec_copy(
                tGR_tCgState[None, 0, sub],
                tGR_tCrState[None, 0, sub],
                l1c_evict_priority=self.state_load_l1c_evict_priority,
            )
            if cutlass.const_expr(self.acc_dtype != self.state_dtype):
                tRT_tCrState[None, 0, sub].store(
                    tGR_tCrState[None, 0, sub].load().to(self.acc_dtype)
                )
            else:
                tRT_tCrState = tGR_tCrState

            cute.copy(
                tiled_state_r2t,
                tRT_tCrState[None, 0, sub],
                tRT_tCtState[None, 0, sub, kv_acc_handle.index],
            )
        cute.arch.fence_view_async_tmem_store()

        self.init_state_store_barrier.arrive_and_wait()
        if tidx == self.threads_per_warp * self.compute_group_1_warp_ids[0]:
            cute.arch.mbarrier_arrive(kv_acc_handle.barrier)

        return kv_acc_producer

    @cute.jit
    def _store_empty_final_state(
        self,
        tidx,
        mS_init,
        mS_out,
        mS_indices,
        head_idx,
        batch_idx,
    ):

        num_threads_cg1 = self.threads_per_warp * len(self.compute_group_1_warp_ids)
        cg1_tidx, g = self._cg1_thread(tidx)
        cg1_tidx = cg1_tidx + g * self.threads_per_warp * 4
        state_elements = self.mma_tiler_kv[0] * self.mma_tiler_kv[1]
        batch_idx, v_slice = batch_idx
        v_base = v_slice * self.mma_tiler_kv[0]

        in_row = cutlass.Int32(mS_indices[batch_idx])
        out_row = cutlass.Int32(mS_indices[mS_indices.shape[0] // 2 + batch_idx])
        if out_row >= 0:
            for linear_idx in cutlass.range(
                cg1_tidx, state_elements, num_threads_cg1, unroll=1
            ):
                key_idx = linear_idx // self.mma_tiler_kv[0]
                value_idx = linear_idx - key_idx * self.mma_tiler_kv[0] + v_base
                mS_out[value_idx, key_idx, head_idx, out_row] = mS_init[
                    value_idx, key_idx, head_idx, in_row
                ]

    @cute.jit
    def _store_final_state(
        self,
        tidx,

        mS_out,
        mS_indices,
        head_idx,
        batch_idx,
        tmem_ptr,
        tiled_mma_kv,

        kv_acc_consumer,
        seqlen_b,
        mS_checkpoints,
        checkpoint_offset,
        checkpoint_every_n_tokens,
        cu_checkpoints,
    ):

        cg1_tidx, g = self._cg1_thread(tidx)

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        tCcState = cute.make_identity_tensor(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )

        atom_state_t2r = cute.make_copy_atom(self._state_ld_op(), self.acc_dtype)
        tCtState_for_t2r = tCtState[(None, None), 0, 0, 0]
        tiled_state_t2r = tcgen05.make_tmem_copy(atom_state_t2r, tCtState_for_t2r)
        thr_state_t2r = tiled_state_t2r.get_slice(cg1_tidx)
        tTR_tCtState = thr_state_t2r.partition_S(self._cg1_cols(tCtState_mn_view, g))
        tTR_tCcState = thr_state_t2r.partition_D(self._cg1_cols(tCcState, g))
        tTR_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.acc_dtype)
        tRG_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.state_dtype)

        batch_idx, v_slice = batch_idx

        kv_acc_handle = kv_acc_consumer.wait_and_advance()

        for sub in cutlass.range(tTR_rState.shape[2]):
            cute.copy(
                tiled_state_t2r,
                tTR_tCtState[None, 0, sub, kv_acc_handle.index],
                tTR_rState[None, 0, sub],
            )
            if cutlass.const_expr(self.acc_dtype != self.state_dtype):
                tRG_rState[None, 0, sub].store(
                    tTR_rState[None, 0, sub].load().to(self.state_dtype)
                )
            else:
                tRG_rState = tTR_rState
            if cutlass.const_expr(self.enable_checkpoints):
                if seqlen_b % checkpoint_every_n_tokens == 0:
                    num_valid_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                    if num_valid_chunks_b % 2 == 0:

                        ckpt_slot = cutlass.Int32(cu_checkpoints[checkpoint_offset])
                        if ckpt_slot >= 0:
                            gS_checkpoints = cute.flat_divide(
                                mS_checkpoints[None, None, head_idx, ckpt_slot],
                                (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
                            )[None, None, v_slice, 0]
                            tSgCheckpoints = thr_state_t2r.partition_D(self._cg1_cols(gS_checkpoints, g))
                            cute.autovec_copy(
                                tRG_rState[None, 0, sub],
                                tSgCheckpoints[None, 0, sub],
                                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                            )
            if cutlass.const_expr(self.store_final_state):

                state_row = cutlass.Int32(mS_indices[mS_indices.shape[0] // 2 + batch_idx])
                if state_row >= 0:
                    gS_out = cute.flat_divide(
                        mS_out[None, None, head_idx, state_row],
                        (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
                    )[None, None, v_slice, 0]
                    tRG_tCgState = thr_state_t2r.partition_D(self._cg1_cols(gS_out, g))
                    cute.autovec_copy(
                        tRG_rState[None, 0, sub],
                        tRG_tCgState[None, 0, sub],
                        l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                    )
        kv_acc_handle.release()
        return kv_acc_consumer

    @cute.jit
    def compute_group_1_chunk(
        self,
        tidx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        mma_args: tuple,
        smem_args: tuple,
        checkpoint_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
    ) -> tuple[
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        cutlass.Int32,
    ]:

        sV, sCumsumlog, sCumprod, sBeta, sO = smem_args

        mS_checkpoints, checkpoint_offset, checkpoint_every_n_tokens, cu_checkpoints, v_slice = checkpoint_args
        (
            load_v_consumer,
            load_gate_consumer,
            cg1_shared_acc_consumer,
            kv_acc_consumer,
            q_state_acc_consumer,
            kv_acc_producer,
            state_inp_ready_producer,
            vks_ready_producer,
            nv_ready_producer,
            decay_v_ready_producer,
            o_store_producer,
        ) = pipeline_args
        tiled_mma_kv, tiled_mma_qs, tiled_mma_qkv = mma_args
        chunk_iter, num_pairs_b, head_idx, seqlen_b, is_first_chunk, o_args = work_args

        cg1_tidx, g = self._cg1_thread(tidx)

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        tCcState = cute.make_identity_tensor(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        atom_state_t2r = cute.make_copy_atom(self._state_ld_op(), self.acc_dtype)
        atom_state_r2t = cute.make_copy_atom(self._state_st_op(), self.acc_dtype)
        tCtState_for_t2r = tCtState[(None, None), 0, 0, 0]
        tiled_state_t2r = tcgen05.make_tmem_copy(atom_state_t2r, tCtState_for_t2r)
        tiled_state_r2t = tcgen05.make_tmem_copy(atom_state_r2t, tCtState_for_t2r)
        thr_state_t2r = tiled_state_t2r.get_slice(cg1_tidx)
        thr_state_r2t = tiled_state_r2t.get_slice(cg1_tidx)
        tTR_tCtState = thr_state_t2r.partition_S(self._cg1_cols(tCtState_mn_view, g))
        tTR_tCcState = thr_state_t2r.partition_D(self._cg1_cols(tCcState, g))
        tRT_tCtState = thr_state_r2t.partition_D(self._cg1_cols(tCtState_mn_view, g))
        tTR_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.acc_dtype)
        tRG_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.state_dtype)

        state_inp_shape = tiled_mma_qs.partition_shape_A(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        tCtState_inp_fake = tiled_mma_qs.make_fragment_A(
            cute.append(state_inp_shape, self.tmem_state_inp_stages)
        )
        tCtState_inp = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_state_inp_offset, dtype=self.io_dtype),
            tCtState_inp_fake.layout,
        )
        tCtState_inp_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState_inp
        )
        tCcState_inp = cute.make_identity_tensor(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        atom_state_inp_r2t = cute.make_copy_atom(
            self._state_inp_st_op(), self.io_dtype
        )
        tCtState_inp_for_r2t = tCtState_inp_mn_view[None, None, 0]
        tiled_state_inp_r2t = tcgen05.make_tmem_copy(
            atom_state_inp_r2t, tCtState_inp_for_r2t
        )
        thr_state_inp_r2t = tiled_state_inp_r2t.get_slice(cg1_tidx)
        tRT_tCcState_inp = thr_state_inp_r2t.partition_S(self._cg1_cols(tCcState_inp, g))
        tRT_tCtState_inp = thr_state_inp_r2t.partition_D(self._cg1_cols(tCtState_inp_mn_view, g))
        tRT_rState_inp = cute.make_rmem_tensor_like(tRT_tCcState_inp, self.io_dtype)

        qkv_acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtShared_fake = tiled_mma_qkv.make_fragment_C(qkv_acc_shape)
        tCtShared = cute.make_tensor(
            tmem_ptr + self.tmem_cg1_shared_acc_offset,
            cute.flat_product(
                tCtShared_fake.layout,
                cute.make_layout((self.tmem_cg1_shared_acc_stages,)),
            ),
        )
        tCtShared_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtShared
        )
        tCcShared = cute.make_identity_tensor(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        atom_shared_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        tCtShared_for_t2r = tCtShared[(None, None), 0, 0, 0]
        tiled_shared_t2r = tcgen05.make_tmem_copy(atom_shared_t2r, tCtShared_for_t2r)
        thr_shared_t2r = tiled_shared_t2r.get_slice(cg1_tidx)
        tTR_tCtShared = thr_shared_t2r.partition_S(self._cg1_cols(tCtShared_mn_view, g))
        tTR_tCcShared = thr_shared_t2r.partition_D(self._cg1_cols(tCcShared, g))

        atom_ks_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        tiled_ks_t2r = tcgen05.make_tmem_copy(atom_ks_t2r, tCtShared_for_t2r)
        thr_ks_t2r = tiled_ks_t2r.get_slice(cg1_tidx)
        tTR_tCtKS = thr_ks_t2r.partition_S(self._cg1_cols(tCtShared_mn_view, g))
        tTR_tCcKS = thr_ks_t2r.partition_D(self._cg1_cols(tCcShared, g))

        qkv_inp_shape = tiled_mma_qkv.partition_shape_A(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        tCtShared_inp_fake = tiled_mma_qkv.make_fragment_A(
            cute.append(qkv_inp_shape, self.tmem_shared_inp_stages)
        )
        tCtShared_inp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_shared_inp_offset, dtype=self.io_dtype
            ),
            tCtShared_inp_fake.layout,
        )
        tCtShared_inp_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtShared_inp
        )
        tCcShared_inp = cute.make_identity_tensor(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        atom_shared_inp_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x128bOp(self._cg1_tile_rep()), self.io_dtype
        )
        tCtShared_inp_for_r2t = tCtShared_inp_mn_view[None, None, 0]
        tiled_shared_inp_r2t = tcgen05.make_tmem_copy(
            atom_shared_inp_r2t, tCtShared_inp_for_r2t
        )
        thr_shared_inp_r2t = tiled_shared_inp_r2t.get_slice(cg1_tidx)
        tRT_tCtShared_inp = thr_shared_inp_r2t.partition_D(self._cg1_cols(tCtShared_inp_mn_view, g))

        atom_vks_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x128bOp(self._cg1_tile_rep()), self.io_dtype
        )
        tiled_vks_r2t = tcgen05.make_tmem_copy(atom_vks_r2t, tCtShared_inp_for_r2t)
        thr_vks_r2t = tiled_vks_r2t.get_slice(cg1_tidx)
        tRT_tCtVKS_inp = thr_vks_r2t.partition_D(self._cg1_cols(tCtShared_inp_mn_view, g))

        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )
        tCtQState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtQState
        )
        tCcQState = cute.make_identity_tensor(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        atom_qs_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        atom_qs_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        tCtQState_for_t2r = tCtQState[(None, None), 0, 0, 0]
        tiled_qs_t2r = tcgen05.make_tmem_copy(atom_qs_t2r, tCtQState_for_t2r)
        tCtQState_for_r2t = tCtQState[(None, None), 0, 0, 0]
        tiled_qs_r2t = tcgen05.make_tmem_copy(atom_qs_r2t, tCtQState_for_r2t)
        thr_qs_t2r = tiled_qs_t2r.get_slice(cg1_tidx)
        thr_qs_r2t = tiled_qs_r2t.get_slice(cg1_tidx)
        tTR_tCtQS = thr_qs_t2r.partition_S(self._cg1_cols(tCtQState_mn_view, g))
        tTR_tCcQS = thr_qs_t2r.partition_D(self._cg1_cols(tCcQState, g))
        tRT_tCtQS = thr_qs_r2t.partition_D(self._cg1_cols(tCtQState_mn_view, g))
        tTR_rQS = cute.make_rmem_tensor_like(tTR_tCcQS, self.acc_dtype)

        tRT_tCcV = thr_shared_inp_r2t.partition_S(self._cg1_cols(tCcShared_inp, g))
        atom_v_s2r = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
            self.io_dtype,
        )
        tiled_v_s2r = cute.make_tiled_copy_S(
            atom_v_s2r,
            tiled_shared_inp_r2t,
        )
        thr_v_s2r = tiled_v_s2r.get_slice(cg1_tidx)

        atom_o_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(self._cg1_tile_rep()), self.acc_dtype
        )
        tiled_o_t2r = tcgen05.make_tmem_copy(atom_o_t2r, tCtQState_for_t2r)
        thr_o_t2r = tiled_o_t2r.get_slice(cg1_tidx)
        tTR_tOtO = thr_o_t2r.partition_S(self._cg1_cols(tCtQState_mn_view, g))
        tTR_tOcO = thr_o_t2r.partition_D(self._cg1_cols(tCcQState, g))
        atom_o_r2s = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=True),
            self.io_dtype,
        )
        tiled_o_r2s = cute.make_tiled_copy_D(atom_o_r2s, tiled_o_t2r)
        thr_o_r2s = tiled_o_r2s.get_slice(cg1_tidx)

        tCsO = thr_o_r2s.partition_D(sO)

        sV_vt_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sV)
        tCsV = thr_v_s2r.partition_S(sV_vt_view)

        tGrCumprod = cute.make_rmem_tensor_like(tTR_tCcShared, self.acc_dtype)
        tGrDecayScale = cute.make_rmem_tensor_like(tTR_tCcShared, self.acc_dtype)

        is_pair_first = (chunk_iter & 1) == 0

        valid_state = is_first_chunk == False  # noqa: E712
        if cutlass.const_expr(self.use_initial_state):
            valid_state = True
            if is_pair_first:
                kv_acc_producer.advance()
                kv_acc_producer.advance()

        checkpoint_token = self.b_t * chunk_iter
        ckpt_due = cutlass.Boolean(False)
        ckpt_slot = cutlass.Int32(-1)
        if cutlass.const_expr(self.enable_checkpoints):
            if checkpoint_token > 0:
                if checkpoint_token <= seqlen_b:
                    if checkpoint_token % checkpoint_every_n_tokens == 0:
                        ckpt_due = cutlass.Boolean(True)

                        ckpt_slot = cutlass.Int32(cu_checkpoints[checkpoint_offset])

        gate_handle = load_gate_consumer.wait_and_advance()

        cumprod_total = sCumprod[self.b_t - 1, 0, gate_handle.index]

        kv_prev_handle = kv_acc_consumer.current_handle()
        if valid_state:
            kv_prev_handle = kv_acc_consumer.wait_and_advance()

            state_inp_handle = state_inp_ready_producer.current_handle()
            state_inp_ready_producer.advance()
            cute.copy(
                tiled_state_t2r,
                tTR_tCtState[None, 0, None, kv_prev_handle.index],
                tTR_rState[None, 0, None],
            )
            tRT_rState_inp[None, 0, None].store(
                tTR_rState[None, 0, None].load().to(self.io_dtype)
            )
            cute.copy(
                tiled_state_inp_r2t,
                tRT_rState_inp[None, 0, None],
                tRT_tCtState_inp[None, 0, None, state_inp_handle.index],
            )
            cute.arch.fence_view_async_tmem_store()
            state_inp_handle.commit()
            if cutlass.const_expr(self.enable_checkpoints):
                if ckpt_slot >= 0:

                    gS_checkpoints = cute.flat_divide(
                        mS_checkpoints[None, None, head_idx, ckpt_slot],
                        (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
                    )[None, None, v_slice, 0]
                    tSgCheckpoints = thr_state_t2r.partition_D(self._cg1_cols(gS_checkpoints, g))
                    if cutlass.const_expr(self.state_dtype != self.acc_dtype):
                        tRG_rState[None, 0, None].store(
                            tTR_rState[None, 0, None].load().to(self.state_dtype)
                        )
                    else:
                        tRG_rState = tTR_rState
                    cute.autovec_copy(
                        tRG_rState[None, 0, None],
                        tSgCheckpoints[None, 0, None],
                        l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                    )
            for k in cutlass.range(cute.size(tTR_rState), vectorize=True):
                tTR_rState[k] = tTR_rState[k] * cumprod_total
            cute.copy(
                tiled_state_r2t,
                tTR_rState[None, 0, None],
                tRT_tCtState[None, 0, None, kv_prev_handle.index],
            )
            if cutlass.const_expr(self.enable_checkpoints):
                if ckpt_due:
                    checkpoint_offset += 1

        if cutlass.const_expr(self.c1_reorder):
            if chunk_iter > 0:
                o_handle = o_store_producer.acquire_and_advance()
                o_qs_handle = q_state_acc_consumer.wait_and_advance()
                tTR_tOrO = cute.make_rmem_tensor_like(tTR_tOcO, self.acc_dtype)
                tTR_rO_out = cute.make_rmem_tensor_like(tTR_tOrO, self.io_dtype)
                tRS_tOrO = tiled_o_r2s.retile(tTR_rO_out)
                cute.copy(
                    tiled_o_t2r,
                    tTR_tOtO[None, None, None, o_qs_handle.index],
                    tTR_tOrO,
                )
                tTR_rO_out.store(tTR_tOrO.load().to(self.io_dtype))
                cute.copy(
                    tiled_o_r2s,
                    tRS_tOrO[None, None, 0],
                    tCsO[None, None, g, o_handle.index],
                )
                cute.arch.fence_view_async_shared()
                o_qs_handle.release()
                o_handle.commit()
        for k in cutlass.range_constexpr(cute.size(tTR_tCcShared)):
            coord = tTR_tCcShared[k]
            tGrCumprod[k] = sCumprod[coord[1], 0, gate_handle.index]
        last_cumsumlog = sCumsumlog[self.b_t - 1, 0, gate_handle.index]
        for k in cutlass.range_constexpr(0, cute.size(tTR_tCcShared), 2):
            coord0 = tTR_tCcShared[k]
            coord1 = tTR_tCcShared[k + 1]
            decay_diff = cute.arch.add_packed_f32x2(
                (last_cumsumlog, last_cumsumlog),
                (
                    -sCumsumlog[coord0[1], 0, gate_handle.index],
                    -sCumsumlog[coord1[1], 0, gate_handle.index],
                ),
                ftz=False,
                rnd="rn",
            )
            tGrDecayScale[k] = cute.math.exp2(decay_diff[0], fastmath=True)
            tGrDecayScale[k + 1] = cute.math.exp2(decay_diff[1], fastmath=True)
        gate_handle.release()

        vks_handle = vks_ready_producer.current_handle()
        vks_ready_producer.advance()
        v_handle = load_v_consumer.wait_and_advance()
        tRT_rV = cute.make_rmem_tensor_like(tRT_tCcV, self.io_dtype)
        tCrV = tiled_v_s2r.retile(tRT_rV)

        cute.copy(
            tiled_v_s2r,
            tCsV[None, None, g, v_handle.index],
            tCrV[None, None, 0],
        )

        if valid_state:
            ks_handle = cg1_shared_acc_consumer.wait_and_advance()
            tTR_rKS = cute.make_rmem_tensor_like(tTR_tCcKS, self.acc_dtype)
            cute.copy(
                tiled_ks_t2r,
                tTR_tCtKS[None, None, None, ks_handle.index],
                tTR_rKS,
            )
            for k in cutlass.range(cute.size(tTR_rKS), vectorize=True):
                tTR_rKS[k] = tTR_rKS[k] * tGrCumprod[k]

            cute.arch.fence_view_async_tmem_load()
            ks_handle.release()
            for k in cutlass.range(cute.size(tTR_rKS), vectorize=True):
                tRT_rV[k] = tRT_rV[k] - tTR_rKS[k].to(self.io_dtype)
        cute.copy(
            tiled_vks_r2t,
            tRT_rV,
            tRT_tCtVKS_inp[None, None, None, 0],
        )

        cute.arch.fence_view_async_tmem_store()
        vks_handle.commit()
        if valid_state:
            kv_prev_handle.release()

        if valid_state:
            qs_handle = q_state_acc_consumer.wait_and_advance()
            cute.copy(
                tiled_qs_t2r,
                tTR_tCtQS[None, None, 0, qs_handle.index],
                tTR_rQS[None, None, 0],
            )
            for k in cutlass.range(cute.size(tTR_rQS), vectorize=True):
                tTR_rQS[k] = tTR_rQS[k] * tGrCumprod[k] * scale
            cute.copy(
                tiled_qs_r2t,
                tTR_rQS[None, None, 0],
                tRT_tCtQS[None, None, 0, qs_handle.index],
            )
            cute.arch.fence_view_async_tmem_store()
            qs_handle.release()

        nv_handle = cg1_shared_acc_consumer.wait_and_advance()
        v_handle.release()
        tTR_rNv = cute.make_rmem_tensor_like(tTR_tCcShared, self.acc_dtype)
        tTR_rNv_inp = cute.make_rmem_tensor_like(tTR_rNv, self.io_dtype)
        for sub in cutlass.range(tTR_rNv.shape[1]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tCtShared[None, sub, 0, nv_handle.index],
                tTR_rNv[None, sub, 0],
            )
            tTR_rNv_inp[None, sub, 0].store(
                tTR_rNv[None, sub, 0].load().to(self.io_dtype)
            )

        cute.arch.fence_view_async_tmem_load()
        nv_handle.release()

        tTR_rDv = tTR_rNv
        for sub in cutlass.range(tTR_rDv.shape[1]):
            for k in cutlass.range(cute.size(tTR_rDv, mode=[0]), vectorize=True):
                tTR_rDv[k, sub, 0] = tTR_rDv[k, sub, 0] * tGrDecayScale[k, sub, 0]

        nv_ready_handle = nv_ready_producer.current_handle()
        nv_ready_producer.advance()
        decay_v_ready_handle = decay_v_ready_producer.current_handle()
        decay_v_ready_producer.advance()

        for sub in cutlass.range(tTR_rDv.shape[1]):
            cute.copy(
                tiled_shared_inp_r2t,
                tTR_rNv_inp[None, sub, 0],
                tRT_tCtShared_inp[None, sub, 0, 0],
            )
            tTR_rNv_inp[None, sub, 0].store(
                tTR_rDv[None, sub, 0].load().to(self.io_dtype)
            )
            cute.copy(
                tiled_shared_inp_r2t,
                tTR_rNv_inp[None, sub, 0],
                tRT_tCtShared_inp[None, sub, 0, 1],
            )
        cute.arch.fence_view_async_tmem_store()
        nv_ready_handle.commit()
        decay_v_ready_handle.commit()

        if cutlass.const_expr(not self.c1_reorder):
            if cutlass.const_expr(self.o_store == "cg1"):

                if chunk_iter > 0:
                    self._cg1_o_store(tidx, (chunk_iter - 1) & 1, chunk_iter - 1, seqlen_b, head_idx, v_slice, o_args)
                o_stage = chunk_iter & 1
            else:
                o_handle = o_store_producer.acquire_and_advance()
                o_stage = o_handle.index
            o_qs_handle = q_state_acc_consumer.wait_and_advance()
            tTR_tOrO = cute.make_rmem_tensor_like(tTR_tOcO, self.acc_dtype)
            tTR_rO_out = cute.make_rmem_tensor_like(tTR_tOrO, self.io_dtype)
            tRS_tOrO = tiled_o_r2s.retile(tTR_rO_out)
            cute.copy(
                tiled_o_t2r,
                tTR_tOtO[None, None, None, o_qs_handle.index],
                tTR_tOrO,
            )
            tTR_rO_out.store(tTR_tOrO.load().to(self.io_dtype))
            cute.copy(
                tiled_o_r2s,
                tRS_tOrO[None, None, 0],
                tCsO[None, None, g, o_stage],
            )
            if cutlass.const_expr(self.o_store == "tma"):

                cute.arch.fence_view_async_shared()
            o_qs_handle.release()
            if cutlass.const_expr(self.o_store == "tma"):
                o_handle.commit()

        return (
            load_v_consumer,
            load_gate_consumer,
            cg1_shared_acc_consumer,
            kv_acc_consumer,
            q_state_acc_consumer,
            kv_acc_producer,
            state_inp_ready_producer,
            vks_ready_producer,
            nv_ready_producer,
            decay_v_ready_producer,
            o_store_producer,
            checkpoint_offset,
        )

    @cute.jit
    def epilogue_warp(
        self,
        smem_args,
        tma_args,
        pipeline_args,
        work_args,
        tensormap_args,
    ) -> pipeline.PipelineConsumer:

        (sO,) = smem_args
        (tma_o,) = tma_args
        (o_store_consumer,) = pipeline_args
        head_idx, chunk_offset, v_slice = work_args
        tensormap_manager, tensormap_o_ptr = tensormap_args

        o_handle = o_store_consumer.wait_and_advance()

        cta_layout = cute.make_layout(1)

        o_tile = cute.select(self.mma_tiler_qkv, mode=[0, 1])

        mO = cute.domain_offset(
            (cutlass.Int32(0), chunk_offset),
            tma_o.tma_tensor[None, None, head_idx],
        )

        gO = cute.flat_divide(mO, o_tile)

        tOsO, tOgO = cpasync.tma_partition(
            tma_o.atom,
            0,
            cta_layout,
            cute.group_modes(sO, 0, 2),
            cute.group_modes(gO, 0, 2),
        )

        cute.copy(
            tma_o.atom,
            tOsO[(None, o_handle.index)],
            tOgO[(None, v_slice, 0)],
            tma_desc_ptr=tensormap_manager.get_tensormap_ptr(
                tensormap_o_ptr, cute.AddressSpace.generic
            ),
        )

        cute.arch.cp_async_bulk_commit_group()
        cute.arch.cp_async_bulk_wait_group(0)

        o_handle.release()

        return o_store_consumer

    @cute.jit
    def _cg1_o_store(self, tidx, o_stage, chunk_iter, seqlen_b, head_idx, v_slice, o_args):

        s_ptr, mO, batch_start = o_args
        cg1_tidx, g = self._cg1_thread(tidx)
        lane = tidx % self.threads_per_warp
        w = cute.arch.make_warp_uniform(cg1_tidx // self.threads_per_warp)
        dvw = self.dv_tile // 4
        cpr = dvw // 8
        tpi = self.threads_per_warp // cpr
        vl = dvw * w + 8 * (lane % cpr)
        cute.arch.sync_warp()
        s_base = s_ptr.toint() + o_stage * (self.dv_tile * self.b_t * 2) + (vl // 64) * (64 * self.b_t * 2)
        mOh = mO[None, None, head_idx]
        g_base = mOh.iterator.toint() + cutlass.Int64((v_slice * self.dv_tile + vl) * 2)
        g_ld = cutlass.Int64(mOh.stride[1]) * 2
        row0 = batch_start + chunk_iter * self.b_t
        row_end = batch_start + seqlen_b
        words = []
        for i in cutlass.range_constexpr(32 // tpi):
            t = 32 * g + tpi * i + lane // cpr
            words.append(
                cute.arch.inline_ptx(
                    "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                    write_only_types=[cutlass.Int32] * 4,
                    read_only_args=[s_base + 128 * t + (((vl % 64) * 2) ^ ((t & 7) << 4))],
                )
            )
        for i in cutlass.range_constexpr(32 // tpi):
            row = row0 + 32 * g + tpi * i + lane // cpr
            cute.arch.inline_ptx(
                "{\n .reg .pred p;\n setp.lt.s32 p, {$r0}, {$r1};\n"
                " @p st.global.v4.b32 [{$r2}], {{$r3}, {$r4}, {$r5}, {$r6}};\n}",
                read_only_args=[row, row_end, g_base + cutlass.Int64(row) * g_ld, *words[i]],
            )

    @cute.jit
    def _transform_to_position_independent_layout(
        self, tensor: cute.Tensor, swizzle_inner: cute.Swizzle
    ) -> cute.Tensor:
        wo_swizzle_iter = cute.recast_ptr(tensor.iterator, swizzle_=None)
        pisl_swizzle_base = int(math.log2(self.io_dtype.width)) - 1
        pisl_swizzle = cute.make_swizzle(
            swizzle_inner.num_bits, pisl_swizzle_base, swizzle_inner.num_shift
        )
        tensor_pisl = cute.make_composed_layout(pisl_swizzle, 0, tensor.layout)
        return cute.make_tensor(wo_swizzle_iter, tensor_pisl)

    @staticmethod
    def get_workspace_size(num_sm: int, B: int, HQ: int, HV: int, is_persistent: bool):

        if is_persistent:
            return (
                GatedDeltaNetChunkedKernel.bytes_per_tensormap
                * GatedDeltaNetChunkedKernel.num_tensormaps
                * num_sm
            )
        HO = HQ if HQ >= HV else HV
        return (
            GatedDeltaNetChunkedKernel.bytes_per_tensormap
            * GatedDeltaNetChunkedKernel.num_tensormaps
            * (B * HO)
        )

    @cute.jit
    def initialize_workspace(
        self, workspace: cute.Tensor, grid_dim: Tuple[int, int, int]
    ):
        workspace = cute.make_tensor(
            workspace.iterator,
            cute.make_layout(
                (
                    grid_dim[0] * grid_dim[1] * grid_dim[2],
                    GatedDeltaNetChunkedKernel.num_tensormaps,
                    GatedDeltaNetChunkedKernel.bytes_per_tensormap,
                ),
                stride=(
                    GatedDeltaNetChunkedKernel.num_tensormaps
                    * GatedDeltaNetChunkedKernel.bytes_per_tensormap,
                    GatedDeltaNetChunkedKernel.bytes_per_tensormap,
                    1,
                ),
            ),
        )
        return workspace

