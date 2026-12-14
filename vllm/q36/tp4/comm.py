# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import has_op, load_ops

logger = init_logger(__name__)

WORLD = 4
SLOTS = 3
BULK_MAX_CTAS = 1024
HIDDEN = 2048
HIDDEN_ROW_BYTES = HIDDEN * 2
HIDDEN_CHANNEL_ROWS = 2048
SAMPLE_XCH_ROW_BYTES = 8 * 2 * 256
SAMPLE_LOCAL_VOCAB = 62080
SAMPLE_GCH_ROW_BYTES = SAMPLE_LOCAL_VOCAB * 2

SF_LINEAR, SF_R8C4, SF_R128C4 = 0, 1, 2
AR_NUM_CFGS = 9

def _rup(a: int, b: int) -> int:
    return ((a + b - 1) // b) * b

def channel_data_bytes(max_rows: int, row_bytes: int) -> int:
    return SLOTS * WORLD * max_rows * row_bytes

def channel_bytes(max_rows: int, row_bytes: int) -> int:
    return _rup(channel_data_bytes(max_rows, row_bytes) + 4 * max_rows, 256)

def bulk_data_bytes(cap: int, row_bytes: int) -> int:
    cap4 = (cap + 3) // 4
    return 2 * WORLD * cap4 * row_bytes + 2 * cap * row_bytes

def bulk_channel_bytes(cap: int, row_bytes: int) -> int:
    return _rup(bulk_data_bytes(cap, row_bytes) + 4 * BULK_MAX_CTAS, 256)

def bulk_default_ctas(device: torch.device | int = 0) -> int:
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return min(2 * sms, BULK_MAX_CTAS)

@functools.cache
def ensure(required: bool | None = None) -> bool:
    load_ops(["comm"], required=required)
    if not has_op("comm_allreduce_bf16"):
        return False
    for name in (
        "comm_allreduce_bf16",
        "comm_bulk_allreduce_bf16",
        "comm_ar_add_rmsnorm_quant",
        "comm_ar_pushed_add_rmsnorm_quant",
        "comm_ar_moe_combine_norm",
        "comm_bulk_add_rmsnorm_quant",
        "comm_bulk_moe_combine_norm",
        "comm_mxskinny_push",
        "comm_router_route_norm_pushed",
        "comm_moe_fc2_push",
    ):
        try:
            torch.library.register_fake("q36_ops::" + name)(lambda *a, **k: None)
        except RuntimeError:
            pass
    return True

@dataclass(frozen=True)
class Channel:
    peer: list[int]
    counter: int
    rank: int
    world: int
    slot_bytes: int
    max_rows: int
    ctas: int = 0

    @classmethod
    def one_shot(cls, bases: list[int], rank: int, offset: int, max_rows: int, row_bytes: int) -> Channel:
        assert len(bases) == WORLD and 0 <= rank < WORLD
        assert offset % 256 == 0 and row_bytes % 16 == 0
        peer = [b + offset for b in bases]
        counter = peer[rank] + channel_data_bytes(max_rows, row_bytes)
        return cls(peer=peer, counter=counter, rank=rank, world=WORLD,
                   slot_bytes=max_rows * row_bytes, max_rows=max_rows, ctas=0)

    @classmethod
    def bulk(cls, bases: list[int], rank: int, offset: int, cap: int, row_bytes: int, ctas: int) -> Channel:
        assert len(bases) == WORLD and 0 <= rank < WORLD
        assert offset % 256 == 0 and row_bytes % 16 == 0 and 1 <= ctas <= BULK_MAX_CTAS
        peer = [b + offset for b in bases]
        counter = peer[rank] + bulk_data_bytes(cap, row_bytes)
        return cls(peer=peer, counter=counter, rank=rank, world=WORLD,
                   slot_bytes=cap * row_bytes, max_rows=cap, ctas=ctas)

    def init(self, device_idx: int) -> None:
        ensure(required=True)
        if self.ctas > 0:
            torch.ops.q36_ops.comm_init_bulk_channel(
                self.peer, self.counter, self.rank, self.world, self.slot_bytes, self.max_rows, device_idx)
        else:
            torch.ops.q36_ops.comm_init_channel(
                self.peer, self.counter, self.rank, self.world, self.slot_bytes, self.max_rows, device_idx)

class LocalPeerGroup:

    def __init__(self, devices: list[int], bytes_per_rank: int):
        ensure(required=True)
        self.devices = list(devices)
        self._handle = int(torch.ops.q36_ops.comm_peer_group_create(self.devices, int(bytes_per_rank)))
        self.bases: list[int] = [int(x) for x in torch.ops.q36_ops.comm_peer_group_bases(self._handle)]
        self.bytes_per_rank: int = int(torch.ops.q36_ops.comm_peer_group_bytes(self._handle))

    def close(self) -> None:
        if self._handle:
            torch.ops.q36_ops.comm_peer_group_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

class TP4CommContext:

    def __init__(self, sample_xch_rows: int = 6144, sample_gch_rows: int = 1536, bulk_rows: int = 16640):
        import torch.distributed as dist
        from vllm.distributed import get_tp_group

        ensure(required=True)
        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.world = tp.world_size
        assert self.world == WORLD, f"TP4CommContext requires world_size=4, got {self.world}"
        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        dev_idx = self.device.index

        off = 0
        off_hidden = off
        off += channel_bytes(HIDDEN_CHANNEL_ROWS, HIDDEN_ROW_BYTES)
        off_xch = off
        off += channel_bytes(sample_xch_rows, SAMPLE_XCH_ROW_BYTES)
        off_gch = off
        off += channel_bytes(sample_gch_rows, SAMPLE_GCH_ROW_BYTES)
        off_bulk = off
        off += bulk_channel_bytes(bulk_rows, HIDDEN_ROW_BYTES)
        total_bytes = _rup(off, 2 << 20)

        self._symm_buf = None
        self._symm_handle = None
        self._symm_peers = None
        self._ipc_ptrs: list[int] | None = None
        bases = self._alloc_peer_bases(tp, total_bytes)

        ctas = bulk_default_ctas(self.device)
        self.hidden = Channel.one_shot(bases, self.rank, off_hidden, HIDDEN_CHANNEL_ROWS, HIDDEN_ROW_BYTES)
        self.sample_xch = Channel.one_shot(bases, self.rank, off_xch, sample_xch_rows, SAMPLE_XCH_ROW_BYTES)
        self.sample_gch = Channel.one_shot(bases, self.rank, off_gch, sample_gch_rows, SAMPLE_GCH_ROW_BYTES)
        self.bulk = Channel.bulk(bases, self.rank, off_bulk, bulk_rows, HIDDEN_ROW_BYTES, ctas)

        self.hidden.init(dev_idx)
        self.sample_xch.init(dev_idx)
        self.sample_gch.init(dev_idx)
        self.bulk.init(dev_idx)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=tp.cpu_group)
        logger.info(
            "q36 TP4 Lamport comm ready (rank=%d/%d, %.1f MiB/rank, bulk_cap=%d ctas=%d, backend=%s)",
            self.rank, self.world, total_bytes / (1 << 20), bulk_rows, ctas, self.backend,
        )

    def _alloc_peer_bases(self, tp: Any, total_bytes: int) -> list[int]:
        import torch.distributed as dist

        try:
            import torch.distributed._symmetric_memory as symm_mem

            buf = symm_mem.empty(total_bytes, dtype=torch.uint8, device=self.device)
            handle = symm_mem.rendezvous(buf, tp.device_group.group_name)
            peers = [
                handle.get_buffer(r, (total_bytes,), torch.uint8, storage_offset=0)
                for r in range(WORLD)
            ]
            bases = [int(p.data_ptr()) for p in peers]
            if all(b != 0 and b % 256 == 0 for b in bases):
                self._symm_buf = buf
                self._symm_handle = handle
                self._symm_peers = peers
                self.backend = "symm_mem"
                return bases
        except Exception as e:  # noqa: BLE001
            logger.warning("q36 TP4 symm_mem unavailable (%s), falling back to CUDA IPC", e)

        from vllm import _custom_ops as vops

        ptr, ipc_handle = vops.allocate_shared_buffer_and_handle(total_bytes)
        handles: list[Any] = [None] * WORLD
        dist.all_gather_object(handles, ipc_handle, group=tp.cpu_group)
        bases = []
        for r in range(WORLD):
            if r == self.rank:
                bases.append(int(ptr))
            else:
                bases.append(int(vops.open_mem_handle(handles[r])))
        self._ipc_ptrs = bases
        self.backend = "cuda_ipc"
        return bases

_CTX: TP4CommContext | None = None

def get_comm(sample_xch_rows: int = 6144, sample_gch_rows: int = 1536, bulk_rows: int = 16640) -> TP4CommContext:
    global _CTX
    if _CTX is None:
        _CTX = TP4CommContext(
            sample_xch_rows=sample_xch_rows, sample_gch_rows=sample_gch_rows, bulk_rows=bulk_rows
        )

        from vllm.q36 import flags_r4_tp4 as _r4t

        if _r4t.TP4_RANK_CPUS:
            from vllm.q36.tp4 import affinity as _aff

            _aff.pin_rank(_CTX.device.index, _CTX.world)
    return _CTX

def get_comm_if_ready() -> TP4CommContext | None:
    return _CTX

def allreduce_bf16(ch: Channel, out: torch.Tensor, x: torch.Tensor, *, cfg: int = -1, pdl: bool = True) -> None:
    torch.ops.q36_ops.comm_allreduce_bf16(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows, out, x, cfg, pdl)

def bulk_allreduce_bf16(ch: Channel, out: torch.Tensor, x: torch.Tensor, *, pdl: bool = True) -> None:
    torch.ops.q36_ops.comm_bulk_allreduce_bf16(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows, ch.ctas, out, x, pdl)

def _u8(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.view(torch.uint8)

def ar_add_rmsnorm_quant(
    ch: Channel, q: torch.Tensor, sf: torch.Tensor, y: torch.Tensor | None, residual: torch.Tensor | None,
    x: torch.Tensor, w: torch.Tensor, eps: float, m: int, sf_layout: int = SF_R128C4, pdl: bool = True,
) -> None:
    q, sf = _u8(q), _u8(sf)
    if ch.ctas > 0:
        torch.ops.q36_ops.comm_bulk_add_rmsnorm_quant(
            ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows, ch.ctas,
            q, sf, y, residual, x, w, float(eps), m, sf_layout, pdl)
    else:
        torch.ops.q36_ops.comm_ar_add_rmsnorm_quant(
            ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows,
            q, sf, y, residual, x, w, float(eps), m, sf_layout, pdl)

def ar_pushed_add_rmsnorm_quant(
    ch: Channel, q: torch.Tensor, sf: torch.Tensor, y: torch.Tensor | None, residual: torch.Tensor | None,
    w: torch.Tensor, eps: float, m: int, sf_layout: int = SF_R128C4, pdl: bool = True,
) -> None:
    torch.ops.q36_ops.comm_ar_pushed_add_rmsnorm_quant(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows,
        _u8(q), _u8(sf), y, residual, w, float(eps), m, sf_layout, pdl)

def ar_moe_combine_norm(
    ch: Channel, q: torch.Tensor | None, sf: torch.Tensor | None, y: torch.Tensor | None,
    residual: torch.Tensor | None, fc2: torch.Tensor, exp2perm: torch.Tensor, expw: torch.Tensor,
    shared: torch.Tensor | None, x: torch.Tensor, w_gate: torch.Tensor, w_norm: torch.Tensor,
    eps: float, m: int, top_k: int, sf_layout: int = SF_R128C4, pdl: bool = True,
) -> None:
    q, sf = _u8(q), _u8(sf)
    if ch.ctas > 0:
        torch.ops.q36_ops.comm_bulk_moe_combine_norm(
            ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows, ch.ctas,
            q, sf, y, residual, fc2, exp2perm, expw, shared, x, w_gate, w_norm,
            float(eps), m, top_k, sf_layout, pdl)
    else:
        torch.ops.q36_ops.comm_ar_moe_combine_norm(
            ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows,
            q, sf, y, residual, fc2, exp2perm, expw, shared, x, w_gate, w_norm,
            float(eps), m, top_k, sf_layout, pdl)

def mxskinny_push(
    ch: Channel, xq: torch.Tensor, xsf: torch.Tensor, wq: torch.Tensor, wsf: torch.Tensor,
    m: int, tactic: int, *, pdl: bool = True, sf_layout: int = SF_R128C4,
) -> None:
    torch.ops.q36_ops.comm_mxskinny_push(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows,
        _u8(xq), _u8(xsf), _u8(wq), _u8(wsf), m, tactic, pdl, sf_layout)

def router_route_norm_pushed(
    ch: Channel, x_out: torch.Tensor, residual: torch.Tensor, nw: torch.Tensor, eps: float,
    gate: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor, expw: torch.Tensor,
    exp2perm: torch.Tensor, perm2tok: torch.Tensor, cta_batch: torch.Tensor, cta_limit: torch.Tensor,
    total_padded: torch.Tensor, non_exiting: torch.Tensor, packed: torch.Tensor | None,
    hist: torch.Tensor | None, top_k: int, tile: int, fold: bool, pdl: bool = True,
) -> None:
    torch.ops.q36_ops.comm_router_route_norm_pushed(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows,
        x_out, residual, nw, float(eps), gate, _u8(xq), _u8(xsf), expw, exp2perm, perm2tok,
        cta_batch, cta_limit, total_padded, non_exiting, packed, hist, top_k, tile, fold, pdl)

def moe_fc2_push(
    ch: Channel, fp8: bool, g1: torch.Tensor, g1_sf: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor,
    exp2perm: torch.Tensor, expw: torch.Tensor, cta_batch: torch.Tensor, non_exiting: torch.Tensor,
    x: torch.Tensor, w_gate: torch.Tensor, residual: torch.Tensor, y: torch.Tensor | None,
    q: torch.Tensor | None, sf: torch.Tensor | None, w_norm: torch.Tensor, eps: float,
    t: int, top_k: int, max_tiles: int, act_sf_layout: int, out_sf_layout: int = SF_R128C4, pdl: bool = True,
) -> None:
    torch.ops.q36_ops.comm_moe_fc2_push(
        ch.peer, ch.counter, ch.rank, ch.world, ch.slot_bytes, ch.max_rows, fp8,
        _u8(g1), _u8(g1_sf), _u8(w2), _u8(w2_sf), exp2perm, expw, cta_batch, non_exiting,
        x, w_gate, residual, y, _u8(q), _u8(sf), w_norm, float(eps),
        t, top_k, max_tiles, act_sf_layout, out_sf_layout, pdl)
