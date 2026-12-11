# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_MAX_SETS = 256

def plan_for(model_state: Any) -> CopyBatchPlan | None:

    from vllm.q36 import flags_copy_batch as F

    if not F.COPY_BATCH.get():
        return None
    from vllm.q36 import load_ops

    load_ops(["copy-batch"])
    if not hasattr(torch.ops.q36_ops, "copy_batch"):
        logger.warning("VLLM_Q36_COPY_BATCH: q36_ops copy-batch library not built; stock copies")
        return None
    logger.info("q36 copy-batch: admission restores, copy-on-write and slot resets in one launch per step")
    plan = CopyBatchPlan(model_state)
    import os

    if os.environ.get("Q36CB_DEBUG_CHECK"):
        orig = model_state.preprocess_state

        def checked(input_batch, *a, **k):
            exp = dict(plan._expect)
            plan._expect.clear()
            out = orig(input_batch, *a, **k)
            if exp:
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                with gpu_sync_allowed():
                    dev_col = model_state._mamba_state_idx_gpu.cpu().tolist()
                    src = model_state._mamba_src_col_gpu.cpu().tolist()
                    nc = None
                for r, (want, want_src, info) in exp.items():
                    if (want is not None and dev_col[r] != want) or src[r] != want_src:
                        logger.warning("q36 copy-batch CHECK: slot %d device col %d src %d, plan col %s src %d (%s)",
                                       r, dev_col[r], src[r], want, want_src, info)
                plan.stats["checked"] = plan.stats.get("checked", 0) + len(exp)
            return out

        model_state.preprocess_state = checked
        import atexit

        atexit.register(lambda: logger.warning("q36 copy-batch CHECK stats: %s", plan.stats))
    return plan

class CopyBatchPlan:
    def __init__(self, model_state: Any) -> None:
        self.ms = model_state
        self.admits: list[tuple[int, str, int, tuple]] = []
        self._meta: tuple | None = None
        self._meta_ok = True
        self._cow: dict[tuple, tuple] = {}
        self.stats = {"steps": 0, "admits": 0, "restored": 0, "cow": 0, "launch_regions": 0, "fallback_cow": 0}
        self._expect: dict[int, tuple] = {}
        self._slot_info: tuple | None = None
        self._empty_regions = torch.empty((0, 3), dtype=torch.int64)
        self._empty_sets = torch.empty((0, 2), dtype=torch.int64)
        import os

        self._check = bool(os.environ.get("Q36CB_DEBUG_CHECK"))
        self._parts = set(os.environ.get("Q36CB_DEBUG_PARTS", "sets,cow,restore").split(","))

    def admit(self, req_index: int, new_req_data: Any) -> bool:

        ms = self.ms
        if getattr(ms, "_use_replayssm_trackers", False) or getattr(ms, "recoverssm", None) is not None:
            return False
        self.admits.append(
            (req_index, new_req_data.req_id, int(new_req_data.num_computed_tokens), new_req_data.block_ids)
        )
        if self._check:
            seen = self.__dict__.setdefault("_seen", set())
            if new_req_data.req_id in seen:
                self.stats["resumed"] = self.stats.get("resumed", 0) + 1
                if new_req_data.num_computed_tokens > 0:
                    self.stats["resumed_hit"] = self.stats.get("resumed_hit", 0) + 1
            seen.add(new_req_data.req_id)
        return True

    def _slots(self) -> tuple:

        if self._slot_info is None:
            ms = self.ms
            acc = ms.num_accepted_tokens_gpu
            gdn = getattr(ms, "_q36_gdn", None)
            cnt = gdn.counters if gdn is not None else None
            rows = [cnt.data_ptr() + k * cnt.stride(0) * 4 for k in range(cnt.shape[0])] if cnt is not None else []
            pc = bool(getattr(ms, "prefix_caching", False))
            sidx = ms._mamba_state_idx_gpu if pc else None
            ctx = getattr(ms, "_mamba_ctx", None) if pc else None
            info = (acc.data_ptr(), acc.stride(0) * 4, rows, cnt.stride(1) * 4 if cnt is not None else 0,
                    sidx.data_ptr() if pc else 0, sidx.stride(0) * 4 if pc else 0,
                    ms.cache_config.mamba_block_size if pc else 0, ctx)
            if ctx is None or not ctx.is_initialized:
                return info
            self._slot_info = info
        return self._slot_info

    def flush(self, runner: Any, scheduler_output: Any) -> bool:

        copies = scheduler_output.kv_cache_block_copies
        admits = self.admits
        if self._check:
            md = getattr(scheduler_output, "kv_connector_metadata", None)
            nl = len(getattr(md, "load_gpu_blocks", None) or [])
            if nl:
                self.stats["host_load_blocks"] = self.stats.get("host_load_blocks", 0) + nl
        if not admits and not copies:
            return False
        acc_p, acc_s, cnt_rows, cnt_s, sidx_p, sidx_s, bc, ctx = self._slots()
        pc = sidx_p != 0
        meta = self._metadata(ctx) if pc and ctx is not None and ctx.is_initialized else None
        restore_on = meta is not None and "restore" in self._parts
        nsched = scheduler_output.num_scheduled_tokens

        cow_src = {int(d): int(s) for s, d in copies} if copies else {}
        sets: list[int] = []
        regions: list[np.ndarray] = []
        restored = 0
        check = self._check
        for r, req_id, nc, block_ids in admits:
            sets += (acc_p + r * acc_s, 1)
            for base in cnt_rows:
                sets += (base + r * cnt_s, 0)
            if not pc:
                continue
            col = (nc - 1) // bc
            n = nsched.get(req_id)
            dst_col = None
            if n is not None and ctx is not None:
                bp = ctx.block_size
                dst_col = (nc + n + bp - 1) // bp - 1
                if restore_on and col >= 0 and dst_col != col:
                    reg = self._restore_regions(meta, block_ids, col, dst_col, cow_src)
                    if reg is not None:
                        regions.append(reg)
                        col = dst_col
                        restored += 1
            sets += (sidx_p + r * sidx_s, col)
            if check:
                self._expect[r] = (dst_col, col, f"nc {nc} sched {n} hit col {(nc - 1) // bc}")
        cow_done = False
        st = self.stats
        if copies and "cow" in self._parts:
            reg = self._cow_regions(runner, copies)
            if reg is not None:
                regions.append(reg)
                cow_done = True
                st["cow"] += 1
            else:
                st["fallback_cow"] += 1
        st["steps"] += 1
        st["admits"] += len(admits)
        st["restored"] += restored
        admits.clear()
        if regions:
            reg_np = regions[0] if len(regions) == 1 else np.concatenate(regions, axis=0)
            reg_t = torch.from_numpy(np.ascontiguousarray(reg_np, dtype=np.int64))
            st["launch_regions"] += reg_t.shape[0]
        else:
            reg_t = self._empty_regions
        anchor = self.ms.num_accepted_tokens_gpu
        if not sets:
            torch.ops.q36_ops.copy_batch(reg_t, self._empty_sets, anchor)
            return cow_done
        set_t = torch.from_numpy(np.array(sets, dtype=np.int64).reshape(-1, 2))
        for i in range(0, set_t.shape[0], _MAX_SETS):
            torch.ops.q36_ops.copy_batch(reg_t if i == 0 else self._empty_regions, set_t[i : i + _MAX_SETS], anchor)
        return cow_done

    def _metadata(self, ctx: Any) -> tuple | None:

        if self._meta is not None or not self._meta_ok:
            return self._meta
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        from vllm.v1.worker.mamba_utils import is_conv_state_dim_first

        with gpu_sync_allowed():
            base = ctx.state_base_addrs.cpu().numpy().astype(np.int64)
            stride = ctx.state_block_strides.cpu().numpy().astype(np.int64)
            elem = ctx.state_elem_sizes.cpu().numpy().astype(np.int64)
            inner = ctx.state_inner_sizes.cpu().numpy().astype(np.int64)
            convw = ctx.state_conv_widths.cpu().numpy().astype(np.int64)
            grp = ctx.state_group_indices.cpu().numpy().astype(np.int64)
            rows = ctx.state_dim_row_count.cpu().numpy().astype(np.int64)
            rstride = ctx.state_dim_row_stride.cpu().numpy().astype(np.int64)
        nbytes = np.empty_like(base)
        ds = is_conv_state_dim_first()
        for s in range(base.shape[0]):
            if convw[s] > 0:
                if ds:

                    if rstride[s] != convw[s] * elem[s]:
                        self._meta_ok = False
                        logger.warning("q36 copy-batch: strided dim-first conv state %d; restores stay in precopy", s)
                        return None
                    nbytes[s] = rows[s] * rstride[s]
                else:
                    nbytes[s] = convw[s] * inner[s] * elem[s]
            else:
                nbytes[s] = inner[s] * elem[s]
        if np.any((base | stride | nbytes) & 15):
            self._meta_ok = False
            logger.warning("q36 copy-batch: GDN states not 16-byte aligned; restores stay in precopy")
            return None
        self._meta = (base, stride, nbytes, grp, list(ctx.mamba_group_ids))
        return self._meta

    @staticmethod
    def _restore_regions(meta: tuple, block_ids: tuple, src_col: int, dst_col: int,
                         cow_src: dict[int, int]) -> np.ndarray | None:
        base, stride, nbytes, grp, gids = meta
        try:
            src_b = [block_ids[g][src_col] for g in gids]
            dst_b = [block_ids[g][dst_col] for g in gids]
        except IndexError:
            return None
        if cow_src:
            if any(b in cow_src for b in dst_b):
                return None
            src_b = [cow_src.get(b, b) for b in src_b]
        out = np.empty((base.shape[0], 3), dtype=np.int64)
        out[:, 0] = base + np.array(dst_b, dtype=np.int64)[grp] * stride
        out[:, 1] = base + np.array(src_b, dtype=np.int64)[grp] * stride
        out[:, 2] = nbytes
        return out

    def _cow_regions(self, runner: Any, copies: Any) -> np.ndarray | None:
        kv_caches = runner.kv_caches
        num_blocks = runner.kv_cache_config.num_blocks
        caches = list(kv_caches)
        key = (id(kv_caches), len(caches), num_blocks, tuple(c.data_ptr() for c in caches[:1]))
        hit = self._cow.get(key)
        if hit is None:
            from vllm.q36.mixed_graphs.blockcopy import _layout

            per_view, device = _layout(caches, num_blocks)
            side = self._side_pools(num_blocks)
            hit = self._cow[key] = (per_view, device, side)
        per_view, device, side = hit
        if device is None or device.type != "cuda" or side is False:
            return None
        ids = np.array(copies, dtype=np.int64).T
        if np.intersect1d(*ids).size:
            return None
        parts = []
        for base, bstride, offs, run_bytes in per_view:
            src = (base + ids[0][:, None] * bstride + offs[None, :]).ravel()
            dst = (base + ids[1][:, None] * bstride + offs[None, :]).ravel()
            parts.append(np.stack([dst, src, np.full(src.shape, run_bytes, dtype=np.int64)], axis=1))
        for v4_base, block_bytes in side:
            parts.append(np.stack([v4_base + ids[1] * block_bytes, v4_base + ids[0] * block_bytes,
                                   np.full(ids.shape[1], block_bytes, dtype=np.int64)], axis=1))
        if not parts:
            return None
        out = np.concatenate(parts, axis=0)
        if int(np.bitwise_or.reduce(out, axis=None)) & 15:
            return None
        return out

    @staticmethod
    def _side_pools(num_blocks: int) -> list[tuple[int, int]] | bool:

        try:
            from vllm.q36.attention_kv.model_hooks import _REGISTRY
        except Exception:  # noqa: BLE001
            return []
        out = []
        for hooks, attn in _REGISTRY:
            v4 = getattr(attn, "_q36_v4_cache", None)
            kv = getattr(attn, "kv_cache", None)
            if getattr(hooks, "k8v4", None) != "dual" or v4 is None or not isinstance(kv, torch.Tensor):
                continue
            kpb, rem = divmod(kv.shape[0], num_blocks)
            if rem or kpb == 0 or not v4.is_contiguous():
                return False
            page = v4.stride(0) * v4.element_size()
            out.append((int(v4.data_ptr()), kpb * page))
        return out
