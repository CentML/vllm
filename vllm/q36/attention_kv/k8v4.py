# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch

from vllm.q36 import flags_attention_kv as F

logger = logging.getLogger(__name__)

PAGE_TOKENS = 128
NUM_KV_HEADS = 2
HEAD_DIM = 256
K8_PAGE_BYTES = NUM_KV_HEADS * PAGE_TOKENS * HEAD_DIM
V4_HEAD_BYTES = 16896
V4_PAGE_BYTES = NUM_KV_HEADS * V4_HEAD_BYTES
PAGE_BYTES = K8_PAGE_BYTES + V4_PAGE_BYTES
CONTENT_BYTES = PAGE_BYTES // (NUM_KV_HEADS * PAGE_TOKENS)
FP8_PAGE_BYTES = NUM_KV_HEADS * PAGE_TOKENS * 2 * HEAD_DIM
Q36_SCRATCH_PAGES = 8192
MAX_PREFILL_ROWS = 1024

def single() -> bool:
    return F.K8V4.get() == "single"

def scratch_budget_pages() -> int:

    v = int(F.K8V4_SCRATCH_PAGES.get())
    return Q36_SCRATCH_PAGES if v <= 0 else v

def scratch_alloc_pages(max_model_len: int) -> int:

    return scratch_budget_pages() + math.ceil(max_model_len / PAGE_TOKENS) + 1

def _geometry_ok(num_kv_heads: int, head_size: int | None) -> bool:
    return num_kv_heads == NUM_KV_HEADS and head_size in (None, HEAD_DIM)

def customize_spec(spec: Any) -> Any:

    from dataclasses import replace

    from vllm.v1.kv_cache_interface import KVQuantMode

    if not single() or spec.state_content_bytes is not None or spec.num_head_slots is not None:
        return spec
    if not (_geometry_ok(spec.num_kv_heads, spec.head_size) and spec.head_size_v == HEAD_DIM):
        return spec

    if spec.kv_quant_mode != KVQuantMode.FP8_PER_TENSOR or getattr(spec.dtype, "itemsize", None) != 1:
        return spec
    return replace(spec, state_content_bytes=CONTENT_BYTES)

def kernel_block_sizes(num_kv_heads: int, head_size: int | None, sizes: list) -> list:

    if single() and _geometry_ok(num_kv_heads, head_size) and PAGE_TOKENS in sizes:
        return [PAGE_TOKENS]
    return sizes

def check_layer_view(kv: torch.Tensor) -> None:

    ok = (
        kv.dim() == 4
        and tuple(kv.shape[1:]) == (NUM_KV_HEADS, PAGE_TOKENS, CONTENT_BYTES)
        and kv.element_size() == 1
        and kv.stride(3) == 1
        and kv.stride(2) == CONTENT_BYTES
        and kv.stride(1) == PAGE_TOKENS * CONTENT_BYTES
        and kv.stride(0) >= PAGE_BYTES
        and kv.stride(0) % 128 == 0
        and kv.data_ptr() % 128 == 0
    )
    if not ok:
        raise RuntimeError(f"q36 K8V4 single store: unexpected KV cache view {tuple(kv.shape)} {kv.stride()} "
                           f"{kv.dtype}; need [pages, 2, 128, {CONTENT_BYTES}] bytes, pages >= {PAGE_BYTES} B, "
                           "128-B aligned (LBHNC layout)")

def pool_views(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:

    u8 = kv.view(torch.uint8)
    pages, pb = u8.shape[0], u8.stride(0)
    off = u8.storage_offset()
    k = u8.as_strided((pages, NUM_KV_HEADS, PAGE_TOKENS, HEAD_DIM), (pb, PAGE_TOKENS * HEAD_DIM, HEAD_DIM, 1), off)
    v4 = u8.as_strided((pages, V4_PAGE_BYTES), (pb, 1), off + K8_PAGE_BYTES)
    return k, v4, pb

@dataclass
class State:
    scratch: torch.Tensor
    img_slots: torch.Tensor
    img_pt_flat: torch.Tensor
    budget_pages: int = Q36_SCRATCH_PAGES

    dirty: bool = False

    @property
    def cap_pages(self) -> int:
        return self.scratch.shape[0]

    def kv_view(self) -> torch.Tensor:
        return self.scratch.view(torch.float8_e4m3fn)

    def page_table(self, like: torch.Tensor) -> torch.Tensor:

        width = like.stride(0)
        rows = MAX_PREFILL_ROWS + 1
        if rows * width > self.img_pt_flat.numel():
            raise RuntimeError(f"q36 K8V4 single: block table rows of {width} entries exceed the image page table's "
                               f"{self.img_pt_flat.numel() // rows}")
        return self.img_pt_flat[: rows * width].view(rows, width)

_STATE: dict[int, State] = {}

def _limits(vllm_config: Any) -> tuple[int, int]:

    max_len, max_tokens = 262144, 65536
    if vllm_config is not None:
        mc, sc = vllm_config.model_config, vllm_config.scheduler_config
        if mc is not None:
            max_len = int(mc.max_model_len)
        if sc is not None:
            k = int(getattr(vllm_config, "num_speculative_tokens", 0) or 0)
            max_tokens = int(sc.max_num_batched_tokens) + int(sc.max_num_seqs) * (k + 1) + 1024
    return max_len, max_tokens

def allocate(device: torch.device, vllm_config: Any = None) -> int:

    device = torch.device(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _STATE:
        return 0
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    max_len, max_tokens = _limits(vllm_config)
    pages = scratch_alloc_pages(max_len)
    dev = torch.device("cuda", idx)

    scratch = torch.zeros((pages, NUM_KV_HEADS, PAGE_TOKENS, 2 * HEAD_DIM), dtype=torch.uint8, device=dev)
    slots = torch.full((max_tokens,), -1, dtype=torch.int64, device=dev)

    max_width = max(4096, math.ceil(max_len / PAGE_TOKENS) + 256)
    pt = torch.zeros(((MAX_PREFILL_ROWS + 1) * max_width,), dtype=torch.int32, device=dev)
    _STATE[idx] = State(scratch=scratch, img_slots=slots, img_pt_flat=pt, budget_pages=scratch_budget_pages())
    n = scratch.numel() + slots.numel() * 8 + pt.numel() * 4
    logger.info("q36 K8V4 single store: prefill image scratch %d pages (%d budget + one %d-token sequence), %.2f GiB; "
                "image slots for %d tokens", pages, scratch_budget_pages(), max_len, n / (1 << 30),
                max_tokens)
    return n

def state(device: torch.device | None = None) -> State:
    idx = torch.cuda.current_device() if device is None or device.index is None else device.index
    st = _STATE.get(idx)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("q36 K8V4 single: image scratch first needed under CUDA-graph capture")
        allocate(torch.device("cuda", idx))
        st = _STATE[idx]
    return st

@dataclass
class StepImage:

    pt: torch.Tensor
    first: int
    num: int
    max_pages: int
    total_pages: int

def build_step(cm: Any, num_decodes: int, num_reqs: int) -> StepImage | None:

    from vllm.q36.attention_kv import ops

    n_pre = num_reqs - num_decodes
    if n_pre <= 0:
        st = _STATE.get(cm.block_table_tensor.device.index)
        if st is not None and st.dirty and not torch.cuda.is_current_stream_capturing():
            st.img_slots.fill_(-1)
            st.dirty = False
        return None
    if n_pre > MAX_PREFILL_ROWS:
        raise RuntimeError(f"q36 K8V4 single: {n_pre} prefill rows in a step (at most {MAX_PREFILL_ROWS})")
    bt = cm.block_table_tensor
    st = state(bt.device)
    ub = cm.seq_lens_cpu_upper_bound
    if ub is None:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        with gpu_sync_allowed():
            ub = cm.seq_lens[:num_reqs].cpu()
    pages = [(int(x) + PAGE_TOKENS - 1) // PAGE_TOKENS for x in ub[num_decodes:num_reqs].tolist()]
    total = sum(pages)
    if total > st.cap_pages:
        raise RuntimeError(f"q36 K8V4 single: the step's prefill images need {total} pages, the scratch has "
                           f"{st.cap_pages} (scheduler budget {st.budget_pages}): image accounting mismatch")
    pt = st.page_table(bt)
    if num_reqs > pt.shape[0]:
        raise RuntimeError(f"q36 K8V4 single: {num_reqs} rows, image page table has {pt.shape[0]}")
    ops.k8v4_image_meta(pt, st.img_slots, cm.seq_lens, cm.query_start_loc, num_decodes, num_reqs, st.cap_pages)
    st.dirty = True
    return StepImage(pt=pt, first=num_decodes, num=num_reqs, max_pages=max(pages), total_pages=total)

def prep_writes_image(md: Any) -> bool:

    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return False
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        cap = BreakableCUDAGraphCapture.current()
        if cap is not None and cap._capturing:
            return True
    except ImportError:  # pragma: no cover
        pass
    if torch.cuda.is_current_stream_capturing():
        return True
    return md is not None and int(getattr(md, "num_prefills", 0)) > 0

class ImageBudget:

    def __init__(self, threshold: int, budget_pages: int):
        self.threshold = int(threshold)
        self.budget = int(budget_pages)
        self.left = self.budget
        self.taken: dict[str, int] = {}
        self.deferrals = 0
        self.steps = 0

    @classmethod
    def from_config(cls, vllm_config: Any) -> ImageBudget | None:
        if not single():
            return None
        from vllm.v1.attention.backend import max_decode_query_len

        thr = max(1, int(max_decode_query_len(vllm_config)))
        b = cls(thr, scratch_budget_pages())
        logger.info("q36 K8V4 single store (scheduler): prefill image budget %d pages per step (rows of > %d tokens)",
                    b.budget, thr)
        return b

    def begin(self) -> None:
        self.left = self.budget
        self.taken.clear()
        self.steps += 1

    def pages(self, num_computed: int, num_new: int) -> int:
        if num_new <= self.threshold:
            return 0
        return (num_computed + num_new + PAGE_TOKENS - 1) // PAGE_TOKENS

    def take(self, req_id: str, num_computed: int, num_new: int) -> bool:
        p = self.pages(num_computed, num_new)
        if p == 0:
            return True
        if p > self.left and (self.taken or p <= self.budget):
            self.deferrals += 1
            if self.deferrals in (1, 10, 100, 1000) or self.deferrals % 10000 == 0:
                logger.info("q36 K8V4 single store (scheduler): %d prefill chunks deferred by the image budget "
                            "(%d steps)", self.deferrals, self.steps)
            return False
        self.left -= p
        self.taken[req_id] = self.taken.get(req_id, 0) + p
        return True

    def release(self, req_id: str) -> None:
        p = self.taken.pop(req_id, 0)
        self.left += p
