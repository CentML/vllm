# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
PAGE_TOKENS = 128
QKV_DIM = 9216
OUT_DIM = 4096
FP8_PAGE_BYTES = NUM_KV_HEADS * PAGE_TOKENS * 2 * HEAD_DIM
K8_PAGE_BYTES = NUM_KV_HEADS * PAGE_TOKENS * HEAD_DIM
KV4_HEAD_BYTES = 36864
KV4_PAGE_BYTES = NUM_KV_HEADS * KV4_HEAD_BYTES
V4PT_HEAD_BYTES = 16896
V4PT_PAGE_BYTES = NUM_KV_HEADS * V4PT_HEAD_BYTES
SOFTMAX_SCALE = 0.0625
MAX_SEQS = 1024
DL_MAX_Q_LEN = 8
DIE_MAX_SMS = 256

SCRATCH_OFFSET = 4 << 20
_DL_SLOT_FLOATS = (DL_MAX_Q_LEN * 8) * HEAD_DIM + 2 * (DL_MAX_Q_LEN * 8)
_KV4_PART_FLOATS = 8 * HEAD_DIM + 2 * 8
_KV4_UNIT_INFO_BYTES = 2 * MAX_SEQS * 2 * 4

KV_FP8, KV_NVFP4, KV_K8V4_SINGLE = 0, 1, 2
SF_LINEAR, SF_8X4, SF_128X4 = 0, 1, 2

def dl_workspace_bytes(max_seqs: int, sms: int, chunks_per_sm: int = 1) -> int:
    max_seqs = max(1, min(max_seqs, MAX_SEQS))
    return SCRATCH_OFFSET + (chunks_per_sm * sms + 4 * max_seqs) * _DL_SLOT_FLOATS * 4

def kv4_workspace_bytes(sms: int) -> int:
    return SCRATCH_OFFSET + 2 * sms * _KV4_PART_FLOATS * 4 + _KV4_UNIT_INFO_BYTES

def workspace_bytes(max_seqs: int, sms: int, chunks_per_sm: int = 1) -> int:
    return max(dl_workspace_bytes(max_seqs, sms, chunks_per_sm), kv4_workspace_bytes(sms))

@functools.cache
def ensure() -> None:
    load_ops(["attention-kv"], required=True)
    lib = "q36_ops::"

    @torch.library.register_fake(lib + "attn_prep")
    def _prep(qkv, q_w, k_w, positions, slot_mapping, kv_cache, q_out, num_tokens, kv_format, page_bytes, v4_cache,
              v4_page_bytes, img, img_slots, tpb4_min, pdl):
        return None

    @torch.library.register_fake(lib + "attn_image_k8v4")
    def _img(img, img_pt, k_cache, v4_cache, page_table, kv_lens, cu, first_seq, num_seqs, max_pages, k_page_bytes,
             v4_page_bytes, pdl):
        return None

    @torch.library.register_fake(lib + "attn_k8v4_image_meta")
    def _img_meta(img_pt, img_slots, kv_lens, cu_q, first_seq, num_seqs, cap_pages, pdl):
        return None

    @torch.library.register_fake(lib + "attn_gate")
    def _gate(out, qkv, num_tokens, pdl):
        return None

    @torch.library.register_fake(lib + "attn_gate_quant")
    def _gq(attn_out, qkv, q, sf, m, sf_layout, pdl):
        return None

    @torch.library.register_fake(lib + "attn_decode_dl")
    def _dl(out, q, kv_cache, v4, page_table, kv_lens, cu_q, sm_die, workspace, num_seqs, max_q_len, die_split,
            stripe, chunks_per_sm, steal, softmax_scale, k_only, v4_page_bytes, pdl,
            const_stripe=False):
        return None

    @torch.library.register_fake(lib + "attn_decode_kv4")
    def _kv4(out, q, kv_cache, page_bytes, page_table, kv_lens, rows, num_seqs, workspace, pdl, late_meta=False):
        return None

def prep(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    q_out: torch.Tensor,
    num_tokens: int,
    *,
    kv_format: int = KV_FP8,
    page_bytes: int = FP8_PAGE_BYTES,
    v4_cache: torch.Tensor | None = None,
    v4_page_bytes: int = 0,
    img: torch.Tensor | None = None,
    img_slots: torch.Tensor | None = None,
    tpb4_min: int = 512,
    pdl: bool = False,
) -> None:

    ensure()
    torch.ops.q36_ops.attn_prep(qkv, q_w, k_w, positions, slot_mapping, kv_cache, q_out, num_tokens, kv_format,
                                page_bytes, v4_cache, v4_page_bytes, img, img_slots, tpb4_min, pdl)

def decode_dl(
    out: torch.Tensor,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    cu_q: torch.Tensor,
    workspace: torch.Tensor,
    num_seqs: int,
    max_q_len: int,
    *,
    v4: torch.Tensor | None = None,
    sm_die: torch.Tensor | None = None,
    die_split: int = 0,
    stripe: int = 1,
    chunks_per_sm: int = 1,
    steal: bool = False,
    softmax_scale: float = SOFTMAX_SCALE,
    k_only: bool = False,
    v4_page_bytes: int = 0,
    pdl: bool = False,
    const_stripe: bool = False,
) -> None:

    ensure()
    torch.ops.q36_ops.attn_decode_dl(out, q, kv_cache, v4, page_table, kv_lens, cu_q, sm_die, workspace, num_seqs,
                                     max_q_len, die_split, stripe, chunks_per_sm, steal, softmax_scale, k_only,
                                     v4_page_bytes, pdl, const_stripe)

def decode_kv4(
    out: torch.Tensor,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    rows: torch.Tensor,
    num_seqs: int,
    workspace: torch.Tensor,
    *,
    page_bytes: int = FP8_PAGE_BYTES,
    pdl: bool = False,
    late_meta: bool = False,
) -> None:

    ensure()
    torch.ops.q36_ops.attn_decode_kv4(out, q, kv_cache, page_bytes, page_table, kv_lens, rows, num_seqs, workspace,
                                      pdl, late_meta)

def gate_quant(attn_out: torch.Tensor, qkv: torch.Tensor, q: torch.Tensor, sf: torch.Tensor, m: int,
               sf_layout: int = SF_128X4, pdl: bool = False) -> None:

    ensure()
    torch.ops.q36_ops.attn_gate_quant(attn_out, qkv, q, sf, m, sf_layout, pdl)

def gate(out: torch.Tensor, qkv: torch.Tensor, num_tokens: int, pdl: bool = False) -> None:

    ensure()
    torch.ops.q36_ops.attn_gate(out, qkv, num_tokens, pdl)

def image_k8v4(img, img_pt, k_cache, v4_cache, page_table, kv_lens, cu_q, first_seq, num_seqs, max_pages,
               k_page_bytes=0, v4_page_bytes=0, pdl=False):

    ensure()
    torch.ops.q36_ops.attn_image_k8v4(img, img_pt, k_cache, v4_cache, page_table, kv_lens, cu_q, first_seq, num_seqs,
                                      max_pages, k_page_bytes, v4_page_bytes, pdl)

def k8v4_image_meta(img_pt, img_slots, kv_lens, cu_q, first_seq, num_seqs, cap_pages, pdl=False):

    ensure()
    torch.ops.q36_ops.attn_k8v4_image_meta(img_pt, img_slots, kv_lens, cu_q, first_seq, num_seqs, cap_pages, pdl)

def locality_domains(device: torch.device | int | None = None) -> int:
    ensure()
    return int(torch.ops.q36_ops.attn_locality_domains(torch.empty(0, device=_dev(device))))

def localized_granularity(device: torch.device | int | None = None) -> int:
    ensure()
    return int(torch.ops.q36_ops.attn_localized_granularity(torch.empty(0, device=_dev(device))))

def alloc_localized(sizes: list[int], domains: list[int], device: torch.device | int | None = None) -> torch.Tensor:

    ensure()
    return torch.ops.q36_ops.attn_alloc_localized(torch.empty(0, device=_dev(device)), sizes, domains)

def locality_domain_of(t: torch.Tensor) -> int:
    ensure()
    return int(torch.ops.q36_ops.attn_locality_domain_of(t))

@functools.cache
def probe_dies(device_index: int) -> tuple[torch.Tensor, tuple[int, int], float] | None:

    dev = torch.device("cuda", device_index)
    if locality_domains(dev) != 2:
        return None
    g = localized_granularity(dev)
    per_die = -(-(64 << 20) // g) * g
    pool = alloc_localized([per_die, per_die], [0, 1], dev)
    sm_die = torch.empty(DIE_MAX_SMS, dtype=torch.uint8, device=dev)
    lat = torch.empty(DIE_MAX_SMS, 2, dtype=torch.float32, device=dev)
    torch.ops.q36_ops.attn_die_probe(sm_die, lat, pool, per_die)
    torch.cuda.synchronize(dev)
    host, lat_h = sm_die.cpu(), lat.cpu()
    valid = host <= 1
    counts = (int((host[valid] == 0).sum()), int((host[valid] == 1).sum()))
    near = lat_h[valid].min(-1).values.clamp_min(1.0)
    far = lat_h[valid].max(-1).values
    ratio = float((far / near).min()) if valid.any() else 0.0
    del pool
    return sm_die, counts, ratio

def _dev(device) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    return torch.device(device)
