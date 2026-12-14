# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

DRAFT_TOP_K = 32

def unsupported_param(params) -> str | None:

    for name, used in (
        ("frequency_penalty", params.frequency_penalty != 0.0),
        ("min_p", params.min_p != 0.0),
        ("min_tokens", (params.min_tokens or 0) > 0),
        ("logprobs", params.logprobs is not None),
        ("logprob_token_ids", bool(getattr(params, "logprob_token_ids", None))),
        ("logit_bias", bool(params.logit_bias)),
        ("allowed_token_ids", bool(params.allowed_token_ids)),
        ("bad_words", bool(getattr(params, "_bad_words_token_ids", None) or params.bad_words)),
        ("thinking_token_budget", getattr(params, "thinking_token_budget", None) is not None),
    ):
        if used:
            return name
    return None

class Q36SamplerState:

    MIRRORS = {
        "temperature": torch.float32,
        "top_k": torch.int32,
        "top_p": torch.float32,
        "presence": torch.float32,
        "repetition": torch.float32,
        "seeds": torch.int64,
        "prefill_len": torch.int32,
    }

    def __init__(
        self, max_num_reqs: int, vocab_size: int, num_steps: int, device: torch.device, greedy_drafts: bool = False
    ):
        self.greedy_drafts = greedy_drafts
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.num_steps = num_steps
        self.device = device
        words = cdiv(vocab_size, 32)
        self.output_bits = torch.zeros(max_num_reqs, words, dtype=torch.int32, device=device)
        self.law = (
            torch.zeros(max_num_reqs, num_steps, dtype=torch.int32, device=device),
            torch.full((max_num_reqs, num_steps, DRAFT_TOP_K), -1, dtype=torch.int32, device=device),
            torch.full((max_num_reqs, num_steps, DRAFT_TOP_K), float("-inf"), dtype=torch.float32, device=device),
            torch.zeros(max_num_reqs, num_steps, dtype=torch.float32, device=device),
        )
        self.dev = {k: torch.zeros(max_num_reqs, dtype=dt, device=device) for k, dt in self.MIRRORS.items()}
        self.dev["top_k"].fill_(vocab_size)
        self.dev["top_p"].fill_(1.0)
        self.dev["repetition"].fill_(1.0)
        self.eligible_np = np.zeros(max_num_reqs, dtype=bool)
        self.eligible = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)

        self.draft_top_k_np = np.zeros(max_num_reqs, dtype=np.int32)
        self.draft_top_k = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self._added: list[int] = []
        self._rebuild: list[int] = []
        self.unsupported_counts: dict[str, int] = {}

    def add_request(self, req_idx: int, params, top_k: int, uses_penalty: bool) -> None:
        reason = unsupported_param(params)
        ok = reason is None
        if reason is not None:
            self.unsupported_counts[reason] = self.unsupported_counts.get(reason, 0) + 1
        self.eligible_np[req_idx] = ok
        self.draft_top_k_np[req_idx] = top_k if ok and not self.greedy_drafts else 0
        self._added.append(req_idx)
        if uses_penalty:
            self._rebuild.append(req_idx)

    def apply_staged_writes(self, sources: dict[str, torch.Tensor], output_bin_counts: torch.Tensor) -> None:

        if _r6f_staged() and (self._added or self._rebuild):
            if _r6f_ring(self).apply(self, sources, output_bin_counts):
                return
        if self._added:
            rows = np.unique(np.asarray(self._added, dtype=np.int64))
            self._added.clear()
            idx = torch.from_numpy(rows).pin_memory().to(self.device, non_blocking=True)
            el = torch.from_numpy(self.eligible_np[rows]).pin_memory().to(self.device, non_blocking=True)
            dk = torch.from_numpy(self.draft_top_k_np[rows]).pin_memory().to(self.device, non_blocking=True)
            self.eligible.index_copy_(0, idx, el)
            self.draft_top_k.index_copy_(0, idx, dk)
            sync_rows(idx, [(sources[k], self.dev[k]) for k in self.MIRRORS])
        if self._rebuild:
            idx = torch.tensor(self._rebuild, dtype=torch.int64).pin_memory().to(self.device, non_blocking=True)
            self._rebuild.clear()
            pack_output_bits(output_bin_counts, idx, self.output_bits)

_R6F: dict = {}

def _r6f_staged() -> bool:
    v = _R6F.get("on")
    if v is None:
        from vllm.q36.flags_r6f_prefill2 import R6F_PREFILL2_MTPS_STAGED

        v = _R6F["on"] = bool(R6F_PREFILL2_MTPS_STAGED)
    return v

def _r6f_ring(state: Q36SamplerState) -> _StagedRing:
    r = getattr(state, "_r6f_staged_ring", None)
    if r is None:
        r = state._r6f_staged_ring = _StagedRing(state.device)
    return r

def _a64(n: int) -> int:
    return (n + 63) & ~63

class _StagedRing:

    RING = 4
    CAP = 1 << 16

    def __init__(self, device: torch.device) -> None:
        self.host = [torch.empty(self.CAP, dtype=torch.uint8, pin_memory=True) for _ in range(self.RING)]
        self.host_np = [t.numpy() for t in self.host]
        self.dev = [torch.empty(self.CAP, dtype=torch.uint8, device=device) for _ in range(self.RING)]
        self.copied = [torch.cuda.Event() for _ in range(self.RING)]
        self.used = [False] * self.RING
        self.slot = 0
        self.stats = {"staged": 0, "stock": 0}
        self.fl: dict = {}

    def _launcher(self, name: str):
        fl = self.fl.get(name)
        if fl is None:
            from vllm.q36.mixed_step.r6_triton import FastLaunch

            fl = self.fl[name] = FastLaunch(_sync_rows_kernel if name == "sync" else _pack_bits_kernel)
        return fl

    def apply(self, st: Q36SamplerState, sources: dict[str, torch.Tensor], output_bin_counts: torch.Tensor) -> bool:

        added, rebuild = st._added, st._rebuild
        if added:
            a = np.asarray(added, dtype=np.int64)
            rows = a if a.shape[0] == 1 else np.unique(a)
        else:
            rows = None
        n = 0 if rows is None else int(rows.shape[0])
        m = len(rebuild)
        o_rb = _a64(8 * n)
        o_dk = o_rb + _a64(8 * m)
        o_el = o_dk + _a64(4 * n)
        nbytes = o_el + n
        if nbytes > self.CAP:
            self.stats["stock"] += 1
            from vllm.q36.mixed_step.r6f_log import once

            once("mtps_stock", "mtps_staged: stock path (%d bytes > the ring slot's %d)", nbytes, self.CAP)
            return False
        s = self.slot
        self.slot = (s + 1) % self.RING
        if self.used[s]:
            self.copied[s].synchronize()
        h = self.host_np[s]
        if n:
            h[: 8 * n].view(np.int64)[:] = rows
            h[o_dk : o_dk + 4 * n].view(np.int32)[:] = st.draft_top_k_np[rows]
            h[o_el : o_el + n].view(np.bool_)[:] = st.eligible_np[rows]
        if m:
            h[o_rb : o_rb + 8 * m].view(np.int64)[:] = np.asarray(rebuild, dtype=np.int64)
        d = self.dev[s]
        d[:nbytes].copy_(self.host[s][:nbytes], non_blocking=True)
        self.copied[s].record()
        self.used[s] = True
        added.clear()
        rebuild.clear()
        dev_index = d.device.index
        if n:
            idx = d[: 8 * n].view(torch.int64)
            st.eligible.index_copy_(0, idx, d[o_el : o_el + n].view(torch.bool))
            st.draft_top_k.index_copy_(0, idx, d[o_dk : o_dk + 4 * n].view(torch.int32))
            pairs = [(sources[k], st.dev[k]) for k in st.MIRRORS]
            for src, dst in pairs:
                assert src.dtype == dst.dtype and src.shape[0] >= dst.shape[0], (src.dtype, dst.dtype, src.shape,
                                                                                  dst.shape)
            kw = {"idx_ptr": idx, "n": n, "BLOCK": 128}
            for i, (src, dst) in enumerate(pairs):
                kw[f"s{i}"] = src
                kw[f"d{i}"] = dst
            self._launcher("sync").launch((triton.cdiv(n, 128),), dev_index, {}, **kw)
        if m:
            idx_rb = d[o_rb : o_rb + 8 * m].view(torch.int64)
            bits = st.output_bits
            vocab = output_bin_counts.shape[1]
            words = bits.shape[1]
            self._launcher("pack").launch(
                (m, triton.cdiv(words, 64)), dev_index, {}, counts_ptr=output_bin_counts,
                counts_stride=output_bin_counts.stride(0), bits_ptr=bits, bits_stride=bits.stride(0), idx_ptr=idx_rb,
                vocab_size=vocab, num_words=words, WORDS=64,
            )
        if not self.stats["staged"]:
            from vllm.q36.mixed_step.r6f_log import once

            once("mtps", "mtps_staged: admission staged writes in one H2D (first step: %d rows, %d rebuild)", n, m)
        self.stats["staged"] += 1
        return True

@triton.jit
def _copy_rows(src_ptr, dst_ptr, r, m):
    tl.store(dst_ptr + r, tl.load(src_ptr + r, mask=m), mask=m)

@triton.jit
def _sync_rows_kernel(idx_ptr, n, s0, d0, s1, d1, s2, d2, s3, d3, s4, d4, s5, d5, s6, d6, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    r = tl.load(idx_ptr + i, mask=m, other=0)
    _copy_rows(s0, d0, r, m)
    _copy_rows(s1, d1, r, m)
    _copy_rows(s2, d2, r, m)
    _copy_rows(s3, d3, r, m)
    _copy_rows(s4, d4, r, m)
    _copy_rows(s5, d5, r, m)
    _copy_rows(s6, d6, r, m)

def sync_rows(idx: torch.Tensor, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:

    assert len(pairs) == 7
    for src, dst in pairs:
        assert src.dtype == dst.dtype and src.shape[0] >= dst.shape[0], (src.dtype, dst.dtype, src.shape, dst.shape)
    n = idx.shape[0]
    BLOCK = 128
    flat = [t for pair in pairs for t in pair]
    _sync_rows_kernel[(triton.cdiv(n, BLOCK),)](idx, n, *flat, BLOCK=BLOCK)

@triton.jit
def _pack_bits_kernel(
    counts_ptr,
    counts_stride,
    bits_ptr,
    bits_stride,
    idx_ptr,
    vocab_size,
    num_words,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(idx_ptr + row)
    w = tl.program_id(1) * WORDS + tl.arange(0, WORDS)
    tok = w[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(counts_ptr + req * counts_stride + tok, mask=tok < vocab_size, other=0)
    bit = (c > 0).to(tl.uint32) << tl.arange(0, 32)[None, :].to(tl.uint32)
    word = tl.sum(bit, axis=1)
    tl.store(bits_ptr + req * bits_stride + w, word.to(tl.int32, bitcast=True), mask=w < num_words)

def pack_output_bits(counts: torch.Tensor, idx: torch.Tensor, bits: torch.Tensor) -> None:

    n = idx.shape[0]
    if n == 0:
        return
    vocab = counts.shape[1]
    words = bits.shape[1]
    WORDS = 64
    _pack_bits_kernel[(n, triton.cdiv(words, WORDS))](
        counts, counts.stride(0), bits, bits.stride(0), idx, vocab, words, WORDS=WORDS
    )
