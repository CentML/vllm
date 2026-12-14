// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"

namespace {

struct In {
  const int32_t* p;
  int64_t s;
  __device__ int32_t operator[](int64_t i) const { return p[i * s]; }
};

__global__ void __launch_bounds__(256)
    stage_gdn_kernel(int32_t* cidx, int32_t* read_idx, int32_t* out_idx, int32_t* ck_rowblk, int64_t mp,
                     int32_t* ck_blocks, int64_t cap, int32_t* slots, int64_t md, bool* has_init, int32_t* rslots,
                     In pidx, const bool* phas, int64_t phas_s, In ck_si, const int32_t* ck_map, In src_slots,
                     In src_rslots, int nseq, int ns, int32_t null_block) {
  const int64_t n = max(max(mp, cap), md);
  for (int64_t i = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; i < n;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    if (i < mp) {
      if (i < nseq) {
        const int32_t b = pidx[i];
        const bool h = phas[i * phas_s];
        cidx[i] = b;
        read_idx[i] = h ? b : -1;
        out_idx[i] = b == null_block ? -1 : b;
        ck_rowblk[i] = ck_si.p != nullptr ? ck_si[i] : 0;
        if (has_init != nullptr) has_init[i] = h;
      } else {
        cidx[i] = null_block;
        read_idx[i] = -1;
        out_idx[i] = -1;
        ck_rowblk[i] = 0;
        if (has_init != nullptr) has_init[i] = false;
      }
    }
    if (i < cap) {
      const int32_t r = ck_map[i];
      ck_blocks[i] = (r >= 0 && r < nseq && ck_si.p != nullptr) ? ck_si[r] : -1;
    }
    if (i < md) {
      if (i < ns) {
        slots[i] = src_slots[i];
        if (rslots != nullptr) rslots[i] = src_rslots[i];
      }
    }
  }
}

In in_of(const std::optional<at::Tensor>& t, const char* name) {
  if (!t.has_value()) return In{nullptr, 0};
  TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kInt && t->dim() == 1, name, ": 1-D int32 CUDA");
  return In{t->data_ptr<int32_t>(), t->stride(0)};
}

int32_t* out_of(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(), name, ": contiguous int32 CUDA");
  return t.data_ptr<int32_t>();
}

void mixed_graph_stage_gdn(at::Tensor& cidx, at::Tensor& read_idx, at::Tensor& out_idx, at::Tensor& ck_rowblk,
                           at::Tensor& ck_blocks, at::Tensor& slots, const std::optional<at::Tensor>& has_init,
                           const std::optional<at::Tensor>& rslots, const std::optional<at::Tensor>& pidx,
                           const std::optional<at::Tensor>& phas, const std::optional<at::Tensor>& ck_si,
                           const at::Tensor& ck_map, const std::optional<at::Tensor>& src_slots,
                           const std::optional<at::Tensor>& src_rslots, int64_t nseq, int64_t ns,
                           int64_t null_block) {
  const int64_t mp = cidx.numel();
  TORCH_CHECK(read_idx.numel() == mp && out_idx.numel() == mp && ck_rowblk.numel() == mp,
              "mixed_graph_stage_gdn: per-row buffers differ in size");
  TORCH_CHECK(nseq >= 0 && nseq <= mp && ns >= 0 && ns <= slots.numel(), "mixed_graph_stage_gdn: counts");
  TORCH_CHECK(ck_map.is_cuda() && ck_map.scalar_type() == at::kInt && ck_map.is_contiguous() &&
                  ck_map.numel() == ck_blocks.numel(),
              "mixed_graph_stage_gdn: ck_map int32 [cap]");
  TORCH_CHECK(nseq == 0 || (pidx.has_value() && phas.has_value()), "mixed_graph_stage_gdn: prefill rows need pidx, phas");
  TORCH_CHECK(ns == 0 || src_slots.has_value(), "mixed_graph_stage_gdn: decode rows need src_slots");
  TORCH_CHECK(!rslots.has_value() || ns == 0 || src_rslots.has_value(), "mixed_graph_stage_gdn: rslots need a source");
  if (phas.has_value()) {
    TORCH_CHECK(phas->is_cuda() && phas->scalar_type() == at::kBool && phas->dim() == 1, "phas: 1-D bool CUDA");
    TORCH_CHECK(phas->numel() >= nseq, "phas: too short");
  }
  if (pidx.has_value()) TORCH_CHECK(pidx->numel() >= nseq, "pidx: too short");
  if (ck_si.has_value()) TORCH_CHECK(ck_si->numel() >= nseq, "ck_si: too short");
  if (has_init.has_value()) {
    TORCH_CHECK(has_init->is_cuda() && has_init->scalar_type() == at::kBool && has_init->is_contiguous() &&
                    has_init->numel() == mp,
                "has_init: contiguous bool [mp]");
  }
  if (rslots.has_value()) TORCH_CHECK(rslots->numel() == slots.numel(), "rslots: [md]");
  const at::cuda::OptionalCUDAGuard guard(cidx.device());
  const int64_t n = std::max(std::max(mp, ck_blocks.numel()), slots.numel());
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 64));
  stage_gdn_kernel<<<blocks, 256, 0, q36_ops::stream_for(cidx)>>>(
      out_of(cidx, "cidx"), out_of(read_idx, "read_idx"), out_of(out_idx, "out_idx"), out_of(ck_rowblk, "ck_rowblk"),
      mp, out_of(ck_blocks, "ck_blocks"), ck_blocks.numel(), out_of(slots, "slots"), slots.numel(),
      has_init.has_value() ? has_init->data_ptr<bool>() : nullptr,
      rslots.has_value() ? out_of(*rslots, "rslots") : nullptr, in_of(pidx, "pidx"),
      phas.has_value() ? phas->data_ptr<bool>() : nullptr, phas.has_value() ? phas->stride(0) : 0,
      in_of(ck_si, "ck_si"), ck_map.data_ptr<int32_t>(), in_of(src_slots, "src_slots"),
      in_of(src_rslots, "src_rslots"), static_cast<int>(nseq), static_cast<int>(ns), static_cast<int32_t>(null_block));
  Q36_CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
    stage_gdn_lean_kernel(int32_t* cidx, int32_t* read_idx, int32_t* out_idx, int64_t mp, int32_t* slots, int64_t md,
                          bool* has_init, const int32_t* aligned, int64_t al_s0, const int32_t* hinit, int nseq,
                          int ns, int32_t null_block) {
  const int64_t n = max(mp, md);
  for (int64_t i = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; i < n;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    if (i < mp) {
      if (i < nseq) {
        const int32_t b = aligned[(ns + i) * al_s0];
        const bool h = hinit[i] != 0;
        cidx[i] = b;
        read_idx[i] = h ? b : -1;
        out_idx[i] = b == null_block ? -1 : b;
        if (has_init != nullptr) has_init[i] = h;
      } else {
        cidx[i] = null_block;
        read_idx[i] = -1;
        out_idx[i] = -1;
        if (has_init != nullptr) has_init[i] = false;
      }
    }
    if (i < md && i < ns) slots[i] = aligned[i * al_s0];
  }
}

void mixed_graph_stage_gdn_lean(at::Tensor& cidx, at::Tensor& read_idx, at::Tensor& out_idx, at::Tensor& slots,
                                const std::optional<at::Tensor>& has_init, const at::Tensor& aligned,
                                const at::Tensor& hinit, int64_t nseq, int64_t ns, int64_t null_block) {
  const int64_t mp = cidx.numel();
  TORCH_CHECK(read_idx.numel() == mp && out_idx.numel() == mp && hinit.numel() >= mp,
              "mixed_graph_stage_gdn_lean: per-row buffers differ in size");
  TORCH_CHECK(aligned.is_cuda() && aligned.scalar_type() == at::kInt && aligned.dim() == 2 && aligned.stride(1) == 1,
              "mixed_graph_stage_gdn_lean: aligned int32 [rows, slots]");
  TORCH_CHECK(nseq >= 0 && nseq <= mp && ns >= 0 && ns <= slots.numel() && ns + nseq <= aligned.size(0),
              "mixed_graph_stage_gdn_lean: counts");
  TORCH_CHECK(hinit.is_cuda() && hinit.scalar_type() == at::kInt && hinit.is_contiguous(), "hinit: int32");
  if (has_init.has_value()) {
    TORCH_CHECK(has_init->is_cuda() && has_init->scalar_type() == at::kBool && has_init->is_contiguous() &&
                    has_init->numel() == mp,
                "has_init: contiguous bool [mp]");
  }
  const at::cuda::OptionalCUDAGuard guard(cidx.device());
  const int64_t n = std::max(mp, slots.numel());
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 64));
  stage_gdn_lean_kernel<<<blocks, 256, 0, q36_ops::stream_for(cidx)>>>(
      out_of(cidx, "cidx"), out_of(read_idx, "read_idx"), out_of(out_idx, "out_idx"), mp, out_of(slots, "slots"),
      slots.numel(), has_init.has_value() ? has_init->data_ptr<bool>() : nullptr, aligned.data_ptr<int32_t>(),
      aligned.stride(0), hinit.data_ptr<int32_t>(), static_cast<int>(nseq), static_cast<int>(ns),
      static_cast<int32_t>(null_block));
  Q36_CUDA_CHECK(cudaGetLastError());
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "mixed_graph_stage_gdn_lean(Tensor(a!) cidx, Tensor(b!) read_idx, Tensor(c!) out_idx, Tensor(d!) slots, "
      "Tensor(e!)? has_init, Tensor aligned, Tensor hinit, int nseq, int ns, int null_block) -> ()");
  m.def(
      "mixed_graph_stage_gdn(Tensor(a!) cidx, Tensor(b!) read_idx, Tensor(c!) out_idx, Tensor(d!) ck_rowblk, "
      "Tensor(e!) ck_blocks, Tensor(f!) slots, Tensor(g!)? has_init, Tensor(h!)? rslots, Tensor? pidx, Tensor? phas, "
      "Tensor? ck_si, Tensor ck_map, Tensor? src_slots, Tensor? src_rslots, int nseq, int ns, int null_block) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("mixed_graph_stage_gdn", &mixed_graph_stage_gdn);
  m.impl("mixed_graph_stage_gdn_lean", &mixed_graph_stage_gdn_lean);
}
