// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <cstdint>
#include <vector>

#include "comm_launch.cuh"
#include "vendor/gemm/mxfp8_quant.cu"

namespace q36_ops::comm {

namespace qm = q36k::mxfp8;

void ar_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                          int64_t slot_bytes, int64_t max_rows, at::Tensor& q, at::Tensor& sf,
                          const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                          const at::Tensor& x, const at::Tensor& w, double eps, int64_t m, int64_t sf_layout,
                          bool pdl) {
  if (m == 0) return;
  const int64_t k = x.size(-1);
  TORCH_CHECK(k % 32 == 0 && k / 8 <= 1024, "ar_add_rmsnorm_quant: invalid k=", k);
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  qm::NormParams p{};
  p.q = q.data_ptr<uint8_t>();
  p.sf = sf.data_ptr<uint8_t>();
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = pad_rows_of(m, sf_layout);

  const uint32_t ctas = std::min<uint32_t>(p.m, c.max_rows);
  const uint32_t grid = ctas + (p.pad_rows > 0 ? 1u : 0u);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(grid), dim3(static_cast<uint32_t>(k / 8)), 0, stream_for(x), pdl, 1};
  switch (sf_layout) {
    case 0: launch(qm::ar_add_rmsnorm_quant_kernel<qm::SfLayout::Linear>, lc, p, c, ctas); break;
    case 1: launch(qm::ar_add_rmsnorm_quant_kernel<qm::SfLayout::R8c4>, lc, p, c, ctas); break;
    case 2: launch(qm::ar_add_rmsnorm_quant_kernel<qm::SfLayout::R128c4>, lc, p, c, ctas); break;
    default: TORCH_CHECK(false, "ar_add_rmsnorm_quant: invalid sf_layout ", sf_layout);
  }
}

void ar_pushed_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                                 int64_t slot_bytes, int64_t max_rows, at::Tensor& q, at::Tensor& sf,
                                 const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                                 const at::Tensor& w, double eps, int64_t m, int64_t sf_layout, bool pdl) {
  if (m == 0) return;
  const int64_t k = w.size(0);
  TORCH_CHECK(m <= max_rows && k % 32 == 0 && k / 8 <= 1024, "ar_pushed_add_rmsnorm_quant: invalid m/k");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  qm::NormParams p{};
  p.q = q.data_ptr<uint8_t>();
  p.sf = sf.data_ptr<uint8_t>();
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.x = nullptr;
  p.w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = pad_rows_of(m, sf_layout);

  const uint32_t ctas = static_cast<uint32_t>(m);
  const uint32_t grid = ctas + (p.pad_rows > 0 ? 1u : 0u);
  const at::cuda::OptionalCUDAGuard guard(w.device());
  LaunchCfg lc{dim3(grid), dim3(static_cast<uint32_t>(k / 8)), 0, stream_for(w), pdl, 1};
  switch (sf_layout) {
    case 0: launch(qm::ar_pushed_add_rmsnorm_quant_kernel<qm::SfLayout::Linear>, lc, p, c, ctas); break;
    case 1: launch(qm::ar_pushed_add_rmsnorm_quant_kernel<qm::SfLayout::R8c4>, lc, p, c, ctas); break;
    case 2: launch(qm::ar_pushed_add_rmsnorm_quant_kernel<qm::SfLayout::R128c4>, lc, p, c, ctas); break;
    default: TORCH_CHECK(false, "ar_pushed_add_rmsnorm_quant: invalid sf_layout ", sf_layout);
  }
}

void ar_moe_combine_norm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                         int64_t slot_bytes, int64_t max_rows, const c10::optional<at::Tensor>& q,
                         const c10::optional<at::Tensor>& sf, const c10::optional<at::Tensor>& y,
                         const c10::optional<at::Tensor>& residual, const at::Tensor& fc2, const at::Tensor& exp2perm,
                         const at::Tensor& expw, const c10::optional<at::Tensor>& shared, const at::Tensor& x,
                         const at::Tensor& w_gate, const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k,
                         int64_t sf_layout, bool pdl) {
  if (m == 0) return;
  const int64_t k = x.size(-1);
  TORCH_CHECK(k % 32 == 0 && k / 8 <= 512, "ar_moe_combine_norm: invalid k=", k);
  const bool quant = q.has_value();
  TORCH_CHECK(!quant || sf.has_value(), "ar_moe_combine_norm: sf required with q");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);

  qm::CombineParams p{};
  p.q = quant ? q->data_ptr<uint8_t>() : nullptr;
  p.sf = quant ? sf->data_ptr<uint8_t>() : nullptr;
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.src.fc2 = reinterpret_cast<const __nv_bfloat16*>(fc2.data_ptr());
  p.src.exp2perm = exp2perm.data_ptr<int32_t>();
  p.src.expw = reinterpret_cast<const __nv_bfloat16*>(expw.data_ptr());
  p.src.shared = shared.has_value() ? reinterpret_cast<const __nv_bfloat16*>(shared->data_ptr()) : nullptr;
  p.src.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.src.w_gate = reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr());
  p.src.top_k = static_cast<uint32_t>(top_k);
  p.w = reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr());
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = quant ? pad_rows_of(m, sf_layout) : 0u;

  const uint32_t ctas = std::min<uint32_t>(p.m, c.max_rows);
  const uint32_t grid = ctas + (p.pad_rows > 0 ? 1u : 0u);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(grid), dim3(static_cast<uint32_t>(k / 8)), 0, stream_for(x), pdl, 1};
  if (!quant) {
    launch(qm::ar_moe_combine_norm_kernel<qm::SfLayout::Linear, false>, lc, p, c, ctas);
  } else {
    switch (sf_layout) {
      case 0: launch(qm::ar_moe_combine_norm_kernel<qm::SfLayout::Linear, true>, lc, p, c, ctas); break;
      case 1: launch(qm::ar_moe_combine_norm_kernel<qm::SfLayout::R8c4, true>, lc, p, c, ctas); break;
      case 2: launch(qm::ar_moe_combine_norm_kernel<qm::SfLayout::R128c4, true>, lc, p, c, ctas); break;
      default: TORCH_CHECK(false, "ar_moe_combine_norm: invalid sf_layout ", sf_layout);
    }
  }
}

void bulk_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                            int64_t slot_bytes, int64_t max_rows, int64_t ctas, at::Tensor& q, at::Tensor& sf,
                            const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                            const at::Tensor& x, const at::Tensor& w, double eps, int64_t m, int64_t sf_layout,
                            bool pdl) {
  if (m == 0) return;
  const int64_t k = x.size(-1);
  TORCH_CHECK(m <= max_rows && k % 32 == 0 && k / 8 <= 512, "bulk_add_rmsnorm_quant: invalid m/k");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  qm::NormParams p{};
  p.q = q.data_ptr<uint8_t>();
  p.sf = sf.data_ptr<uint8_t>();
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = pad_rows_of(m, sf_layout);

  const uint32_t ct = static_cast<uint32_t>(ctas);
  const uint32_t grid = ct + (p.pad_rows > 0 ? 1u : 0u);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(grid), dim3(static_cast<uint32_t>(k / 8)), 0, stream_for(x), pdl, 1};
  switch (sf_layout) {
    case 0: launch(qm::bulk_add_rmsnorm_quant_kernel<qm::SfLayout::Linear>, lc, p, c, ct); break;
    case 1: launch(qm::bulk_add_rmsnorm_quant_kernel<qm::SfLayout::R8c4>, lc, p, c, ct); break;
    case 2: launch(qm::bulk_add_rmsnorm_quant_kernel<qm::SfLayout::R128c4>, lc, p, c, ct); break;
    default: TORCH_CHECK(false, "bulk_add_rmsnorm_quant: invalid sf_layout ", sf_layout);
  }
}

void bulk_moe_combine_norm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                           int64_t slot_bytes, int64_t max_rows, int64_t ctas, const c10::optional<at::Tensor>& q,
                           const c10::optional<at::Tensor>& sf, const c10::optional<at::Tensor>& y,
                           const c10::optional<at::Tensor>& residual, const at::Tensor& fc2, const at::Tensor& exp2perm,
                           const at::Tensor& expw, const c10::optional<at::Tensor>& shared, const at::Tensor& x,
                           const at::Tensor& w_gate, const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k,
                           int64_t sf_layout, bool pdl) {
  if (m == 0) return;
  const int64_t k = x.size(-1);
  TORCH_CHECK(m <= max_rows && k % 32 == 0 && k / 8 <= 512, "bulk_moe_combine_norm: invalid m/k");
  const bool quant = q.has_value();
  TORCH_CHECK(!quant || sf.has_value(), "bulk_moe_combine_norm: sf required with q");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);

  qm::CombineParams p{};
  p.q = quant ? q->data_ptr<uint8_t>() : nullptr;
  p.sf = quant ? sf->data_ptr<uint8_t>() : nullptr;
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.src.fc2 = reinterpret_cast<const __nv_bfloat16*>(fc2.data_ptr());
  p.src.exp2perm = exp2perm.data_ptr<int32_t>();
  p.src.expw = reinterpret_cast<const __nv_bfloat16*>(expw.data_ptr());
  p.src.shared = shared.has_value() ? reinterpret_cast<const __nv_bfloat16*>(shared->data_ptr()) : nullptr;
  p.src.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.src.w_gate = reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr());
  p.src.top_k = static_cast<uint32_t>(top_k);
  p.w = reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr());
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = quant ? pad_rows_of(m, sf_layout) : 0u;

  const uint32_t ct = static_cast<uint32_t>(ctas);
  const uint32_t grid = ct + (p.pad_rows > 0 ? 1u : 0u);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(grid), dim3(static_cast<uint32_t>(k / 8)), 0, stream_for(x), pdl, 1};
  if (!quant) {
    launch(qm::bulk_moe_combine_norm_kernel<qm::SfLayout::Linear, false>, lc, p, c, ct);
  } else {
    switch (sf_layout) {
      case 0: launch(qm::bulk_moe_combine_norm_kernel<qm::SfLayout::Linear, true>, lc, p, c, ct); break;
      case 1: launch(qm::bulk_moe_combine_norm_kernel<qm::SfLayout::R8c4, true>, lc, p, c, ct); break;
      case 2: launch(qm::bulk_moe_combine_norm_kernel<qm::SfLayout::R128c4, true>, lc, p, c, ct); break;
      default: TORCH_CHECK(false, "bulk_moe_combine_norm: invalid sf_layout ", sf_layout);
    }
  }
}

}
