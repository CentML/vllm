// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <cstdint>
#include <vector>

#include "comm_launch.cuh"
#include "vendor/moe/fc2_push.cu"

namespace q36_ops::comm {

namespace qm = q36k::moe;

namespace {
constexpr uint32_t kSmemMax = 227 * 1024;
uint32_t fc2_push_smem(uint32_t max_tiles, uint32_t chunk_tiles, uint32_t n_stages, bool fp8) {
  const uint32_t row_bytes = fp8 ? qm::kInter : qm::kInter / 2;
  const uint32_t texp_bytes = (max_tiles * 4 + 15) & ~15u;
  const uint32_t w_bytes = n_stages * chunk_tiles * qm::kCols * row_bytes;
  const uint32_t sf_bytes = n_stages * chunk_tiles * 4 * qm::kSfRun;
  const uint32_t fc2_bytes = max_tiles * 8 * qm::kCols * 2;
  return static_cast<uint32_t>(sizeof(qm::Smem)) + texp_bytes + w_bytes + sf_bytes + fc2_bytes;
}
}

void moe_fc2_push(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                  int64_t max_rows, bool fp8, const at::Tensor& g1, const at::Tensor& g1_sf, const at::Tensor& w2,
                  const at::Tensor& w2_sf, const at::Tensor& exp2perm, const at::Tensor& expw,
                  const at::Tensor& cta_batch, const at::Tensor& non_exiting, const at::Tensor& x,
                  const at::Tensor& w_gate, at::Tensor& residual, const c10::optional<at::Tensor>& y,
                  const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf, const at::Tensor& w_norm,
                  double eps, int64_t t, int64_t top_k, int64_t max_tiles, int64_t act_sf_layout, int64_t out_sf_layout,
                  bool pdl) {
  if (t == 0) return;
  TORCH_CHECK(t <= qm::kMaxT && t <= max_rows, "moe_fc2_push: t must be <= 24 and <= max_rows");
  TORCH_CHECK(top_k >= 1 && top_k <= 8, "moe_fc2_push: top_k in 1..8");
  const uint32_t mt = static_cast<uint32_t>(max_tiles);
  uint32_t n_stages = 1u;
  uint32_t chunk_tiles = mt;
  uint32_t smem = fc2_push_smem(mt, mt, 1u, fp8);
  if (smem > kSmemMax) {
    n_stages = 2u;
    const uint32_t row_bytes = fp8 ? qm::kInter : qm::kInter / 2;
    const uint32_t fixed = static_cast<uint32_t>(sizeof(qm::Smem)) + ((mt * 4 + 15) & ~15u) + mt * 8 * qm::kCols * 2;
    TORCH_CHECK(fixed < kSmemMax, "moe_fc2_push: fixed smem exceeds 227 KiB for max_tiles=", max_tiles);
    const uint32_t per_tile = 2u * (qm::kCols * row_bytes + 4u * qm::kSfRun);
    chunk_tiles = ((kSmemMax - fixed) / per_tile) & ~15u;
    if (chunk_tiles < 16u) chunk_tiles = (kSmemMax - fixed) / per_tile;
    if (chunk_tiles > mt) chunk_tiles = mt;
    TORCH_CHECK(chunk_tiles >= 1u, "moe_fc2_push: cannot fit chunk_tiles in 227 KiB for max_tiles=", max_tiles);
    smem = fc2_push_smem(mt, chunk_tiles, n_stages, fp8);
  }
  TORCH_CHECK(smem <= kSmemMax, "moe_fc2_push: smem ", smem, " exceeds 227 KiB for max_tiles=", max_tiles);
  const bool quant = q.has_value();
  TORCH_CHECK(!quant || sf.has_value(), "moe_fc2_push: sf required with q");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);

  qm::Fc2PushParams p{};
  p.g1 = reinterpret_cast<const uint8_t*>(g1.data_ptr());
  p.g1_sf = reinterpret_cast<const uint8_t*>(g1_sf.data_ptr());
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.w2_sf = reinterpret_cast<const uint8_t*>(w2_sf.data_ptr());
  p.exp2perm = exp2perm.data_ptr<int32_t>();
  p.expw = reinterpret_cast<const __nv_bfloat16*>(expw.data_ptr());
  p.cta_batch = cta_batch.data_ptr<int32_t>();
  p.non_exiting = non_exiting.data_ptr<int32_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w_gate = reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr());
  p.residual = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.q = quant ? q->data_ptr<uint8_t>() : nullptr;
  p.sf = quant ? sf->data_ptr<uint8_t>() : nullptr;
  p.w_norm = reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr());
  p.w2_expert_bytes = w2.stride(0) * w2.element_size();
  p.w2_sf_expert_bytes = w2_sf.stride(0) * w2_sf.element_size();
  p.eps = static_cast<float>(eps);
  p.t = static_cast<uint32_t>(t);
  p.top_k = static_cast<uint32_t>(top_k);
  p.max_tiles = mt;
  p.chunk_tiles = chunk_tiles;
  p.n_stages = n_stages;
  p.act_sf_layout = static_cast<uint32_t>(act_sf_layout);
  p.pad_rows = quant ? pad_rows_of(t, out_sf_layout) : 0u;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(qm::kHidden / qm::kCols), dim3(qm::kThreads), smem, stream_for(x), pdl, 1};
  const int kq = quant ? static_cast<int>(out_sf_layout) + 1 : 0;
  auto go = [&](auto kern) {
    ensure_attrs(kern, static_cast<int>(smem), false);
    launch(kern, lc, p, c);
  };
  if (!fp8) {
    switch (kq) {
      case 0: go(qm::fc2_push_kernel<false, 0>); break;
      case 1: go(qm::fc2_push_kernel<false, 1>); break;
      case 2: go(qm::fc2_push_kernel<false, 2>); break;
      case 3: go(qm::fc2_push_kernel<false, 3>); break;
      default: TORCH_CHECK(false, "moe_fc2_push: invalid out_sf_layout ", out_sf_layout);
    }
  } else {
    switch (kq) {
      case 0: go(qm::fc2_push_kernel<true, 0>); break;
      case 1: go(qm::fc2_push_kernel<true, 1>); break;
      case 2: go(qm::fc2_push_kernel<true, 2>); break;
      case 3: go(qm::fc2_push_kernel<true, 3>); break;
      default: TORCH_CHECK(false, "moe_fc2_push: invalid out_sf_layout ", out_sf_layout);
    }
  }
}

}
