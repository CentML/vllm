// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <cstdint>
#include <vector>

#include "comm_launch.cuh"
#include "vendor/moe/router.cu"

namespace q36_ops::comm {

namespace qm = q36k::moe;

void router_route_norm_pushed(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                              int64_t slot_bytes, int64_t max_rows, at::Tensor& x_out, at::Tensor& residual,
                              const at::Tensor& nw, double eps, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf,
                              at::Tensor& expw, at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch,
                              at::Tensor& cta_limit, at::Tensor& total_padded, at::Tensor& non_exiting,
                              const c10::optional<at::Tensor>& packed, const c10::optional<at::Tensor>& hist,
                              int64_t top_k, int64_t tile, bool fold, bool pdl) {
  const int64_t t = x_out.size(0);
  if (t == 0) return;
  TORCH_CHECK(t <= qm::kRouteNormMaxT && t <= max_rows, "router_route_norm_pushed: t must be <= 32 and <= max_rows");
  TORCH_CHECK(x_out.size(1) == qm::kRound && residual.sizes() == x_out.sizes(), "router_route_norm_pushed: shape");
  int tile_log2 = 0;
  for (int v = static_cast<int>(tile); v > 1; v >>= 1) ++tile_log2;
  TORCH_CHECK((1 << tile_log2) == tile && tile >= 8, "router_route_norm_pushed: tile must be power-of-two >= 8");

  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  qm::RouteNormParams np{};
  np.r.x = reinterpret_cast<const __nv_bfloat16*>(x_out.data_ptr());
  np.r.w = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  np.r.packed = packed.has_value() ? reinterpret_cast<uint32_t*>(packed->data_ptr()) : nullptr;
  np.r.logits = nullptr;
  np.r.xq = xq.data_ptr<uint8_t>();
  np.r.xsf = xsf.data_ptr<uint8_t>();
  np.r.expw = reinterpret_cast<__nv_bfloat16*>(expw.data_ptr());
  np.r.exp2perm = exp2perm.data_ptr<int32_t>();
  np.r.perm2tok = perm2tok.data_ptr<int32_t>();
  np.r.cta_batch = cta_batch.data_ptr<int32_t>();
  np.r.cta_limit = cta_limit.data_ptr<int32_t>();
  np.r.total_padded = total_padded.data_ptr<int32_t>();
  np.r.non_exiting = non_exiting.data_ptr<int32_t>();
  np.r.t = static_cast<int32_t>(t);
  np.r.k = static_cast<int32_t>(top_k);
  np.r.ns = fold ? 1 : 0;
  np.r.tile_log2 = tile_log2;
  np.r.hist = hist.has_value() ? hist->data_ptr<int32_t>() : nullptr;
  np.residual = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
  np.h = nullptr;
  np.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  np.eps = static_cast<float>(eps);
  np.c = c;
  const int nt = static_cast<int>((t + 7) / 8);
  const size_t smem = static_cast<size_t>(qm::route_part_floats(nt)) * sizeof(float) +
                      static_cast<size_t>(nt * 8 * qm::kRound) * sizeof(__nv_bfloat16) + 8 +
                      static_cast<size_t>(qm::kNormWarps) * sizeof(float);
  const at::cuda::OptionalCUDAGuard guard(x_out.device());
  LaunchCfg lc{dim3(qm::kRouteCl), dim3(qm::kRouteThreads), smem, stream_for(x_out), pdl, qm::kRouteCl};
  switch (nt) {
    case 1:
      ensure_attrs(qm::router_route_norm_kernel<1, true>, static_cast<int>(smem), true);
      launch(qm::router_route_norm_kernel<1, true>, lc, np);
      break;
    case 2:
      ensure_attrs(qm::router_route_norm_kernel<2, true>, static_cast<int>(smem), true);
      launch(qm::router_route_norm_kernel<2, true>, lc, np);
      break;
    case 3:
      ensure_attrs(qm::router_route_norm_kernel<3, true>, static_cast<int>(smem), true);
      launch(qm::router_route_norm_kernel<3, true>, lc, np);
      break;
    case 4:
      ensure_attrs(qm::router_route_norm_kernel<4, true>, static_cast<int>(smem), true);
      launch(qm::router_route_norm_kernel<4, true>, lc, np);
      break;
    default:
      TORCH_CHECK(false, "router_route_norm_pushed: unsupported nt=", nt);
  }
}

}
