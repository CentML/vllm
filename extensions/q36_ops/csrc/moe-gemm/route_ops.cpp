// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"

namespace q36_ops::mg {
namespace router {
bool set_rider(bool on);
bool set_cl16_384(bool on);
bool set_nw16_band(bool on);
bool set_nw8_band(bool on);
void router_route_norm(at::Tensor& x, at::Tensor& residual, const at::Tensor& h, const at::Tensor& nw, double eps,
                       const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                       at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                       at::Tensor& total_padded, at::Tensor& non_exiting, const c10::optional<at::Tensor>& packed,
                       const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl);
}

namespace {

bool moe_router_rider(bool on) { return router::set_rider(on); }
bool moe_router_cl16_384(bool on) { return router::set_cl16_384(on); }
bool moe_router_nw16_band(bool on) { return router::set_nw16_band(on); }
bool moe_router_nw8_band(bool on) { return router::set_nw8_band(on); }
void moe_router_route_norm(at::Tensor x, at::Tensor residual, const at::Tensor& h, const at::Tensor& nw, double eps,
                           const at::Tensor& gate, at::Tensor xq, at::Tensor xsf, at::Tensor expw, at::Tensor exp2perm,
                           at::Tensor perm2tok, at::Tensor cta_batch, at::Tensor cta_limit, at::Tensor total_padded,
                           at::Tensor non_exiting, const c10::optional<at::Tensor>& packed,
                           const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl) {
  router::router_route_norm(x, residual, h, nw, eps, gate, xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit,
                            total_padded, non_exiting, packed, hist, top_k, tile, fold, pdl);
}
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("moe_router_rider(bool on) -> bool", &q36_ops::mg::moe_router_rider);
  m.def("moe_router_cl16_384(bool on) -> bool", &q36_ops::mg::moe_router_cl16_384);
  m.def("moe_router_nw16_band(bool on) -> bool", &q36_ops::mg::moe_router_nw16_band);
  m.def("moe_router_nw8_band(bool on) -> bool", &q36_ops::mg::moe_router_nw8_band);
  m.def(
      "moe_router_route_norm(Tensor(a!) x, Tensor(b!) residual, Tensor h, Tensor nw, float eps, Tensor gate, "
      "Tensor(c!) xq, Tensor(d!) xsf, Tensor(e!) expw, Tensor(f!) exp2perm, Tensor(g!) perm2tok, "
      "Tensor(h!) cta_batch, Tensor(i!) cta_limit, Tensor(j!) total_padded, Tensor(k!) non_exiting, "
      "Tensor(l!)? packed, Tensor(m!)? hist, int top_k, int tile, bool fold, bool pdl) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("moe_router_route_norm", &q36_ops::mg::moe_router_route_norm);
}
