// SPDX-License-Identifier: Apache-2.0

#include <vector>

#include "q36_ops/common.h"

namespace q36_ops::mg {
namespace mxskinny {
std::vector<int64_t> valid_tactics(int64_t m, int64_t n, int64_t k, int sms);
int64_t ctas(int64_t tactic, int64_t n);
void run(int64_t tactic, at::Tensor& y, const at::Tensor& xq, const at::Tensor& xsf, const at::Tensor& wq,
         const at::Tensor& wsf, int64_t m, bool pdl, int64_t sf_layout);
const char* tactic_name(int64_t tactic);
}
namespace skinny_bf16 {
bool supported(int64_t m, int64_t n, int64_t k);
void run(at::Tensor& y, const at::Tensor& x, const at::Tensor& w, bool pdl);
}
namespace mxfp8q {
void act_quant(at::Tensor& q, at::Tensor& sf, const at::Tensor& x, const c10::optional<at::Tensor>& gate, int64_t src,
               int64_t m, int64_t k, int64_t ld, int64_t ld_gate, int64_t hd, bool r128, bool pdl, int64_t sf_layout);
void add_rmsnorm_quant(at::Tensor& q, at::Tensor& sf, const c10::optional<at::Tensor>& y,
                       const c10::optional<at::Tensor>& residual, const at::Tensor& x, const at::Tensor& w, double eps,
                       int64_t m, int64_t k, bool r128, bool pdl, int64_t sf_layout);
void embed_rmsnorm_quant(at::Tensor& q, at::Tensor& sf, const c10::optional<at::Tensor>& y, at::Tensor& residual,
                         const at::Tensor& table, const at::Tensor& ids, const at::Tensor& w, double eps, int64_t m,
                         int64_t k, bool r128, bool pdl, int64_t sf_layout);
void mtp_prep(at::Tensor& out, const at::Tensor& table, const at::Tensor& ids, const at::Tensor& h,
              const at::Tensor& w_emb, const at::Tensor& w_hid, double eps, int64_t m, int64_t k, bool pdl);
void moe_combine(const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf,
                 const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual, const at::Tensor& fc2,
                 const at::Tensor& exp2perm, const at::Tensor& expw, const c10::optional<at::Tensor>& shared,
                 const at::Tensor& x, const at::Tensor& w_gate, const c10::optional<at::Tensor>& w_norm, double eps,
                 int64_t m, int64_t top_k, bool r128, bool pdl, int64_t sf_layout);
void sf_relayout(at::Tensor& dst, const at::Tensor& src, int64_t m, int64_t k, int64_t src_layout, int64_t dst_layout,
                 bool pdl);
}
namespace router {
void router_topk(at::Tensor& packed, const c10::optional<at::Tensor>& logits, const c10::optional<at::Tensor>& xq,
                 const c10::optional<at::Tensor>& xsf, const at::Tensor& x, const at::Tensor& gate, int64_t top_k,
                 int64_t tactic, bool pdl);
void router_route(const at::Tensor& x, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                  at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                  at::Tensor& total_padded, at::Tensor& non_exiting, const c10::optional<at::Tensor>& packed,
                  const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl);
void router_permute(const at::Tensor& x, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                    at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                    at::Tensor& total_padded, at::Tensor& non_exiting, at::Tensor& packed, at::Tensor& tile_hist,
                    int64_t top_k, int64_t tile, bool fold, bool pdl);
void route_logits(const at::Tensor& logits, const at::Tensor& x, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                  at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                  at::Tensor& total_padded, at::Tensor& non_exiting, at::Tensor& packed, at::Tensor& tile_hist,
                  int64_t top_k, int64_t tile, bool fold, bool pdl);
void prefetch_hist(const at::Tensor& hist, const at::Tensor& w13, const at::Tensor& w13_sf, int64_t num_tokens,
                   int64_t top_k, int64_t num_experts);
void prefetch_l2(const std::vector<at::Tensor>& regions);
}
namespace mxfp4 {
void quantize(at::Tensor& q, at::Tensor& sf, const at::Tensor& x);
}

namespace {

std::vector<int64_t> gemm_mxskinny_tactics(int64_t m, int64_t n, int64_t k, int64_t sms) {
  return mxskinny::valid_tactics(m, n, k, static_cast<int>(sms));
}
int64_t gemm_mxskinny_ctas(int64_t tactic, int64_t n) { return mxskinny::ctas(tactic, n); }
bool gemm_skinny_bf16_supported(int64_t m, int64_t n, int64_t k) { return skinny_bf16::supported(m, n, k); }

void gemm_mxskinny(at::Tensor y, const at::Tensor& xq, const at::Tensor& xsf, const at::Tensor& wq,
                   const at::Tensor& wsf, int64_t m, int64_t tactic, bool pdl, int64_t sf_layout) {
  mxskinny::run(tactic, y, xq, xsf, wq, wsf, m, pdl, sf_layout);
}
void gemm_skinny_bf16(at::Tensor y, const at::Tensor& x, const at::Tensor& w, bool pdl) {
  skinny_bf16::run(y, x, w, pdl);
}
void gemm_act_quant(at::Tensor q, at::Tensor sf, const at::Tensor& x, const c10::optional<at::Tensor>& gate,
                    int64_t src, int64_t m, int64_t k, int64_t ld, int64_t ld_gate, int64_t hd, bool r128, bool pdl,
                    int64_t sf_layout) {
  mxfp8q::act_quant(q, sf, x, gate, src, m, k, ld, ld_gate, hd, r128, pdl, sf_layout);
}
void gemm_add_rmsnorm_quant(at::Tensor q, at::Tensor sf, const c10::optional<at::Tensor>& y,
                            const c10::optional<at::Tensor>& residual, const at::Tensor& x, const at::Tensor& w,
                            double eps, int64_t m, bool r128, bool pdl, int64_t sf_layout) {
  mxfp8q::add_rmsnorm_quant(q, sf, y, residual, x, w, eps, m, x.size(-1), r128, pdl, sf_layout);
}
void gemm_embed_rmsnorm_quant(at::Tensor q, at::Tensor sf, const c10::optional<at::Tensor>& y, at::Tensor residual,
                              const at::Tensor& table, const at::Tensor& ids, const at::Tensor& w, double eps,
                              int64_t m, bool r128, bool pdl, int64_t sf_layout) {
  mxfp8q::embed_rmsnorm_quant(q, sf, y, residual, table, ids, w, eps, m, table.size(1), r128, pdl, sf_layout);
}
void gemm_mtp_prep(at::Tensor out, const at::Tensor& table, const at::Tensor& ids, const at::Tensor& h,
                   const at::Tensor& w_emb, const at::Tensor& w_hid, double eps, int64_t m, bool pdl) {
  mxfp8q::mtp_prep(out, table, ids, h, w_emb, w_hid, eps, m, table.size(1), pdl);
}
void gemm_sf_relayout(at::Tensor dst, const at::Tensor& src, int64_t m, int64_t k, int64_t src_layout,
                      int64_t dst_layout, bool pdl) {
  mxfp8q::sf_relayout(dst, src, m, k, src_layout, dst_layout, pdl);
}
void moe_combine(const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf,
                 const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual, const at::Tensor& fc2,
                 const at::Tensor& exp2perm, const at::Tensor& expw, const c10::optional<at::Tensor>& shared,
                 const at::Tensor& x, const at::Tensor& w_gate, const c10::optional<at::Tensor>& w_norm, double eps,
                 int64_t m, int64_t top_k, bool r128, bool pdl, int64_t sf_layout) {
  mxfp8q::moe_combine(q, sf, y, residual, fc2, exp2perm, expw, shared, x, w_gate, w_norm, eps, m, top_k, r128, pdl,
                      sf_layout);
}
void moe_router_topk(at::Tensor packed, const c10::optional<at::Tensor>& logits, const c10::optional<at::Tensor>& xq,
                     const c10::optional<at::Tensor>& xsf, const at::Tensor& x, const at::Tensor& gate, int64_t top_k,
                     int64_t tactic, bool pdl) {
  router::router_topk(packed, logits, xq, xsf, x, gate, top_k, tactic, pdl);
}
void moe_router_route(const at::Tensor& x, const at::Tensor& gate, at::Tensor xq, at::Tensor xsf, at::Tensor expw,
                      at::Tensor exp2perm, at::Tensor perm2tok, at::Tensor cta_batch, at::Tensor cta_limit,
                      at::Tensor total_padded, at::Tensor non_exiting, const c10::optional<at::Tensor>& packed,
                      const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl) {
  router::router_route(x, gate, xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting,
                       packed, hist, top_k, tile, fold, pdl);
}
void moe_router_permute(const at::Tensor& x, const at::Tensor& gate, at::Tensor xq, at::Tensor xsf, at::Tensor expw,
                        at::Tensor exp2perm, at::Tensor perm2tok, at::Tensor cta_batch, at::Tensor cta_limit,
                        at::Tensor total_padded, at::Tensor non_exiting, at::Tensor packed, at::Tensor tile_hist,
                        int64_t top_k, int64_t tile, bool fold, bool pdl) {
  router::router_permute(x, gate, xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting,
                         packed, tile_hist, top_k, tile, fold, pdl);
}
void moe_route_logits(const at::Tensor& logits, const at::Tensor& x, at::Tensor xq, at::Tensor xsf, at::Tensor expw,
                      at::Tensor exp2perm, at::Tensor perm2tok, at::Tensor cta_batch, at::Tensor cta_limit,
                      at::Tensor total_padded, at::Tensor non_exiting, at::Tensor packed, at::Tensor tile_hist,
                      int64_t top_k, int64_t tile, bool fold, bool pdl) {
  router::route_logits(logits, x, xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting,
                       packed, tile_hist, top_k, tile, fold, pdl);
}
void moe_prefetch_hist(const at::Tensor& hist, const at::Tensor& w13, const at::Tensor& w13_sf, int64_t num_tokens,
                       int64_t top_k, int64_t num_experts) {
  router::prefetch_hist(hist, w13, w13_sf, num_tokens, top_k, num_experts);
}
void gemm_prefetch_l2(const std::vector<at::Tensor>& regions) { router::prefetch_l2(regions); }
void moe_mxfp4_quantize(at::Tensor q, at::Tensor sf, const at::Tensor& x) { mxfp4::quantize(q, sf, x); }
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def("gemm_mxskinny_tactics(int m, int n, int k, int sms) -> int[]", &q36_ops::mg::gemm_mxskinny_tactics);
  m.def("gemm_mxskinny_ctas(int tactic, int n) -> int", &q36_ops::mg::gemm_mxskinny_ctas);
  m.def("gemm_skinny_bf16_supported(int m, int n, int k) -> bool", &q36_ops::mg::gemm_skinny_bf16_supported);

  m.def(
      "gemm_mxskinny(Tensor(a!) y, Tensor xq, Tensor xsf, Tensor wq, Tensor wsf, int m, int tactic, bool pdl, "
      "int sf_layout=2) -> ()");
  m.def("gemm_skinny_bf16(Tensor(a!) y, Tensor x, Tensor w, bool pdl) -> ()");
  m.def(
      "gemm_act_quant(Tensor(a!) q, Tensor(b!) sf, Tensor x, Tensor? gate, int src, int m, int k, int ld, int ld_gate, "
      "int hd, bool r128, bool pdl, int sf_layout=-1) -> ()");
  m.def(
      "gemm_add_rmsnorm_quant(Tensor(a!) q, Tensor(b!) sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor x, Tensor w, "
      "float eps, int m, bool r128, bool pdl, int sf_layout=-1) -> ()");
  m.def(
      "gemm_embed_rmsnorm_quant(Tensor(a!) q, Tensor(b!) sf, Tensor(c!)? y, Tensor(d!) residual, Tensor table, "
      "Tensor ids, Tensor w, float eps, int m, bool r128, bool pdl, int sf_layout=-1) -> ()");
  m.def(
      "gemm_mtp_prep(Tensor(a!) out, Tensor table, Tensor ids, Tensor h, Tensor w_emb, Tensor w_hid, float eps, "
      "int m, bool pdl) -> ()");
  m.def(
      "moe_combine(Tensor(a!)? q, Tensor(b!)? sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor fc2, Tensor exp2perm, "
      "Tensor expw, Tensor? shared, Tensor x, Tensor w_gate, Tensor? w_norm, float eps, int m, int top_k, bool r128, "
      "bool pdl, int sf_layout=-1) -> ()");
  m.def("gemm_sf_relayout(Tensor(a!) dst, Tensor src, int m, int k, int src_layout, int dst_layout, bool pdl) -> ()");
  m.def(
      "moe_router_topk(Tensor(a!) packed, Tensor(b!)? logits, Tensor(c!)? xq, Tensor(d!)? xsf, Tensor x, Tensor gate, "
      "int top_k, int tactic, bool pdl) -> ()");
  m.def(
      "moe_router_route(Tensor x, Tensor gate, Tensor(a!) xq, Tensor(b!) xsf, Tensor(c!) expw, Tensor(d!) exp2perm, "
      "Tensor(e!) perm2tok, Tensor(f!) cta_batch, Tensor(g!) cta_limit, Tensor(h!) total_padded, "
      "Tensor(i!) non_exiting, Tensor(j!)? packed, Tensor(k!)? hist, int top_k, int tile, bool fold, bool pdl) -> ()");
  m.def(
      "moe_router_permute(Tensor x, Tensor gate, Tensor(a!) xq, Tensor(b!) xsf, Tensor(c!) expw, Tensor(d!) exp2perm, "
      "Tensor(e!) perm2tok, Tensor(f!) cta_batch, Tensor(g!) cta_limit, Tensor(h!) total_padded, "
      "Tensor(i!) non_exiting, Tensor(j!) packed, Tensor(k!) tile_hist, int top_k, int tile, bool fold, bool pdl) -> ()");
  m.def(
      "moe_route_logits(Tensor logits, Tensor x, Tensor(a!) xq, Tensor(b!) xsf, Tensor(c!) expw, Tensor(d!) exp2perm, "
      "Tensor(e!) perm2tok, Tensor(f!) cta_batch, Tensor(g!) cta_limit, Tensor(h!) total_padded, "
      "Tensor(i!) non_exiting, Tensor(j!) packed, Tensor(k!) tile_hist, int top_k, int tile, bool fold, bool pdl) -> ()");
  m.def("moe_prefetch_hist(Tensor hist, Tensor w13, Tensor w13_sf, int num_tokens, int top_k, int num_experts) -> ()");
  m.def("gemm_prefetch_l2(Tensor[] regions) -> ()");
  m.def("moe_mxfp4_quantize(Tensor(a!) q, Tensor(b!) sf, Tensor x) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("gemm_mxskinny", &q36_ops::mg::gemm_mxskinny);
  m.impl("gemm_skinny_bf16", &q36_ops::mg::gemm_skinny_bf16);
  m.impl("gemm_act_quant", &q36_ops::mg::gemm_act_quant);
  m.impl("gemm_add_rmsnorm_quant", &q36_ops::mg::gemm_add_rmsnorm_quant);
  m.impl("gemm_embed_rmsnorm_quant", &q36_ops::mg::gemm_embed_rmsnorm_quant);
  m.impl("gemm_mtp_prep", &q36_ops::mg::gemm_mtp_prep);
  m.impl("moe_combine", &q36_ops::mg::moe_combine);
  m.impl("gemm_sf_relayout", &q36_ops::mg::gemm_sf_relayout);
  m.impl("moe_router_topk", &q36_ops::mg::moe_router_topk);
  m.impl("moe_router_route", &q36_ops::mg::moe_router_route);
  m.impl("moe_router_permute", &q36_ops::mg::moe_router_permute);
  m.impl("moe_route_logits", &q36_ops::mg::moe_route_logits);
  m.impl("moe_prefetch_hist", &q36_ops::mg::moe_prefetch_hist);
  m.impl("gemm_prefetch_l2", &q36_ops::mg::gemm_prefetch_l2);
  m.impl("moe_mxfp4_quantize", &q36_ops::mg::moe_mxfp4_quantize);
}
