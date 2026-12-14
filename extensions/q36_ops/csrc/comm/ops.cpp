// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <vector>

#include "q36_ops/common.h"

namespace q36_ops::comm {

int64_t peer_group_create(const std::vector<int64_t>& devices, int64_t bytes_per_rank);
std::vector<int64_t> peer_group_bases(int64_t handle);
int64_t peer_group_bytes(int64_t handle);
void peer_group_free(int64_t handle);

void init_channel(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                  int64_t max_rows, int64_t device_idx);
void init_bulk_channel(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                       int64_t slot_bytes, int64_t max_rows, int64_t device_idx);
void allreduce_bf16(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                    int64_t max_rows, at::Tensor& out, const at::Tensor& x, int64_t cfg, bool pdl);
void bulk_allreduce_bf16(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                         int64_t slot_bytes, int64_t max_rows, int64_t ctas, at::Tensor& out, const at::Tensor& x,
                         bool pdl);

void ar_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                          int64_t slot_bytes, int64_t max_rows, at::Tensor& q, at::Tensor& sf,
                          const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                          const at::Tensor& x, const at::Tensor& w, double eps, int64_t m, int64_t sf_layout,
                          bool pdl);
void ar_pushed_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                                 int64_t slot_bytes, int64_t max_rows, at::Tensor& q, at::Tensor& sf,
                                 const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                                 const at::Tensor& w, double eps, int64_t m, int64_t sf_layout, bool pdl);
void ar_moe_combine_norm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                         int64_t slot_bytes, int64_t max_rows, const c10::optional<at::Tensor>& q,
                         const c10::optional<at::Tensor>& sf, const c10::optional<at::Tensor>& y,
                         const c10::optional<at::Tensor>& residual, const at::Tensor& fc2, const at::Tensor& exp2perm,
                         const at::Tensor& expw, const c10::optional<at::Tensor>& shared, const at::Tensor& x,
                         const at::Tensor& w_gate, const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k,
                         int64_t sf_layout, bool pdl);
void bulk_add_rmsnorm_quant(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                            int64_t slot_bytes, int64_t max_rows, int64_t ctas, at::Tensor& q, at::Tensor& sf,
                            const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                            const at::Tensor& x, const at::Tensor& w, double eps, int64_t m, int64_t sf_layout,
                            bool pdl);
void bulk_moe_combine_norm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                           int64_t slot_bytes, int64_t max_rows, int64_t ctas, const c10::optional<at::Tensor>& q,
                           const c10::optional<at::Tensor>& sf, const c10::optional<at::Tensor>& y,
                           const c10::optional<at::Tensor>& residual, const at::Tensor& fc2, const at::Tensor& exp2perm,
                           const at::Tensor& expw, const c10::optional<at::Tensor>& shared, const at::Tensor& x,
                           const at::Tensor& w_gate, const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k,
                           int64_t sf_layout, bool pdl);

void mxskinny_push(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                   int64_t max_rows, const at::Tensor& xq, const at::Tensor& xsf, const at::Tensor& wq,
                   const at::Tensor& wsf, int64_t m, int64_t tactic, bool pdl, int64_t sf_layout);

void router_route_norm_pushed(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                              int64_t slot_bytes, int64_t max_rows, at::Tensor& x_out, at::Tensor& residual,
                              const at::Tensor& nw, double eps, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf,
                              at::Tensor& expw, at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch,
                              at::Tensor& cta_limit, at::Tensor& total_padded, at::Tensor& non_exiting,
                              const c10::optional<at::Tensor>& packed, const c10::optional<at::Tensor>& hist,
                              int64_t top_k, int64_t tile, bool fold, bool pdl);

void moe_fc2_push(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                  int64_t max_rows, bool fp8, const at::Tensor& g1, const at::Tensor& g1_sf, const at::Tensor& w2,
                  const at::Tensor& w2_sf, const at::Tensor& exp2perm, const at::Tensor& expw,
                  const at::Tensor& cta_batch, const at::Tensor& non_exiting, const at::Tensor& x,
                  const at::Tensor& w_gate, at::Tensor& residual, const c10::optional<at::Tensor>& y,
                  const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf, const at::Tensor& w_norm,
                  double eps, int64_t t, int64_t top_k, int64_t max_tiles, int64_t act_sf_layout, int64_t out_sf_layout,
                  bool pdl);

namespace {
void op_ar_bf16(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                int64_t max_rows, at::Tensor out, const at::Tensor& x, int64_t cfg, bool pdl) {
  allreduce_bf16(peer, counter, rank, world, slot_bytes, max_rows, out, x, cfg, pdl);
}
void op_bulk_ar_bf16(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                     int64_t max_rows, int64_t ctas, at::Tensor out, const at::Tensor& x, bool pdl) {
  bulk_allreduce_bf16(peer, counter, rank, world, slot_bytes, max_rows, ctas, out, x, pdl);
}
void op_ar_norm(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                int64_t max_rows, at::Tensor q, at::Tensor sf, const c10::optional<at::Tensor>& y,
                const c10::optional<at::Tensor>& residual, const at::Tensor& x, const at::Tensor& w, double eps,
                int64_t m, int64_t sf_layout, bool pdl) {
  ar_add_rmsnorm_quant(peer, counter, rank, world, slot_bytes, max_rows, q, sf, y, residual, x, w, eps, m, sf_layout,
                       pdl);
}
void op_ar_pushed_norm(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                       int64_t max_rows, at::Tensor q, at::Tensor sf, const c10::optional<at::Tensor>& y,
                       const c10::optional<at::Tensor>& residual, const at::Tensor& w, double eps, int64_t m,
                       int64_t sf_layout, bool pdl) {
  ar_pushed_add_rmsnorm_quant(peer, counter, rank, world, slot_bytes, max_rows, q, sf, y, residual, w, eps, m,
                              sf_layout, pdl);
}
void op_ar_combine(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                   int64_t max_rows, const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf,
                   const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual,
                   const at::Tensor& fc2, const at::Tensor& exp2perm, const at::Tensor& expw,
                   const c10::optional<at::Tensor>& shared, const at::Tensor& x, const at::Tensor& w_gate,
                   const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k, int64_t sf_layout, bool pdl) {
  ar_moe_combine_norm(peer, counter, rank, world, slot_bytes, max_rows, q, sf, y, residual, fc2, exp2perm, expw, shared,
                      x, w_gate, w_norm, eps, m, top_k, sf_layout, pdl);
}
void op_bulk_norm(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                  int64_t max_rows, int64_t ctas, at::Tensor q, at::Tensor sf, const c10::optional<at::Tensor>& y,
                  const c10::optional<at::Tensor>& residual, const at::Tensor& x, const at::Tensor& w, double eps,
                  int64_t m, int64_t sf_layout, bool pdl) {
  bulk_add_rmsnorm_quant(peer, counter, rank, world, slot_bytes, max_rows, ctas, q, sf, y, residual, x, w, eps, m,
                         sf_layout, pdl);
}
void op_bulk_combine(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                     int64_t max_rows, int64_t ctas, const c10::optional<at::Tensor>& q,
                     const c10::optional<at::Tensor>& sf, const c10::optional<at::Tensor>& y,
                     const c10::optional<at::Tensor>& residual, const at::Tensor& fc2, const at::Tensor& exp2perm,
                     const at::Tensor& expw, const c10::optional<at::Tensor>& shared, const at::Tensor& x,
                     const at::Tensor& w_gate, const at::Tensor& w_norm, double eps, int64_t m, int64_t top_k,
                     int64_t sf_layout, bool pdl) {
  bulk_moe_combine_norm(peer, counter, rank, world, slot_bytes, max_rows, ctas, q, sf, y, residual, fc2, exp2perm, expw,
                        shared, x, w_gate, w_norm, eps, m, top_k, sf_layout, pdl);
}
void op_router_pushed(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                      int64_t max_rows, at::Tensor x_out, at::Tensor residual, const at::Tensor& nw, double eps,
                      const at::Tensor& gate, at::Tensor xq, at::Tensor xsf, at::Tensor expw, at::Tensor exp2perm,
                      at::Tensor perm2tok, at::Tensor cta_batch, at::Tensor cta_limit, at::Tensor total_padded,
                      at::Tensor non_exiting, const c10::optional<at::Tensor>& packed,
                      const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl) {
  router_route_norm_pushed(peer, counter, rank, world, slot_bytes, max_rows, x_out, residual, nw, eps, gate, xq, xsf,
                           expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting, packed, hist,
                           top_k, tile, fold, pdl);
}
void op_fc2_push(std::vector<int64_t> peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                 int64_t max_rows, bool fp8, const at::Tensor& g1, const at::Tensor& g1_sf, const at::Tensor& w2,
                 const at::Tensor& w2_sf, const at::Tensor& exp2perm, const at::Tensor& expw,
                 const at::Tensor& cta_batch, const at::Tensor& non_exiting, const at::Tensor& x,
                 const at::Tensor& w_gate, at::Tensor residual, const c10::optional<at::Tensor>& y,
                 const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf, const at::Tensor& w_norm,
                 double eps, int64_t t, int64_t top_k, int64_t max_tiles, int64_t act_sf_layout, int64_t out_sf_layout,
                 bool pdl) {
  moe_fc2_push(peer, counter, rank, world, slot_bytes, max_rows, fp8, g1, g1_sf, w2, w2_sf, exp2perm, expw, cta_batch,
               non_exiting, x, w_gate, residual, y, q, sf, w_norm, eps, t, top_k, max_tiles, act_sf_layout,
               out_sf_layout, pdl);
}
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("comm_peer_group_create(int[] devices, int bytes_per_rank) -> int", &q36_ops::comm::peer_group_create);
  m.def("comm_peer_group_bases(int handle) -> int[]", &q36_ops::comm::peer_group_bases);
  m.def("comm_peer_group_bytes(int handle) -> int", &q36_ops::comm::peer_group_bytes);
  m.def("comm_peer_group_free(int handle) -> ()", &q36_ops::comm::peer_group_free);
  m.def("comm_init_channel(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, int device) -> ()",
        &q36_ops::comm::init_channel);
  m.def(
      "comm_init_bulk_channel(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, int device) -> ()",
      &q36_ops::comm::init_bulk_channel);

  m.def(
      "comm_allreduce_bf16(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor(a!) out, Tensor x, int cfg=-1, bool pdl=False) -> ()");
  m.def(
      "comm_bulk_allreduce_bf16(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, int ctas, "
      "Tensor(a!) out, Tensor x, bool pdl=False) -> ()");
  m.def(
      "comm_ar_add_rmsnorm_quant(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor(a!) q, Tensor(b!) sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor x, Tensor w, float eps, int m, "
      "int sf_layout=2, bool pdl=False) -> ()");
  m.def(
      "comm_ar_pushed_add_rmsnorm_quant(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor(a!) q, Tensor(b!) sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor w, float eps, int m, "
      "int sf_layout=2, bool pdl=False) -> ()");
  m.def(
      "comm_ar_moe_combine_norm(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor(a!)? q, Tensor(b!)? sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor fc2, Tensor exp2perm, Tensor expw, "
      "Tensor? shared, Tensor x, Tensor w_gate, Tensor w_norm, float eps, int m, int top_k, int sf_layout=2, "
      "bool pdl=False) -> ()");
  m.def(
      "comm_bulk_add_rmsnorm_quant(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, int ctas, "
      "Tensor(a!) q, Tensor(b!) sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor x, Tensor w, float eps, int m, "
      "int sf_layout=2, bool pdl=False) -> ()");
  m.def(
      "comm_bulk_moe_combine_norm(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, int ctas, "
      "Tensor(a!)? q, Tensor(b!)? sf, Tensor(c!)? y, Tensor(d!)? residual, Tensor fc2, Tensor exp2perm, Tensor expw, "
      "Tensor? shared, Tensor x, Tensor w_gate, Tensor w_norm, float eps, int m, int top_k, int sf_layout=2, "
      "bool pdl=False) -> ()");
  m.def(
      "comm_mxskinny_push(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor xq, Tensor xsf, Tensor wq, Tensor wsf, int m, int tactic, bool pdl=False, int sf_layout=2) -> ()");
  m.def(
      "comm_router_route_norm_pushed(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, "
      "Tensor(a!) x_out, Tensor(b!) residual, Tensor nw, float eps, Tensor gate, Tensor(c!) xq, Tensor(d!) xsf, "
      "Tensor(e!) expw, Tensor(f!) exp2perm, Tensor(g!) perm2tok, Tensor(h!) cta_batch, Tensor(i!) cta_limit, "
      "Tensor(j!) total_padded, Tensor(k!) non_exiting, Tensor(l!)? packed, Tensor(m!)? hist, int top_k, int tile, "
      "bool fold, bool pdl=False) -> ()");
  m.def(
      "comm_moe_fc2_push(int[] peer, int counter, int rank, int world, int slot_bytes, int max_rows, bool fp8, "
      "Tensor g1, Tensor g1_sf, Tensor w2, Tensor w2_sf, Tensor exp2perm, Tensor expw, Tensor cta_batch, "
      "Tensor non_exiting, Tensor x, Tensor w_gate, Tensor(a!) residual, Tensor(b!)? y, Tensor(c!)? q, "
      "Tensor(d!)? sf, Tensor w_norm, float eps, int t, int top_k, int max_tiles, int act_sf_layout, "
      "int out_sf_layout, bool pdl=False) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("comm_allreduce_bf16", &q36_ops::comm::op_ar_bf16);
  m.impl("comm_bulk_allreduce_bf16", &q36_ops::comm::op_bulk_ar_bf16);
  m.impl("comm_ar_add_rmsnorm_quant", &q36_ops::comm::op_ar_norm);
  m.impl("comm_ar_pushed_add_rmsnorm_quant", &q36_ops::comm::op_ar_pushed_norm);
  m.impl("comm_ar_moe_combine_norm", &q36_ops::comm::op_ar_combine);
  m.impl("comm_bulk_add_rmsnorm_quant", &q36_ops::comm::op_bulk_norm);
  m.impl("comm_bulk_moe_combine_norm", &q36_ops::comm::op_bulk_combine);
  m.impl("comm_mxskinny_push", &q36_ops::comm::mxskinny_push);
  m.impl("comm_router_route_norm_pushed", &q36_ops::comm::op_router_pushed);
  m.impl("comm_moe_fc2_push", &q36_ops::comm::op_fc2_push);
}
