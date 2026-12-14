// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def(
      "gdn030_decode(Tensor qkvz, Tensor? ba, Tensor? xn, Tensor? w_ba, Tensor params, Tensor(a!) ssm, "
      "Tensor(b!) conv, Tensor(c!) pend, Tensor cu_seqlens, Tensor positions, Tensor slots, Tensor pend_slots, "
      "Tensor n_commit, Tensor(d!)? out, Tensor(e!)? xq, Tensor(f!)? xsf, int quant_layout, int q_m, "
      "Tensor? ckpt_start, Tensor? ckpt_dst, int num_seqs, int max_q, int family, int compact, bool pdl) -> ()");

  m.def(
      "gdn030_commit_layers(Tensor layer_table, Tensor(a!) n_commit, Tensor slots, Tensor positions, "
      "Tensor pend_slots, Tensor? ckpt_table, int num_seqs, bool reset) -> ()");

  m.def(
      "gdn030_prefetch_state(Tensor ssm, Tensor conv, Tensor pend, Tensor? w_ba, Tensor? params, Tensor slots, "
      "Tensor pend_slots, int num_seqs) -> ()");

  m.def(
      "gdn030_cubin_decode(str cubin, str symbol, Tensor params, Tensor? map_ssm, Tensor like, int grid, int block, "
      "int smem, int cluster, bool carveout, bool pdl) -> ()");

  m.def(
      "gdn030_commit_all(Tensor layer_table, Tensor group_table, Tensor commit_table, Tensor(a!) commit_count, "
      "Tensor? proto, int num_layers, int block, int grid, bool reset) -> ()");

  m.def("gdn030_mark_done(Tensor(a!) commit_table, Tensor commit_count, Tensor proto) -> ()");

  m.def(
      "gdn030_handover(Tensor rslots, Tensor[] group_slots, Tensor(a!) proto, Tensor(b!) n_commit, "
      "Tensor(c!)? ring_len, Tensor(d!) bt_h, Tensor(e!) commit_table, Tensor(f!) commit_count, int num_seqs, "
      "int step_proto) -> ()");
}
