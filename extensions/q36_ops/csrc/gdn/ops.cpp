// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def("gdn_prepare_layer(Tensor(a!) params, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w) -> ()");

  m.def("gdn_gated_norm(Tensor(a!) out, Tensor o, Tensor z, Tensor params, Tensor? row_lo=None) -> ()");

  m.def(
      "gdn_gated_norm_mx(Tensor(a!) xq, Tensor(b!) xsf, Tensor o, Tensor z, Tensor params, Tensor? row_lo, "
      "int q_m) -> ()");

  m.def(
      "gdn_decode(Tensor qkvz, Tensor? ba, Tensor? xn, Tensor? w_ba, Tensor params, Tensor(a!) ssm, Tensor(b!) conv, "
      "Tensor(c!) pend, Tensor cu_seqlens, Tensor positions, Tensor slots, Tensor? rslots, Tensor n_commit, "
      "Tensor ring_len, Tensor(d!)? out, Tensor(e!)? xq, Tensor(f!)? xsf, int quant_layout, int q_m, "
      "Tensor(g!)? ck_ssm, Tensor(h!)? ck_conv, Tensor? ckpt_start, Tensor? ckpt_dst, int num_seqs, int max_q, "
      "int family, bool pdl, Tensor? nseq_dev=None, int pdl_trigger=1, Tensor? grid_dev=None) -> ()");

  m.def(
      "gdn_replay_advance(Tensor cu_seqlens, Tensor slots, Tensor? rslots, Tensor n_commit, Tensor(a!) ring_len, "
      "int num_seqs, int max_q, bool flush_all) -> ()");

  m.def(
      "gdn_commit(Tensor(a!) ssm, Tensor(b!) conv, Tensor pend, Tensor positions, Tensor slots, Tensor? rslots, "
      "Tensor n_commit, Tensor ring_len, Tensor(c!)? ck_ssm, Tensor(d!)? ck_conv, Tensor? ckpt_start, "
      "Tensor? ckpt_dst, int num_seqs, bool pdl) -> ()");

  m.def(
      "gdn_prefetch_state(Tensor ssm, Tensor conv, Tensor pend, Tensor? w_ba, Tensor? params, Tensor slots, "
      "Tensor? rslots, int num_seqs) -> ()");

  m.def(
      "gdn_step_advance(Tensor cu_seqlens, Tensor rslots, Tensor n_commit, Tensor(a!) ring_len, Tensor(b!) decoded, "
      "int num_seqs, int max_q, bool flush_all, Tensor? nseq_dev=None) -> ()");

  m.def(
      "gdn_publish(Tensor(a!) n_commit, Tensor(b!) ring_len, Tensor(c!) decoded, Tensor idx_mapping, "
      "Tensor? num_sampled, int num_sampled_scalar, Tensor? num_computed, Tensor? state_col, "
      "Tensor(d!) commit_table, Tensor(e!) commit_count, int num_rows, int block) -> ()");

  m.def(
      "gdn_commit_all(Tensor layer_table, Tensor group_table, Tensor commit_table, Tensor(a!) commit_count, "
      "int num_layers, int block, int grid) -> ()");
  m.def("gdn_reset_slots(Tensor(a!) n_commit, Tensor(b!) ring_len, Tensor(c!) decoded, Tensor rslots) -> ()");
}
