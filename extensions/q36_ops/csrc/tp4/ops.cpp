// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def(
      "tp4_gdn030_decode(Tensor qkvz, Tensor? ba, Tensor? xn, Tensor? w_ba, Tensor params, Tensor(a!) ssm, "
      "Tensor(b!) conv, Tensor(c!) pend, Tensor cu_seqlens, Tensor positions, Tensor slots, Tensor pend_slots, "
      "Tensor n_commit, Tensor(d!)? out, Tensor(e!)? xq, Tensor(f!)? xsf, int quant_layout, int q_m, "
      "Tensor? ckpt_start, Tensor? ckpt_dst, int num_seqs, int max_q, int family, int compact, bool pdl) -> ()");
  m.def(
      "tp4_gdn030_commit_layers(Tensor layer_table, Tensor(a!) n_commit, Tensor slots, Tensor positions, "
      "Tensor pend_slots, Tensor? ckpt_table, int num_seqs, bool reset) -> ()");
  m.def(
      "tp4_gdn030_prefetch_state(Tensor ssm, Tensor conv, Tensor pend, Tensor? w_ba, Tensor? params, Tensor slots, "
      "Tensor pend_slots, int num_seqs) -> ()");
  m.def(
      "tp4_gdn030_commit_all(Tensor layer_table, Tensor group_table, Tensor commit_table, Tensor(a!) commit_count, "
      "Tensor? proto, int num_layers, int block, int grid, bool reset) -> ()");
  m.def("tp4_gdn030_mark_done(Tensor(a!) commit_table, Tensor commit_count, Tensor proto) -> ()");
  m.def(
      "tp4_gdn030_handover(Tensor rslots, Tensor[] group_slots, Tensor(a!) proto, Tensor(b!) n_commit, "
      "Tensor(c!)? ring_len, Tensor(d!) bt_h, Tensor(e!) commit_table, Tensor(f!) commit_count, int num_seqs, "
      "int step_proto) -> ()");
  m.def("tp4_gdn_prepare_layer(Tensor(a!) params, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w) -> ()");
  m.def("tp4_gdn_gated_norm(Tensor(a!) out, Tensor o, Tensor z, Tensor params, Tensor? row_lo=None) -> ()");
  m.def(
      "tp4_gdn_gated_norm_mx(Tensor(a!) xq, Tensor(b!) xsf, Tensor o, Tensor z, Tensor params, "
      "Tensor? row_lo=None, int q_m=0) -> ()");
  m.def(
      "tp4_gdn_pf_launch(int stage, Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor params, Tensor(b!) ssm, "
      "Tensor(c!) conv, Tensor(d!)? ck_ssm, Tensor(e!)? ck_conv, Tensor cu_seqlens, Tensor positions, Tensor slots, "
      "Tensor? ckpt_start, Tensor? ckpt_dst, Tensor(f!) workspace, int num_seqs, int row0, int num_rows, int tactic, "
      "int cp_m, int fi_tm_bytes, Tensor? row_lo=None, Tensor(g!)? xq=None, Tensor(h!)? xsf=None, int q_m=0, "
      "int q_row0=-1) -> ()");
  m.def(
      "tp4_gdn_pf_stage(Tensor qsl, Tensor pos0, Tensor(a!) positions, Tensor? cu_ck, Tensor? ck_blocks, int every_n, "
      "Tensor(b!)? ckpt_start, Tensor(c!)? ckpt_dst, Tensor(d!)? lost, int num_seqs) -> ()");

  m.def(
      "tp4_attn_prep(Tensor qkv, Tensor q_w, Tensor k_w, Tensor positions, Tensor slot_mapping, Tensor(a!) kv_cache, "
      "Tensor(b!) q_out, int num_tokens, int kv_format, int page_bytes, int tpb4_min, bool pdl) -> ()");
  m.def("tp4_attn_gate(Tensor(a!) out, Tensor qkv, int num_tokens, bool pdl) -> ()");
  m.def(
      "tp4_attn_gate_quant(Tensor attn_out, Tensor qkv, Tensor(a!) q, Tensor(b!) sf, int m, int sf_layout, "
      "bool pdl) -> ()");
  m.def(
      "tp4_attn_decode_kv4(Tensor(a!) out, Tensor q, Tensor kv_cache, int page_bytes, Tensor page_table, "
      "Tensor kv_lens, Tensor rows, int num_seqs, Tensor(b!) workspace, bool pdl) -> ()");
}
