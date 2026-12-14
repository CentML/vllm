// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def(
      "attn_prep(Tensor qkv, Tensor q_w, Tensor k_w, Tensor positions, Tensor slot_mapping, Tensor(a!) kv_cache, "
      "Tensor(b!) q_out, int num_tokens, int kv_format, int page_bytes, Tensor(c!)? v4_cache, int v4_page_bytes, "
      "Tensor(d!)? img, Tensor? img_slots, int tpb4_min, bool pdl) -> ()");
  m.def(
      "attn_image_k8v4(Tensor(a!) img, Tensor img_pt, Tensor k_cache, Tensor v4_cache, Tensor page_table, "
      "Tensor kv_lens, Tensor cu_seqlens_q, int first_seq, int num_seqs, int max_pages, int k_page_bytes, "
      "int v4_page_bytes, bool pdl) -> ()");

  m.def(
      "attn_k8v4_image_meta(Tensor(a!) img_pt, Tensor(b!) img_slots, Tensor kv_lens, Tensor cu_q, int first_seq, "
      "int num_seqs, int cap_pages, bool pdl) -> ()");
  m.def("attn_gate(Tensor(a!) out, Tensor qkv, int num_tokens, bool pdl) -> ()");
  m.def(
      "attn_gate_quant(Tensor attn_out, Tensor qkv, Tensor(a!) q, Tensor(b!) sf, int m, int sf_layout, bool pdl) -> ()");
  m.def(
      "attn_decode_dl(Tensor(a!) out, Tensor q, Tensor kv_cache, Tensor? v4, Tensor page_table, Tensor kv_lens, "
      "Tensor cu_q, Tensor? sm_die, Tensor(b!) workspace, int num_seqs, int max_q_len, int die_split, int stripe, "
      "int chunks_per_sm, bool steal, float softmax_scale, bool k_only, int v4_page_bytes, bool pdl, "
      "bool const_stripe=False) -> ()");
  m.def(
      "attn_decode_kv4(Tensor(a!) out, Tensor q, Tensor kv_cache, int page_bytes, Tensor page_table, Tensor kv_lens, "
      "Tensor rows, int num_seqs, Tensor(b!) workspace, bool pdl, bool late_meta=False) -> ()");
  m.def("attn_die_probe(Tensor(a!) sm_die, Tensor(b!) lat, Tensor(c!) pool, int bytes_per_die) -> ()");
  m.def("attn_alloc_localized(Tensor like, int[] sizes, int[] domains) -> Tensor");
  m.def("attn_locality_domain_of(Tensor t) -> int");
  m.def("attn_locality_domains(Tensor like) -> int");
  m.def("attn_localized_granularity(Tensor like) -> int");
}
