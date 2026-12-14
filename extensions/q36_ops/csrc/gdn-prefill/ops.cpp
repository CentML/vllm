// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def(
      "gdn_pf_launch(int stage, Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor params, Tensor(b!) ssm, "
      "Tensor(c!) conv, Tensor(d!)? ck_ssm, Tensor(e!)? ck_conv, Tensor cu_seqlens, Tensor positions, Tensor slots, "
      "Tensor? ckpt_start, Tensor? ckpt_dst, Tensor(f!) workspace, int num_seqs, int row0, int num_rows, int tactic, "
      "int cp_m, int fi_tm_bytes, Tensor? row_lo=None, Tensor(g!)? xq=None, Tensor(h!)? xsf=None, int q_m=0, "
      "int q_row0=-1) -> ()");

  m.def(
      "gdn_pf_stage(Tensor qsl, Tensor pos0, Tensor(a!) positions, Tensor? cu_ck, Tensor? ck_blocks, int every_n, "
      "Tensor(b!)? ckpt_start, Tensor(c!)? ckpt_dst, Tensor(d!)? lost, int num_seqs) -> ()");
}
