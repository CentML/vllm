// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cuda_runtime.h>

#include <optional>

namespace q36_attn {

void launch_decode_dl_impl(const at::Tensor& out, const at::Tensor& q, const at::Tensor& kv_cache,
                           const std::optional<at::Tensor>& v4, const at::Tensor& page_table,
                           const at::Tensor& kv_lens, const at::Tensor& cu_q,
                           const std::optional<at::Tensor>& sm_die, const at::Tensor& workspace, int64_t num_seqs,
                           int64_t max_q_len, int64_t die_split, int64_t stripe, int64_t chunks_per_sm, bool steal,
                           double softmax_scale, bool k_only, int64_t v4_page_bytes, bool pdl, bool const_stripe);

void launch_image_k8v4_impl(const at::Tensor& img, const at::Tensor& img_pt, const at::Tensor& k_cache,
                            const at::Tensor& v4_cache, const at::Tensor& page_table, const at::Tensor& kv_lens,
                            const at::Tensor& cu_seqlens_q, int64_t first_seq, int64_t num_seqs, int64_t max_pages,
                            int64_t k_page_bytes, int64_t v4_page_bytes, bool pdl);

}
