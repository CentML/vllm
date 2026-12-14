// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "q36_ops/common.h"

namespace q36_graph_prep {

constexpr int kMaxRows = 256;
constexpr int kMaxBuilders = 4;
constexpr int64_t kPadSlot = -1;

struct Args {
  int n;
  int q;
  int32_t idx[kMaxRows];

  const int32_t* num_computed;
  const int32_t* prefill_len;
  const int64_t* last_sampled;
  int64_t last_sampled_stride;
  const int64_t* draft_tokens;
  int64_t draft_stride;

  int64_t* positions;
  int32_t* seq_lens;
  int32_t* input_ids;

  int num_groups;
  const uint64_t* src_bt;
  const int64_t* bt_strides;
  const int32_t* block_sizes;
  const bool* slot_enabled;
  int64_t* slot_mappings;
  int64_t slot_stride;

  int64_t* rope_positions;
  int64_t rope_stride;
  int rope_dims;
  const int32_t* rope_prefill_positions;
  int64_t rope_prefill_stride0;
  int64_t rope_prefill_stride1;
  const int32_t* rope_delta;

  const int32_t* num_accepted;
  int32_t* src_off;
  const int32_t* state_idx;
  int32_t* src_col;
  int32_t* acc_batch;
  int num_builders;
  int32_t* builder_acc[kMaxBuilders];

  int64_t* cap_idx;
  int64_t* cap_exp_idx;
};

namespace {

__global__ void __launch_bounds__(64) graph_prep_kernel(const Args a) {
  const int i = blockIdx.x;
  if (i >= a.n) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t r = a.idx[i];
  const int64_t t0 = static_cast<int64_t>(i) * a.q;
  const int32_t nc = a.num_computed[r];
  if (warp == 0) {
    const int32_t prefill = a.prefill_len[r];
    const int32_t delta = a.rope_positions != nullptr ? a.rope_delta[r] : 0;
    const int32_t seq_len = nc + a.q;
    if (lane == 0) {
      a.seq_lens[i] = seq_len;
      if (a.num_accepted != nullptr) {
        const int32_t na = a.num_accepted[r];
        if (a.src_off != nullptr) {
          a.src_off[r] = na - 1 > 0 ? na - 1 : 0;
          a.src_col[r] = a.state_idx[r];
        }
        if (a.acc_batch != nullptr) a.acc_batch[i] = na;
        for (int b = 0; b < a.num_builders; ++b) a.builder_acc[b][i] = na;
      }
      if (a.cap_idx != nullptr) a.cap_idx[i] = r;
    }
    for (int j = lane; j < a.q; j += 32) {
      const int64_t t = t0 + j;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      a.positions[t] = pos;
      if (a.cap_exp_idx != nullptr) a.cap_exp_idx[t] = r;

      if (seq_len > prefill) {
        if (j == 0) {
          if (nc >= prefill) a.input_ids[t] = static_cast<int32_t>(a.last_sampled[r * a.last_sampled_stride]);
        } else {
          a.input_ids[t] = static_cast<int32_t>(a.draft_tokens[r * a.draft_stride + (j - 1)]);
        }
      }

      if (a.rope_positions != nullptr) {
        const bool is_prefill = nc < prefill;
        for (int d = 0; d < a.rope_dims; ++d) {
          const int64_t p =
              is_prefill ? static_cast<int64_t>(
                               a.rope_prefill_positions[r * a.rope_prefill_stride0 + d * a.rope_prefill_stride1 + pos])
                         : pos + delta;
          a.rope_positions[d * a.rope_stride + t] = p;
        }
      }
    }
  } else {

    for (int e = lane; e < a.num_groups * a.q; e += 32) {
      const int g = e / a.q;
      const int j = e - g * a.q;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      const int64_t bs = a.block_sizes[g];
      int64_t slot = kPadSlot;
      if (a.slot_enabled[g] && r >= 0) {
        const int32_t* src = reinterpret_cast<const int32_t*>(a.src_bt[g]) + r * a.bt_strides[g];
        slot = static_cast<int64_t>(src[pos / bs]) * bs + pos % bs;
      }
      a.slot_mappings[g * a.slot_stride + t0 + j] = slot;
    }
  }
}

}

inline Args make_args(const at::Tensor& idx_cpu, int64_t n, int64_t q, const at::Tensor& num_computed,
                     const at::Tensor& prefill_len, const at::Tensor& last_sampled, const at::Tensor& draft_tokens,
                     at::Tensor& positions, at::Tensor& seq_lens, at::Tensor& input_ids, const at::Tensor& src_bt_ptrs,
                     const at::Tensor& bt_strides, const at::Tensor& block_sizes, const at::Tensor& slot_enabled,
                     at::Tensor& slot_mappings, const std::optional<at::Tensor>& rope_positions,
                     const std::optional<at::Tensor>& rope_prefill_positions,
                     const std::optional<at::Tensor>& rope_delta, const std::optional<at::Tensor>& num_accepted,
                     const std::optional<at::Tensor>& src_off, const std::optional<at::Tensor>& state_idx,
                     const std::optional<at::Tensor>& src_col, const std::optional<at::Tensor>& acc_batch,
                     at::TensorList builder_acc, const std::optional<at::Tensor>& cap_idx,
                     const std::optional<at::Tensor>& cap_exp_idx) {
  TORCH_CHECK(n >= 1 && n <= kMaxRows && q >= 1 && q <= 32, "host_graph_prep: bad n / q");
  TORCH_CHECK(!idx_cpu.is_cuda() && idx_cpu.scalar_type() == at::kLong && idx_cpu.numel() >= n, "idx must be CPU int64");
  Q36_CHECK_DTYPE(num_computed, at::kInt);
  Q36_CHECK_DTYPE(prefill_len, at::kInt);
  Q36_CHECK_DTYPE(last_sampled, at::kLong);
  Q36_CHECK_DTYPE(draft_tokens, at::kLong);
  Q36_CHECK_DTYPE(positions, at::kLong);
  Q36_CHECK_DTYPE(seq_lens, at::kInt);
  Q36_CHECK_DTYPE(input_ids, at::kInt);
  Q36_CHECK_DTYPE(block_sizes, at::kInt);
  Q36_CHECK_DTYPE(slot_enabled, at::kBool);
  Q36_CHECK_DTYPE(slot_mappings, at::kLong);
  Q36_CHECK_DTYPE(bt_strides, at::kLong);
  TORCH_CHECK(q - 1 <= draft_tokens.size(1) || q == 1, "more drafts than draft_tokens columns");
  TORCH_CHECK(n * q <= positions.numel() && n * q <= slot_mappings.size(1), "n * q exceeds the input buffers");
  TORCH_CHECK(slot_mappings.stride(1) == 1, "unexpected slot-mapping stride");
  TORCH_CHECK(static_cast<int64_t>(builder_acc.size()) <= kMaxBuilders, "too many builder buffers");
  Args a{};
  a.n = static_cast<int>(n);
  a.q = static_cast<int>(q);
  const int64_t* idx = idx_cpu.data_ptr<int64_t>();
  const int64_t max_reqs = num_computed.numel();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(idx[i] >= 0 && idx[i] < max_reqs, "host_graph_prep: bad request slot");
    a.idx[i] = static_cast<int32_t>(idx[i]);
  }
  a.num_computed = num_computed.data_ptr<int32_t>();
  a.prefill_len = prefill_len.data_ptr<int32_t>();
  a.last_sampled = last_sampled.data_ptr<int64_t>();
  a.last_sampled_stride = last_sampled.stride(0);
  a.draft_tokens = draft_tokens.data_ptr<int64_t>();
  a.draft_stride = draft_tokens.dim() > 1 ? draft_tokens.stride(0) : 0;
  a.positions = positions.data_ptr<int64_t>();
  a.seq_lens = seq_lens.data_ptr<int32_t>();
  a.input_ids = input_ids.data_ptr<int32_t>();
  a.num_groups = static_cast<int>(src_bt_ptrs.numel());
  a.src_bt = reinterpret_cast<const uint64_t*>(src_bt_ptrs.data_ptr());
  a.bt_strides = bt_strides.data_ptr<int64_t>();
  a.block_sizes = block_sizes.data_ptr<int32_t>();
  a.slot_enabled = slot_enabled.data_ptr<bool>();
  a.slot_mappings = slot_mappings.data_ptr<int64_t>();
  a.slot_stride = slot_mappings.stride(0);
  if (rope_positions.has_value()) {
    TORCH_CHECK(rope_prefill_positions.has_value() && rope_delta.has_value(), "M-RoPE needs all three tensors");
    Q36_CHECK_DTYPE((*rope_positions), at::kLong);
    Q36_CHECK_DTYPE((*rope_prefill_positions), at::kInt);
    Q36_CHECK_DTYPE((*rope_delta), at::kInt);
    a.rope_positions = rope_positions->data_ptr<int64_t>();
    a.rope_stride = rope_positions->stride(0);
    a.rope_dims = static_cast<int>(rope_positions->size(0));
    a.rope_prefill_positions = rope_prefill_positions->data_ptr<int32_t>();
    a.rope_prefill_stride1 = rope_prefill_positions->size(1);
    a.rope_prefill_stride0 = a.rope_prefill_stride1 * a.rope_dims;
    a.rope_delta = rope_delta->data_ptr<int32_t>();
  }
  if (num_accepted.has_value()) {
    Q36_CHECK_DTYPE((*num_accepted), at::kInt);
    a.num_accepted = num_accepted->data_ptr<int32_t>();
    if (src_off.has_value()) {
      Q36_CHECK_DTYPE((*src_off), at::kInt);
      TORCH_CHECK(state_idx.has_value() && src_col.has_value(), "src_off needs state_idx and src_col");
      Q36_CHECK_DTYPE((*state_idx), at::kInt);
      Q36_CHECK_DTYPE((*src_col), at::kInt);
      a.src_off = src_off->data_ptr<int32_t>();
      a.state_idx = state_idx->data_ptr<int32_t>();
      a.src_col = src_col->data_ptr<int32_t>();
    }
    if (acc_batch.has_value()) {
      Q36_CHECK_DTYPE((*acc_batch), at::kInt);
      TORCH_CHECK(acc_batch->numel() >= n, "accepted batch buffer shorter than n");
      a.acc_batch = acc_batch->data_ptr<int32_t>();
    }
    a.num_builders = static_cast<int>(builder_acc.size());
    for (int b = 0; b < a.num_builders; ++b) {
      Q36_CHECK_DTYPE(builder_acc[b], at::kInt);
      TORCH_CHECK(builder_acc[b].numel() >= n, "builder accepted buffer shorter than n");
      a.builder_acc[b] = builder_acc[b].data_ptr<int32_t>();
    }
  }
  if (cap_idx.has_value()) {
    Q36_CHECK_DTYPE((*cap_idx), at::kLong);
    TORCH_CHECK(cap_idx->numel() >= n, "captured idx_mapping shorter than n");
    a.cap_idx = cap_idx->data_ptr<int64_t>();
  }
  if (cap_exp_idx.has_value()) {
    Q36_CHECK_DTYPE((*cap_exp_idx), at::kLong);
    TORCH_CHECK(cap_exp_idx->numel() >= n * q, "captured expanded_idx_mapping shorter than n * q");
    a.cap_exp_idx = cap_exp_idx->data_ptr<int64_t>();
  }
  return a;
}

}
