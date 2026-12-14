// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int kAdvMaxGroups = 8;
struct Q36SampleAdvance {
  int step = -1;
  int k = 0;
  int hidden = 0;
  const void* hidden_src = nullptr;
  int64_t hidden_src_ld = 0;
  void* hidden_dst = nullptr;
  int64_t hidden_dst_ld = 0;
  int64_t* drafts = nullptr;
  int64_t drafts_ld = 0;
  int32_t* input_ids = nullptr;
  int64_t* positions = nullptr;
  int32_t* seq_lens = nullptr;
  int64_t* sample_src = nullptr;
  int64_t* step_counter = nullptr;
  const int32_t* max_model_len = nullptr;
  int64_t* slots = nullptr;
  int64_t slots_ld = 0;
  const int64_t* meta = nullptr;
  int64_t meta_ld = 0;
  int groups = 0;
};

struct Q36SampleLaunchArgs {
  const void* logits = nullptr;
  int64_t logits_stride = 0;
  int vocab = 0;
  int num_reqs = 0;
  int num_rows = 0;
  int max_rows = 1;
  int max_slots = 0;
  const int32_t* cu_rows = nullptr;

  const int64_t* row_slot = nullptr;
  const int32_t* row_pos = nullptr;
  const int64_t* slots = nullptr;
  const int64_t* positions = nullptr;

  const void* drafts = nullptr;
  bool drafts32 = false;
  int64_t draft_stride = 1;
  int64_t draft_row_stride = 0;

  const int64_t* draft_step = nullptr;
  bool pdl = false;

  int prep_mode = 0;

  const float* temperature = nullptr;
  const int32_t* top_k = nullptr;
  const float* top_p = nullptr;
  const float* presence_penalty = nullptr;
  const float* repetition_penalty = nullptr;
  const int64_t* seeds = nullptr;
  const int32_t* prompt_bits = nullptr;
  const int32_t* output_bits = nullptr;
  int64_t prompt_stride = 0;
  int64_t output_stride = 0;

  int32_t* q_n = nullptr;
  int32_t* q_ids = nullptr;
  float* q_val = nullptr;
  float* q_lse = nullptr;
  int64_t q_num_steps = 0;

  const int32_t* seq_lens = nullptr;
  const int32_t* prefill_len = nullptr;

  const int32_t* tok_ids = nullptr;
  const int64_t* tok_pos = nullptr;
  const int64_t* logit_idx = nullptr;

  int64_t* sampled = nullptr;
  int32_t* num_sampled = nullptr;
  int32_t* num_rejected = nullptr;
  int64_t* draft_out = nullptr;

  int64_t draft_out_stride = 1;
  int draft_q36_max_rows = 0;

  const void* rider_src = nullptr;
  int64_t rider_src_ld = 0;
  void* rider_dst = nullptr;
  int64_t rider_dst_ld = 0;
  int rider_h = 0;
  int64_t* rider_req = nullptr;
  int64_t rider_req_ld = 0;
  Q36SampleAdvance adv;
};

size_t q36_sample_workspace_bytes(const Q36SampleLaunchArgs& args);
cudaError_t q36_sample_verify_launch(const Q36SampleLaunchArgs& args, void* workspace, cudaStream_t stream);
cudaError_t q36_sample_draft_launch(const Q36SampleLaunchArgs& args, void* workspace, cudaStream_t stream);

struct Q36SampleKernelInfo {
  const char* name;
  int registers;
  int local_bytes;
  int static_smem;
};
int q36_sample_kernel_info(Q36SampleKernelInfo* out, int max);

void q36_sample_timing_reset();
void q36_sample_timing_read(unsigned long long* out);
