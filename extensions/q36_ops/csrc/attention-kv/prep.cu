// SPDX-License-Identifier: Apache-2.0

#include "attn_common.cuh"
#include "dl_internal.cuh"
#include "attn/attn_prep.cu"

namespace {

template <int TPB, bool KV4, bool K8>
__global__ void __launch_bounds__(kWarps * 32)
    attn_prep_slots_kernel(const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride, const __nv_bfloat16* __restrict__ q_w,
                           const __nv_bfloat16* __restrict__ k_w, const int64_t* __restrict__ positions,
                           const int64_t* __restrict__ slots, uint8_t* __restrict__ kv_cache, int64_t page_bytes,
                           uint8_t* __restrict__ q_out, int num_tokens, uint8_t* __restrict__ v4_cache,
                           int64_t v4_page_bytes, uint8_t* __restrict__ img, const int64_t* __restrict__ img_slots) {
  __shared__ float s_cos[TPB][kRotHalf], s_sin[TPB][kRotHalf];
  const int t0 = blockIdx.x * TPB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_q = warp < kNumQHeads;
  const bool is_v = warp >= kNumQHeads + kNumKvHeads;
  const int head = is_q ? warp : (warp - kNumQHeads) % kNumKvHeads;
  const int col = (is_q ? head * 2 * kHeadDim : (is_v ? kVOffset : kKOffset) + head * kHeadDim) + lane * 8;

  float x[TPB][8], w[8];
  if (!is_v) load8((is_q ? q_w : k_w) + lane * 8, w);
  int pos[TPB];
#pragma unroll
  for (int k = 0; k < TPB; ++k) pos[k] = t0 + k < num_tokens ? static_cast<int>(__ldcg(positions + t0 + k)) : 0;

  if (warp == 0) {
    const float inv_freq = 1.0f / powf(kRopeTheta, static_cast<float>(2 * lane) / (2 * kRotHalf));
#pragma unroll
    for (int k = 0; k < TPB; ++k) {
      float s, c;
      q36k::sincosf_nofp64(static_cast<float>(pos[k]) * inv_freq, &s, &c);
      s_cos[k][lane] = q36k::bf16_round(c);
      s_sin[k][lane] = q36k::bf16_round(s);
    }
  }

  uint8_t* kv_dst[TPB];
  uint8_t* v4_dst[TPB];
  uint8_t* img_dst[TPB];
  int row[TPB];
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    kv_dst[k] = nullptr;
    v4_dst[k] = nullptr;
    img_dst[k] = nullptr;
    row[k] = 0;
    if (!is_q && t0 + k < num_tokens) {
      const int64_t slot = __ldcg(slots + t0 + k);
      if (slot >= 0) {
        const int64_t page = slot / kPageSize;
        row[k] = static_cast<int>(slot % kPageSize);
        if constexpr (K8) {
          kv_dst[k] = kv_cache + page * page_bytes + (head * kPageSize + row[k]) * kHeadDim;
          if (is_v) v4_dst[k] = v4_cache + page * v4_page_bytes + head * Q36K_ATTN_V4PT_HEAD_BYTES;
          if (img) {
            const int64_t is = __ldcg(img_slots + t0 + k);
            if (is >= 0)
              img_dst[k] = img + (((is / kPageSize) * kNumKvHeads + head) * kPageSize + is % kPageSize) * (2 * kHeadDim);
          }
        } else if constexpr (KV4) {
          kv_dst[k] = kv_cache + page * page_bytes + head * Q36K_ATTN_KV4_HEAD_BYTES;
        } else {
          kv_dst[k] = kv_cache + page * page_bytes + ((head * kPageSize) + row[k]) * (2 * kHeadDim);
          if (is_v && v4_cache) v4_dst[k] = v4_cache + page * v4_page_bytes + head * Q36K_ATTN_V4PT_HEAD_BYTES;
        }
      }
    }
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    if (t0 + k < num_tokens) load8(qkv + static_cast<int64_t>(t0 + k) * qkv_stride + col, x[k]);
  }

  if (!is_v) {
#pragma unroll
    for (int k = 0; k < TPB; ++k) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[k][i] * x[k][i];
      ss = q36k::warp_sum(ss);
      const float inv_rms = rsqrtf(ss / kHeadDim + kEps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[k][i] = q36k::bf16_round(x[k][i] * inv_rms * (w[i] + 1.0f));
    }
  }
  __syncthreads();

#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    if (t0 + k >= num_tokens) break;
    if (is_v) {
      if constexpr (K8) {
        if (v4_dst[k]) store_v4pt(v4_dst[k], row[k], lane, x[k]);
        if (img_dst[k]) *reinterpret_cast<uint2*>(img_dst[k] + kHeadDim + lane * 8) = to_e4m3x8(x[k]);
      } else if (kv_dst[k]) {
        if constexpr (KV4)
          store_kv4(kv_dst[k], row[k], true, lane, x[k]);
        else
          *reinterpret_cast<uint2*>(kv_dst[k] + kHeadDim + lane * 8) = to_e4m3x8(x[k]);
        if (v4_dst[k]) store_v4pt(v4_dst[k], row[k], lane, x[k]);
      }
      continue;
    }
    float partner[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, x[k][i], 4);
    if (lane < 8) {
      const bool first_half = lane < 4;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int f = (lane & 3) * 8 + i;
        const float c = s_cos[k][f], s = s_sin[k][f];
        x[k][i] = first_half ? q36k::bf16_round(x[k][i] * c - partner[i] * s)
                             : q36k::bf16_round(x[k][i] * c + partner[i] * s);
      }
    }
    if (is_q) {
      *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(t0 + k) * kNumQHeads + head) * kHeadDim + lane * 8) =
          to_e4m3x8(x[k]);
    } else if (kv_dst[k]) {
      if constexpr (K8) {
        const uint2 e = to_e4m3x8(x[k]);
        *reinterpret_cast<uint2*>(kv_dst[k] + lane * 8) = e;
        if (img_dst[k]) *reinterpret_cast<uint2*>(img_dst[k] + lane * 8) = e;
      } else if constexpr (KV4) {
        store_kv4(kv_dst[k], row[k], false, lane, x[k]);
      } else {
        *reinterpret_cast<uint2*>(kv_dst[k] + lane * 8) = to_e4m3x8(x[k]);
      }
    }
  }
}

__global__ void attn_gate_rows_kernel(__nv_bfloat16* __restrict__ out, int64_t out_stride,
                                      const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride, int64_t n_vec) {
  q36k::pdl_wait_trigger();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec) return;
  const int64_t t = i / (Q36K_ATTN_OUT_DIM / 8);
  const int c = static_cast<int>(i % (Q36K_ATTN_OUT_DIM / 8)) * 8;
  const int h = c / kHeadDim, d = c % kHeadDim;
  float o[8], g[8];
  load8(out + t * out_stride + c, o);
  load8(qkv + t * qkv_stride + h * 2 * kHeadDim + kHeadDim + d, g);
  uint4 res;
  __nv_bfloat162* r = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = o[2 * j] / (1.0f + __expf(-g[2 * j]));
    const float b = o[2 * j + 1] / (1.0f + __expf(-g[2 * j + 1]));
    r[j] = __floats2bfloat162_rn(a, b);
  }
  *reinterpret_cast<uint4*>(out + t * out_stride + c) = res;
}

template <int TPB, bool KV4, bool K8>
void launch_prep(cudaStream_t st, bool pdl, int num_tokens, const at::Tensor& qkv, const at::Tensor& q_w,
                 const at::Tensor& k_w, const at::Tensor& positions, const at::Tensor& slots, uint8_t* kv,
                 int64_t page_bytes, uint8_t* q_out, uint8_t* v4, int64_t v4_page_bytes, uint8_t* img,
                 const int64_t* img_slots) {
  const int grid = (num_tokens + TPB - 1) / TPB;
  Q36_CUDA_CHECK(q36_attn::launch(
      attn_prep_slots_kernel<TPB, KV4, K8>, dim3(grid), dim3(kWarps * 32), 0, st, pdl,
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(q_w.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(k_w.data_ptr()),
      positions.data_ptr<int64_t>(), slots.data_ptr<int64_t>(), kv, page_bytes, q_out, num_tokens, v4, v4_page_bytes,
      img, img_slots));
}

void attn_prep(const at::Tensor& qkv, const at::Tensor& q_w, const at::Tensor& k_w, const at::Tensor& positions,
               const at::Tensor& slot_mapping, const at::Tensor& kv_cache, const at::Tensor& q_out, int64_t num_tokens,
               int64_t kv_format, int64_t page_bytes, const std::optional<at::Tensor>& v4_cache,
               int64_t v4_page_bytes, const std::optional<at::Tensor>& img,
               const std::optional<at::Tensor>& img_slots, int64_t tpb4_min, bool pdl) {
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.stride(1) == 1 &&
                  qkv.size(1) >= Q36K_ATTN_QKV_DIM,
              "qkv: bf16 [T, 9216] rows");
  TORCH_CHECK(qkv.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0, "qkv 16-B rows");
  TORCH_CHECK(q_w.numel() == kHeadDim && k_w.numel() == kHeadDim && q_w.scalar_type() == at::kBFloat16 &&
                  k_w.scalar_type() == at::kBFloat16,
              "q_w / k_w: bf16 [256]");
  TORCH_CHECK(positions.scalar_type() == at::kLong && slot_mapping.scalar_type() == at::kLong, "int64 positions/slots");
  TORCH_CHECK(positions.numel() >= num_tokens && slot_mapping.numel() >= num_tokens, "positions/slots too short");
  TORCH_CHECK(q_out.numel() >= num_tokens * kNumQHeads * kHeadDim && q_out.element_size() == 1 && q_out.is_contiguous(),
              "q_out: e4m3 [T, 16, 256]");
  if (num_tokens <= 0) return;
  const at::cuda::OptionalCUDAGuard guard(qkv.device());
  const cudaStream_t st = q36_ops::stream_for(qkv);
  uint8_t* kv = q36_attn::u8m(kv_cache);
  uint8_t* v4 = v4_cache ? q36_attn::u8m(*v4_cache) : nullptr;
  uint8_t* qo = q36_attn::u8m(q_out);
  const bool tpb4 = tpb4_min > 0 && num_tokens >= tpb4_min;
  const int n = static_cast<int>(num_tokens);
  if (v4_page_bytes <= 0) v4_page_bytes = Q36K_ATTN_V4PT_PAGE_BYTES;
  TORCH_CHECK(v4_page_bytes >= Q36K_ATTN_V4PT_PAGE_BYTES && v4_page_bytes % 16 == 0, "FP4-V pages >= 33792 B, 16-B multiple");
  if (kv_format == 0) {
    TORCH_CHECK(page_bytes >= 2 * kPageSize * 2 * kHeadDim, "FP8 pages of >= 128 KiB");
    if (tpb4)
      launch_prep<4, false, false>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, v4,
                                   v4_page_bytes, nullptr, nullptr);
    else
      launch_prep<1, false, false>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, v4,
                                   v4_page_bytes, nullptr, nullptr);
  } else if (kv_format == 1) {
    TORCH_CHECK(page_bytes >= (2 * Q36K_ATTN_KV4_HEAD_BYTES) && page_bytes % 16 == 0, "KV4 pages >= 73728 B, 16-B multiple");
    if (tpb4)
      launch_prep<4, true, false>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, nullptr,
                                  v4_page_bytes, nullptr, nullptr);
    else
      launch_prep<1, true, false>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, nullptr,
                                  v4_page_bytes, nullptr, nullptr);
  } else if (kv_format == 2) {
    TORCH_CHECK(v4 != nullptr, "single store: v4_cache required");
    if (page_bytes <= 0) page_bytes = Q36K_ATTN_K8_PAGE_BYTES;
    TORCH_CHECK(page_bytes >= Q36K_ATTN_K8_PAGE_BYTES && page_bytes % 16 == 0, "K pages >= 65536 B, 16-B multiple");
    uint8_t* im = img ? q36_attn::u8m(*img) : nullptr;
    const int64_t* ims = img_slots ? img_slots->data_ptr<int64_t>() : nullptr;
    TORCH_CHECK(!im || ims, "img needs img_slots");
    TORCH_CHECK(!im || (img_slots->scalar_type() == at::kLong && img_slots->numel() >= num_tokens),
                "img_slots: int64, at least num_tokens entries");
    if (tpb4)
      launch_prep<4, false, true>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, v4,
                                  v4_page_bytes, im, ims);
    else
      launch_prep<1, false, true>(st, pdl, n, qkv, q_w, k_w, positions, slot_mapping, kv, page_bytes, qo, v4,
                                  v4_page_bytes, im, ims);
  } else {
    TORCH_CHECK(false, "kv_format 0 (fp8), 1 (nvfp4), 2 (k8v4 single)");
  }
}

void attn_image_k8v4(const at::Tensor& img, const at::Tensor& img_pt, const at::Tensor& k_cache,
                     const at::Tensor& v4_cache, const at::Tensor& page_table, const at::Tensor& kv_lens,
                     const at::Tensor& cu_seqlens_q, int64_t first_seq, int64_t num_seqs, int64_t max_pages,
                     int64_t k_page_bytes, int64_t v4_page_bytes, bool pdl) {
  TORCH_CHECK(page_table.stride(0) == img_pt.stride(0), "image and pool page tables share a row stride");
  TORCH_CHECK(page_table.scalar_type() == at::kInt && img_pt.scalar_type() == at::kInt, "int32 page tables");
  TORCH_CHECK(kv_lens.scalar_type() == at::kInt && cu_seqlens_q.scalar_type() == at::kInt, "int32 kv_lens / cu_q");
  if (k_page_bytes <= 0) k_page_bytes = Q36K_ATTN_K8_PAGE_BYTES;
  if (v4_page_bytes <= 0) v4_page_bytes = Q36K_ATTN_V4PT_PAGE_BYTES;
  TORCH_CHECK(k_page_bytes % 16 == 0 && v4_page_bytes % 16 == 0, "16-B page strides");
  if (num_seqs - first_seq <= 0 || max_pages <= 0) return;
  const at::cuda::OptionalCUDAGuard guard(img.device());
  const dim3 grid(static_cast<unsigned>(max_pages), static_cast<unsigned>(num_seqs - first_seq), kNumKvHeads);
  Q36_CUDA_CHECK(q36_attn::launch(attn_image_k8v4_kernel, grid, dim3(kImgThreads), 0, q36_ops::stream_for(img), pdl,
                                  q36_attn::u8m(img), img_pt.data_ptr<int32_t>(), q36_attn::u8(k_cache),
                                  q36_attn::u8(v4_cache), page_table.data_ptr<int32_t>(), page_table.stride(0),
                                  kv_lens.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
                                  static_cast<int>(first_seq), k_page_bytes, v4_page_bytes));
}

constexpr int kMetaThreads = 1024;
__global__ void __launch_bounds__(kMetaThreads)
    attn_k8v4_image_meta_kernel(int32_t* __restrict__ img_pt, int64_t pt_stride, int64_t* __restrict__ img_slots,
                                int64_t num_slots, const int32_t* __restrict__ kv_lens,
                                const int32_t* __restrict__ cu_q, int first_seq, int num_seqs, int64_t cap_pages) {
  __shared__ int64_t s_start[kMetaThreads + 1];
  __shared__ int32_t s_cu[kMetaThreads + 1];
  __shared__ int32_t s_kv[kMetaThreads];
  __shared__ int64_t s_warp[kMetaThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = num_seqs - first_seq;
  q36k::pdl_wait();
  q36k::pdl_trigger();
  int64_t pages = 0;
  if (tid < n) {
    s_kv[tid] = __ldcg(kv_lens + first_seq + tid);
    pages = (s_kv[tid] + kPageSize - 1) / kPageSize;
  }
  if (tid <= n) s_cu[tid] = __ldcg(cu_q + first_seq + tid);

  int64_t x = pages;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int64_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int64_t w = s_warp[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int64_t y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    s_warp[lane] = w;
  }
  __syncthreads();
  const int64_t incl = x + (warp > 0 ? s_warp[warp - 1] : 0);
  if (tid < n) s_start[tid] = incl - pages;
  if (tid == n - 1 || (n == 0 && tid == 0)) s_start[n] = n > 0 ? incl : 0;
  __syncthreads();

  for (int r = warp; r < n; r += kMetaThreads / 32) {
    const int64_t st = s_start[r], np = s_start[r + 1] - st;
    if (st + np > cap_pages) continue;
    int32_t* row = img_pt + static_cast<int64_t>(first_seq + r) * pt_stride;
    for (int64_t j = lane; j < np; j += 32) row[j] = static_cast<int32_t>(st + j);
  }

  const int32_t t0 = s_cu[0], t1 = n > 0 ? s_cu[n] : t0;
  for (int64_t t = tid; t < num_slots; t += kMetaThreads) {
    int64_t v = -1;
    if (t >= t0 && t < t1) {
      int lo = 0, hi = n - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (s_cu[mid] <= t) lo = mid; else hi = mid - 1;
      }
      const int64_t st = s_start[lo];
      if (st + (s_start[lo + 1] - st) <= cap_pages)
        v = st * kPageSize + s_kv[lo] - (s_cu[lo + 1] - s_cu[lo]) + (t - s_cu[lo]);
    }
    img_slots[t] = v;
  }
}

void attn_k8v4_image_meta(const at::Tensor& img_pt, const at::Tensor& img_slots, const at::Tensor& kv_lens,
                          const at::Tensor& cu_q, int64_t first_seq, int64_t num_seqs, int64_t cap_pages, bool pdl) {
  TORCH_CHECK(img_pt.scalar_type() == at::kInt && img_pt.dim() == 2 && img_pt.stride(1) == 1, "img_pt int32 rows");
  TORCH_CHECK(img_slots.scalar_type() == at::kLong && img_slots.is_contiguous(), "img_slots int64");
  TORCH_CHECK(kv_lens.scalar_type() == at::kInt && cu_q.scalar_type() == at::kInt, "int32 kv_lens / cu_q");
  TORCH_CHECK(first_seq >= 0 && num_seqs >= first_seq && num_seqs - first_seq <= kMetaThreads, "at most ",
              kMetaThreads, " prefill rows");
  TORCH_CHECK(num_seqs <= img_pt.size(0), "img_pt rows");
  const at::cuda::OptionalCUDAGuard guard(img_slots.device());
  Q36_CUDA_CHECK(q36_attn::launch(attn_k8v4_image_meta_kernel, dim3(1), dim3(kMetaThreads), 0,
                                  q36_ops::stream_for(img_slots), pdl, img_pt.data_ptr<int32_t>(), img_pt.stride(0),
                                  img_slots.data_ptr<int64_t>(), img_slots.numel(), kv_lens.data_ptr<int32_t>(),
                                  cu_q.data_ptr<int32_t>(), static_cast<int>(first_seq), static_cast<int>(num_seqs),
                                  cap_pages));
}

void attn_gate(const at::Tensor& out, const at::Tensor& qkv, int64_t num_tokens, bool pdl) {
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && qkv.scalar_type() == at::kBFloat16, "bf16");
  TORCH_CHECK(out.stride(-1) == 1 && qkv.stride(-1) == 1 && out.size(-1) == Q36K_ATTN_OUT_DIM, "rows");
  if (num_tokens <= 0) return;
  const at::cuda::OptionalCUDAGuard guard(out.device());
  const int64_t n_vec = num_tokens * (Q36K_ATTN_OUT_DIM / 8);
  Q36_CUDA_CHECK(q36_attn::launch(attn_gate_rows_kernel, dim3(static_cast<unsigned>((n_vec + 255) / 256)), dim3(256),
                                  0, q36_ops::stream_for(out), pdl,
                                  reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0),
                                  reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), n_vec));
}

}

namespace q36_attn {
void launch_image_k8v4_impl(const at::Tensor& img, const at::Tensor& img_pt, const at::Tensor& k_cache,
                            const at::Tensor& v4_cache, const at::Tensor& page_table, const at::Tensor& kv_lens,
                            const at::Tensor& cu_seqlens_q, int64_t first_seq, int64_t num_seqs, int64_t max_pages,
                            int64_t k_page_bytes, int64_t v4_page_bytes, bool pdl) {
  attn_image_k8v4(img, img_pt, k_cache, v4_cache, page_table, kv_lens, cu_seqlens_q, first_seq, num_seqs, max_pages,
                  k_page_bytes, v4_page_bytes, pdl);
}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("attn_prep", &attn_prep);
  m.impl("attn_image_k8v4", &attn_image_k8v4);
  m.impl("attn_k8v4_image_meta", &attn_k8v4_image_meta);
  m.impl("attn_gate", &attn_gate);
}
