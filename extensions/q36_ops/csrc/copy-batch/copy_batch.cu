// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"
#include "q36_ops/pdl.cuh"

namespace {

constexpr int kRegions = 256;
constexpr int kSets = 256;
constexpr int kThreads = 256;
constexpr int kUnroll = 4;
constexpr int64_t kPiece = int64_t(kThreads) * kUnroll * 16 * 4;

struct CopyArgs {
  const uint4* src[kRegions];
  uint4* dst[kRegions];
  int64_t n16[kRegions];
  int32_t first[kRegions + 1];
  int32_t* set_ptr[kSets];
  int32_t set_val[kSets];
  int32_t n;
  int32_t m;
};

__global__ void __launch_bounds__(kThreads) copy_batch_kernel(const __grid_constant__ CopyArgs a) {
  q36_ops::pdl_wait_trigger();
  const int b = blockIdx.x;
  if (b >= a.first[a.n]) {
    if (threadIdx.x < a.m) *a.set_ptr[threadIdx.x] = a.set_val[threadIdx.x];
    return;
  }
  int lo = 0, hi = a.n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (a.first[mid] <= b)
      lo = mid;
    else
      hi = mid - 1;
  }
  const int64_t base = int64_t(b - a.first[lo]) * (kPiece / 16);
  const int64_t end = min(base + kPiece / 16, a.n16[lo]);
  const uint4* s = a.src[lo];
  uint4* d = a.dst[lo];
  for (int64_t i0 = base + threadIdx.x; i0 < end; i0 += int64_t(kThreads) * kUnroll) {
    uint4 v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int64_t i = i0 + int64_t(u) * kThreads;
      if (i < end) v[u] = __ldcs(s + i);
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int64_t i = i0 + int64_t(u) * kThreads;
      if (i < end) d[i] = v[u];
    }
  }
}

void copy_batch(const at::Tensor& regions, const at::Tensor& sets, const at::Tensor& anchor) {
  TORCH_CHECK(regions.device().is_cpu() && regions.scalar_type() == at::kLong && regions.is_contiguous() &&
                  regions.dim() == 2 && regions.size(1) == 3,
              "copy_batch: regions must be a contiguous CPU int64 [n, 3] tensor");
  TORCH_CHECK(sets.device().is_cpu() && sets.scalar_type() == at::kLong && sets.is_contiguous() && sets.dim() == 2 &&
                  sets.size(1) == 2,
              "copy_batch: sets must be a contiguous CPU int64 [m, 2] tensor");
  TORCH_CHECK(anchor.is_cuda(), "copy_batch: anchor must be a CUDA tensor");
  const int64_t n = regions.size(0);
  const int64_t m = sets.size(0);
  TORCH_CHECK(m <= kSets, "copy_batch: at most ", kSets, " scalar sets per call, got ", m);
  const int64_t* r = regions.data_ptr<int64_t>();
  for (int64_t i = 0; i < n; ++i) {
    const int64_t dst = r[3 * i], src = r[3 * i + 1], bytes = r[3 * i + 2];
    TORCH_CHECK(bytes >= 0 && bytes % 16 == 0, "copy_batch: region ", i, ": bytes ", bytes, " not a multiple of 16");
    TORCH_CHECK(bytes == 0 || (dst != 0 && src != 0 && dst % 16 == 0 && src % 16 == 0), "copy_batch: region ", i,
                ": addresses must be non-null and 16-byte aligned");
  }
  const int64_t* sp = sets.data_ptr<int64_t>();
  for (int64_t j = 0; j < m; ++j) {
    TORCH_CHECK(sp[2 * j] != 0 && sp[2 * j] % 4 == 0, "copy_batch: set ", j, ": address must be int32-aligned");
  }
  const at::cuda::OptionalCUDAGuard guard(anchor.device());
  const cudaStream_t stream = q36_ops::stream_for(anchor);
  int64_t next = 0;
  bool sets_done = m == 0;
  while (next < n || !sets_done) {
    CopyArgs a;
    std::memset(&a, 0, sizeof(a));
    int64_t ctas = 0;
    while (next < n && a.n < kRegions) {
      const int64_t bytes = r[3 * next + 2];
      if (bytes > 0) {
        a.src[a.n] = reinterpret_cast<const uint4*>(r[3 * next + 1]);
        a.dst[a.n] = reinterpret_cast<uint4*>(r[3 * next]);
        a.n16[a.n] = bytes / 16;
        a.first[a.n] = static_cast<int32_t>(ctas);
        ctas += (bytes + kPiece - 1) / kPiece;
        ++a.n;
      }
      ++next;
    }
    a.first[a.n] = static_cast<int32_t>(ctas);
    TORCH_CHECK(ctas < (int64_t(1) << 31) - 1, "copy_batch: too many CTAs in one launch");
    if (!sets_done) {
      for (int64_t j = 0; j < m; ++j) {
        a.set_ptr[j] = reinterpret_cast<int32_t*>(sp[2 * j]);
        a.set_val[j] = static_cast<int32_t>(sp[2 * j + 1]);
      }
      a.m = static_cast<int32_t>(m);
      sets_done = true;
      ctas += 1;
    }
    if (ctas == 0) continue;
    Q36_CUDA_CHECK(q36_ops::Launch::pdl(dim3(static_cast<unsigned>(ctas)), dim3(kThreads), 0, stream)(
        copy_batch_kernel, a));
  }
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) { m.def("copy_batch(Tensor regions, Tensor sets, Tensor anchor) -> ()"); }

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("copy_batch", &copy_batch); }
