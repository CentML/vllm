// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include "q36_ops/common.h"

namespace {

template <bool kVec>
__global__ void export_conv_kernel(__nv_bfloat16* __restrict__ conv, int64_t s0, int64_t s1, int64_t s2,
                                   const __nv_bfloat16* __restrict__ x, int64_t ldx, const int32_t* __restrict__ cu,
                                   const int32_t* __restrict__ offsets, const int32_t* __restrict__ blocks,
                                   int64_t width, int state_len, int32_t null_block) {
  const int row = blockIdx.x / state_len;
  const int h = blockIdx.x % state_len;
  const int32_t b = blocks[row];
  const int32_t o = offsets[row];
  if (b == null_block || o <= 0 || o < state_len) return;
  const int64_t tok = static_cast<int64_t>(cu[row]) + o - state_len + h;
  const __nv_bfloat16* src = x + tok * ldx;
  __nv_bfloat16* dst = conv + static_cast<int64_t>(b) * s0 + h * s2;
  if constexpr (kVec) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (int64_t i = threadIdx.x; i < width / 8; i += blockDim.x) d[i] = s[i];
  } else {
    for (int64_t w = threadIdx.x; w < width; w += blockDim.x) dst[w * s1] = src[w];
  }
}

void mixed_gdn_export_conv(at::Tensor& conv_state, const at::Tensor& x, const at::Tensor& cu_seqlens,
                           const at::Tensor& offsets, const at::Tensor& blocks, int64_t null_block,
                           int64_t state_len_arg) {
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16,
              "mixed_gdn_export_conv: bf16 conv state and inputs");
  TORCH_CHECK(conv_state.dim() == 3 && x.dim() == 2 && x.stride(1) == 1, "mixed_gdn_export_conv: shapes");
  const int64_t width = conv_state.size(1);
  const int state_len = static_cast<int>(state_len_arg);
  TORCH_CHECK(state_len > 0 && state_len <= conv_state.size(2), "mixed_gdn_export_conv: state_len");
  TORCH_CHECK(x.size(1) >= width, "mixed_gdn_export_conv: x narrower than the conv state");
  for (const at::Tensor* t : {&cu_seqlens, &offsets, &blocks}) {
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->is_cuda(), "mixed_gdn_export_conv: int32");
  }
  const int64_t rows = offsets.size(0);
  TORCH_CHECK(blocks.size(0) == rows && cu_seqlens.size(0) >= rows + 1, "mixed_gdn_export_conv: row counts");
  if (rows == 0) return;
  const at::cuda::OptionalCUDAGuard guard(x.device());
  const bool vec = conv_state.stride(1) == 1 && width % 8 == 0 && x.stride(0) % 8 == 0 &&
                   conv_state.stride(2) % 8 == 0 && conv_state.stride(0) % 8 == 0 &&
                   reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(conv_state.data_ptr()) % 16 == 0;
  const dim3 grid(static_cast<unsigned>(rows * state_len));
  auto* conv = reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr());
  auto* src = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto stream = q36_ops::stream_for(x);
  if (vec) {
    export_conv_kernel<true><<<grid, 256, 0, stream>>>(
        conv, conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), src, x.stride(0),
        cu_seqlens.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), blocks.data_ptr<int32_t>(), width, state_len,
        static_cast<int32_t>(null_block));
  } else {
    export_conv_kernel<false><<<grid, 256, 0, stream>>>(
        conv, conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), src, x.stride(0),
        cu_seqlens.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), blocks.data_ptr<int32_t>(), width, state_len,
        static_cast<int32_t>(null_block));
  }
  Q36_CUDA_CHECK(cudaGetLastError());
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "mixed_gdn_export_conv(Tensor(a!) conv_state, Tensor x, Tensor cu_seqlens, Tensor offsets, Tensor blocks, "
      "int null_block, int state_len) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("mixed_gdn_export_conv", &mixed_gdn_export_conv); }
