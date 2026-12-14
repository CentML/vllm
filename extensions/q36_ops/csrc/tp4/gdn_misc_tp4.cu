// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"
#include "vendor/gdn/gdn_misc.cu"

namespace q36_ops::tp4_gdn {
namespace {

namespace qg = q36k::gdn;

void gdn_prepare_layer(at::Tensor& params, const at::Tensor& conv_w, const at::Tensor& a_log,
                       const at::Tensor& dt_bias, const at::Tensor& norm_w) {
  TORCH_CHECK(params.scalar_type() == at::kByte && params.is_contiguous() &&
                  params.numel() >= static_cast<int64_t>(qg::kParBytes) &&
                  reinterpret_cast<uintptr_t>(params.data_ptr()) % 16 == 0,
              "params: u8 [66304], 16-B aligned");
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{&conv_w, &a_log, &dt_bias, &norm_w}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(),
                "prepare_layer inputs: contiguous bf16");
  }
  TORCH_CHECK(conv_w.numel() == qg::kConvDim * 4 && a_log.numel() == qg::kHV && dt_bias.numel() == qg::kHV &&
                  norm_w.numel() == qg::kD,
              "prepare_layer: conv_w [8192, 1, 4], a_log [32], dt_bias [32], norm_w [128]");
  const at::cuda::OptionalCUDAGuard guard(params.device());

  qg::prepare_kernel<<<qg::kConvDim / 256, 256, 0, q36_ops::stream_for(params)>>>(
      static_cast<uint8_t*>(params.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(a_log.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()));
  Q36_CUDA_CHECK(cudaGetLastError());
}

void gdn_gated_norm(at::Tensor& out, const at::Tensor& o, const at::Tensor& z, const at::Tensor& params,
                    const std::optional<at::Tensor>& row_lo) {
  constexpr int64_t kW = qg::kHV * qg::kD;
  TORCH_CHECK(o.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  z.scalar_type() == at::kBFloat16,
              "gated_norm: bf16");
  TORCH_CHECK(o.dim() == 2 && out.dim() == 2 && z.dim() == 2 && o.size(1) == kW && out.size(1) == kW &&
                  z.size(1) == kW && o.stride(1) == 1 && out.stride(1) == 1 && z.stride(1) == 1,
              "gated_norm: [rows, 4096] with contiguous rows");
  const int64_t rows = o.size(0);
  TORCH_CHECK(out.size(0) == rows && z.size(0) == rows, "gated_norm: row counts differ");
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{&out, &o, &z}) {
    TORCH_CHECK(t->stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "gated_norm: row strides multiples of 8, 16-B aligned");
  }
  if (rows == 0) return;

  TORCH_CHECK(!row_lo.has_value() || (row_lo->is_cuda() && row_lo->scalar_type() == at::kInt && row_lo->numel() >= 1),
              "gated_norm: row_lo int32 [1] on the device");
  const int32_t* lo = row_lo.has_value() ? row_lo->data_ptr<int32_t>() : nullptr;
  const at::cuda::OptionalCUDAGuard guard(o.device());
  const int units = rows >= 2048 ? 4 : 1;
  const unsigned grid = static_cast<unsigned>((rows * qg::kHV + 16 * units - 1) / (16 * units));
  auto launch = [&](auto kernel) {
    kernel<<<grid, 256, 0, q36_ops::stream_for(o)>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()), o.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), z.stride(0),
        static_cast<const uint8_t*>(params.data_ptr()), rows, nullptr, nullptr, nullptr, int64_t{0}, int64_t{0}, lo);
  };
  if (units == 4) {
    launch(qg::gated_norm_kernel<0, 4>);
  } else {
    launch(qg::gated_norm_kernel<0, 1>);
  }
  Q36_CUDA_CHECK(cudaGetLastError());
}

void gdn_gated_norm_mx(at::Tensor& xq, at::Tensor& xsf, const at::Tensor& o, const at::Tensor& z,
                       const at::Tensor& params, const std::optional<at::Tensor>& row_lo, int64_t q_m) {
  constexpr int64_t kW = qg::kHV * qg::kD;
  TORCH_CHECK(o.scalar_type() == at::kBFloat16 && z.scalar_type() == at::kBFloat16, "gated_norm_mx: bf16 o, z");
  TORCH_CHECK(o.dim() == 2 && z.dim() == 2 && o.size(1) == kW && z.size(1) == kW && o.stride(1) == 1 &&
                  z.stride(1) == 1,
              "gated_norm_mx: o, z [rows, 4096] with contiguous rows");
  const int64_t rows = o.size(0);
  TORCH_CHECK(z.size(0) == rows, "gated_norm_mx: row counts differ");
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{&o, &z}) {
    TORCH_CHECK(t->stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "gated_norm_mx: row strides multiples of 8, 16-B aligned");
  }
  TORCH_CHECK(xq.is_contiguous() && xq.element_size() == 1 && xq.dim() == 2 && xq.size(1) == kW &&
                  xq.size(0) >= rows && reinterpret_cast<uintptr_t>(xq.data_ptr()) % 16 == 0,
              "gated_norm_mx: xq contiguous e4m3 [>= rows, 4096], 16-B aligned");
  TORCH_CHECK(q_m >= rows, "gated_norm_mx: q_m >= rows");
  const int64_t sf_rows = (q_m + 127) / 128 * 128;
  TORCH_CHECK(xsf.is_contiguous() && xsf.element_size() == 1 && xsf.numel() >= sf_rows * (kW / 32),
              "gated_norm_mx: xsf R128c4 [round_up(q_m, 128) x 128] bytes");
  TORCH_CHECK(!row_lo.has_value() || (row_lo->is_cuda() && row_lo->scalar_type() == at::kInt && row_lo->numel() >= 1),
              "gated_norm_mx: row_lo int32 [1] on the device");
  if (rows == 0) return;
  const int32_t* lo = row_lo.has_value() ? row_lo->data_ptr<int32_t>() : nullptr;
  const at::cuda::OptionalCUDAGuard guard(o.device());
  const int units = rows >= 2048 ? 4 : 1;
  const unsigned grid = static_cast<unsigned>((rows * qg::kHV + 16 * units - 1) / (16 * units));
  auto launch = [&](auto kernel) {
    kernel<<<grid, 256, 0, q36_ops::stream_for(o)>>>(
        nullptr, int64_t{0}, reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()), o.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), z.stride(0),
        static_cast<const uint8_t*>(params.data_ptr()), rows, nullptr, static_cast<uint8_t*>(xq.data_ptr()),
        static_cast<uint8_t*>(xsf.data_ptr()), q_m, int64_t{0}, lo);
  };
  if (units == 4) {
    launch(qg::gated_norm_kernel<2, 4>);
  } else {
    launch(qg::gated_norm_kernel<2, 1>);
  }
  Q36_CUDA_CHECK(cudaGetLastError());
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("tp4_gdn_prepare_layer", &q36_ops::tp4_gdn::gdn_prepare_layer);
  m.impl("tp4_gdn_gated_norm", &q36_ops::tp4_gdn::gdn_gated_norm);
  m.impl("tp4_gdn_gated_norm_mx", &q36_ops::tp4_gdn::gdn_gated_norm_mx);
}
