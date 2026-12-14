// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

#define Q36_CHECK_CUDA_TENSOR(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define Q36_CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define Q36_CHECK_DTYPE(x, dt) \
  TORCH_CHECK((x).scalar_type() == (dt), #x " must be ", (dt), ", got ", (x).scalar_type())
#define Q36_CHECK_INPUT(x)     \
  Q36_CHECK_CUDA_TENSOR(x);    \
  Q36_CHECK_CONTIGUOUS(x)

#define Q36_CUDA_CHECK(expr)                                                       \
  do {                                                                             \
    cudaError_t q36_err_ = (expr);                                                 \
    TORCH_CHECK(q36_err_ == cudaSuccess, #expr ": ", cudaGetErrorString(q36_err_)); \
  } while (0)

namespace q36_ops {

inline cudaStream_t stream_for(const at::Tensor& t) {
  return at::cuda::getCurrentCUDAStream(t.get_device()).stream();
}

inline int sm_count(const at::Tensor& t) {
  return at::cuda::getDeviceProperties(t.get_device())->multiProcessorCount;
}

}
