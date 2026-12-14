// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

TORCH_LIBRARY(q36_ops, m) {

  m.def("skeleton_axpby(Tensor x, Tensor y, float a, float b) -> Tensor");

  m.def("skeleton_arch(Tensor x) -> Tensor");
}
