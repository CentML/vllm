// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

#include <string>

#include "q36_ops/common.h"

namespace q36_ops {
std::string graph_dump(int64_t handle);
void graph_debug_dot(int64_t handle, const std::string& path, int64_t flags);
int64_t graph_module_loading_mode();
at::Tensor graph_pdl_chain(const at::Tensor& x, int64_t n_kernels, bool pdl, int64_t ctas, int64_t prologue);
at::Tensor graph_pdl_rider(const at::Tensor& seed, int64_t n_iters);
void graph_pdl_set_override(int64_t v);
bool graph_pdl_enabled();
int64_t graph_preload_library(const std::string& path);
}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def("graph_dump(int graph) -> str", &q36_ops::graph_dump);

  m.def("graph_debug_dot(int graph, str path, int flags) -> ()", &q36_ops::graph_debug_dot);

  m.def("graph_module_loading_mode() -> int", &q36_ops::graph_module_loading_mode);

  m.def("graph_pdl_chain(Tensor x, int n_kernels, bool pdl, int ctas, int prologue=0) -> Tensor");
  m.def("graph_pdl_rider(Tensor seed, int n_iters) -> Tensor");

  m.def("graph_pdl_set_override(int v) -> ()", &q36_ops::graph_pdl_set_override);
  m.def("graph_pdl_enabled() -> bool", &q36_ops::graph_pdl_enabled);

  m.def("graph_preload_library(str path) -> int", &q36_ops::graph_preload_library);
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("graph_pdl_chain", &q36_ops::graph_pdl_chain);
  m.impl("graph_pdl_rider", &q36_ops::graph_pdl_rider);
}
