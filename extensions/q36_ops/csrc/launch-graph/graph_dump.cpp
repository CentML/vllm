// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <dlfcn.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "q36_ops/common.h"

namespace q36_ops {
namespace {

#define Q36_CU_CHECK(expr)                                                       \
  do {                                                                           \
    CUresult q36_r_ = (expr);                                                    \
    if (q36_r_ != CUDA_SUCCESS) {                                                \
      const char* q36_n_ = nullptr;                                              \
      cuGetErrorName(q36_r_, &q36_n_);                                           \
      TORCH_CHECK(false, #expr ": ", q36_n_ ? q36_n_ : "?", " (", (int)q36_r_, ")"); \
    }                                                                            \
  } while (0)

const char* node_type_name(CUgraphNodeType t) {
  switch (t) {
    case CU_GRAPH_NODE_TYPE_KERNEL: return "kernel";
    case CU_GRAPH_NODE_TYPE_MEMCPY: return "memcpy";
    case CU_GRAPH_NODE_TYPE_MEMSET: return "memset";
    case CU_GRAPH_NODE_TYPE_HOST: return "host";
    case CU_GRAPH_NODE_TYPE_GRAPH: return "graph";
    case CU_GRAPH_NODE_TYPE_EMPTY: return "empty";
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return "wait_event";
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return "event_record";
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: return "ext_semas_signal";
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: return "ext_semas_wait";
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC: return "mem_alloc";
    case CU_GRAPH_NODE_TYPE_MEM_FREE: return "mem_free";
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: return "batch_mem_op";
    case CU_GRAPH_NODE_TYPE_CONDITIONAL: return "conditional";
    default: return "unknown";
  }
}

void json_str(std::ostringstream& o, const char* s) {
  o << '"';
  for (; s && *s; ++s) {
    const char c = *s;
    if (c == '"' || c == '\\') {
      o << '\\' << c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      o << "\\u00" << "0123456789abcdef"[(c >> 4) & 0xf] << "0123456789abcdef"[c & 0xf];
    } else {
      o << c;
    }
  }
  o << '"';
}

void dump_graph(std::ostringstream& o, CUgraph g, int depth) {
  TORCH_CHECK(depth < 8, "graph_dump: child graphs nested too deep");
  size_t n = 0;
  Q36_CU_CHECK(cuGraphGetNodes(g, nullptr, &n));
  std::vector<CUgraphNode> nodes(n);
  if (n) Q36_CU_CHECK(cuGraphGetNodes(g, nodes.data(), &n));
  std::unordered_map<CUgraphNode, size_t> index;
  for (size_t i = 0; i < n; ++i) index[nodes[i]] = i;

  o << "{\"nodes\":[";
  for (size_t i = 0; i < n; ++i) {
    CUgraphNodeType t;
    Q36_CU_CHECK(cuGraphNodeGetType(nodes[i], &t));
    if (i) o << ',';
    o << "{\"id\":" << i << ",\"type\":\"" << node_type_name(t) << '"';
    if (t == CU_GRAPH_NODE_TYPE_KERNEL) {
      CUDA_KERNEL_NODE_PARAMS p{};
      Q36_CU_CHECK(cuGraphKernelNodeGetParams(nodes[i], &p));
      const char* name = nullptr;
      CUresult r = CUDA_ERROR_INVALID_VALUE;
      if (p.func != nullptr) r = cuFuncGetName(&name, p.func);
      if (r != CUDA_SUCCESS && p.kern != nullptr) r = cuKernelGetName(&name, p.kern);
      o << ",\"name\":";
      json_str(o, r == CUDA_SUCCESS ? name : "?");
      o << ",\"grid\":[" << p.gridDimX << ',' << p.gridDimY << ',' << p.gridDimZ << ']';
      o << ",\"block\":[" << p.blockDimX << ',' << p.blockDimY << ',' << p.blockDimZ << ']';
      o << ",\"smem\":" << p.sharedMemBytes;
      o << ",\"func\":" << reinterpret_cast<uintptr_t>(p.func != nullptr ? (void*)p.func : (void*)p.kern);

      cudaKernelNodeParams rp{};
      if (cudaGraphKernelNodeGetParams(reinterpret_cast<cudaGraphNode_t>(nodes[i]), &rp) == cudaSuccess &&
          rp.func != nullptr) {
        Dl_info info{};
        if (dladdr(rp.func, &info) != 0 && info.dli_fname != nullptr) {
          o << ",\"lib\":";
          json_str(o, info.dli_fname);
        }
      } else {
        (void)cudaGetLastError();
      }
      CUlaunchAttributeValue v{};
      if (cuGraphKernelNodeGetAttribute(nodes[i], CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &v) == CUDA_SUCCESS) {
        o << ",\"cluster\":[" << v.clusterDim.x << ',' << v.clusterDim.y << ',' << v.clusterDim.z << ']';
      }
      v = CUlaunchAttributeValue{};
      if (cuGraphKernelNodeGetAttribute(nodes[i], CU_LAUNCH_ATTRIBUTE_PRIORITY, &v) == CUDA_SUCCESS) {
        o << ",\"priority\":" << v.priority;
      }
    } else if (t == CU_GRAPH_NODE_TYPE_MEMCPY) {
      CUDA_MEMCPY3D p{};
      if (cuGraphMemcpyNodeGetParams(nodes[i], &p) == CUDA_SUCCESS) {
        o << ",\"bytes\":" << (uint64_t)p.WidthInBytes * p.Height * (p.Depth ? p.Depth : 1);
        o << ",\"src\":" << (int)p.srcMemoryType << ",\"dst\":" << (int)p.dstMemoryType;
      }
    } else if (t == CU_GRAPH_NODE_TYPE_MEMSET) {
      CUDA_MEMSET_NODE_PARAMS p{};
      if (cuGraphMemsetNodeGetParams(nodes[i], &p) == CUDA_SUCCESS) {
        o << ",\"bytes\":" << (uint64_t)p.width * p.elementSize * (p.height ? p.height : 1);
      }
    } else if (t == CU_GRAPH_NODE_TYPE_EVENT_RECORD || t == CU_GRAPH_NODE_TYPE_WAIT_EVENT) {
      CUevent e = nullptr;
      CUresult r = t == CU_GRAPH_NODE_TYPE_EVENT_RECORD ? cuGraphEventRecordNodeGetEvent(nodes[i], &e)
                                                        : cuGraphEventWaitNodeGetEvent(nodes[i], &e);
      if (r == CUDA_SUCCESS) o << ",\"event\":" << reinterpret_cast<uintptr_t>(e);
    } else if (t == CU_GRAPH_NODE_TYPE_GRAPH) {
      CUgraph child = nullptr;
      Q36_CU_CHECK(cuGraphChildGraphNodeGetGraph(nodes[i], &child));
      o << ",\"child\":";
      dump_graph(o, child, depth + 1);
    }
    o << '}';
  }
  o << "],\"edges\":[";
  size_t ne = 0;
  Q36_CU_CHECK(cuGraphGetEdges(g, nullptr, nullptr, nullptr, &ne));
  std::vector<CUgraphNode> from(ne), to(ne);
  std::vector<CUgraphEdgeData> data(ne);
  if (ne) Q36_CU_CHECK(cuGraphGetEdges(g, from.data(), to.data(), data.data(), &ne));
  for (size_t e = 0; e < ne; ++e) {
    if (e) o << ',';
    o << "{\"from\":" << index.at(from[e]) << ",\"to\":" << index.at(to[e]) << ",\"type\":\""
      << (data[e].type == CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC ? "programmatic" : "default")
      << "\",\"from_port\":" << (int)data[e].from_port << ",\"to_port\":" << (int)data[e].to_port << '}';
  }
  o << "]}";
}

}

std::string graph_dump(int64_t handle) {
  TORCH_CHECK(handle != 0, "graph_dump: null graph (capture with torch.cuda.CUDAGraph(keep_graph=True))");
  std::ostringstream o;
  dump_graph(o, reinterpret_cast<CUgraph>(static_cast<uintptr_t>(handle)), 0);
  return o.str();
}

void graph_debug_dot(int64_t handle, const std::string& path, int64_t flags) {
  TORCH_CHECK(handle != 0, "graph_debug_dot: null graph");
  Q36_CU_CHECK(cuGraphDebugDotPrint(reinterpret_cast<CUgraph>(static_cast<uintptr_t>(handle)), path.c_str(),
                                    static_cast<unsigned int>(flags)));
}

int64_t graph_module_loading_mode() {
  CUmoduleLoadingMode m;
  Q36_CU_CHECK(cuModuleGetLoadingMode(&m));
  return static_cast<int64_t>(m);
}

}
