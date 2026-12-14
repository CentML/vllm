// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <torch/library.h>

#include <array>
#include <cstdint>
#include <vector>

#include "q36_ops/common.h"
#include "dl_internal.cuh"

namespace {

struct TvmFfiAny {
  int32_t type_index;
  uint32_t zero_padding;
  union {
    int64_t v_int64;
    double v_float64;
    void* v_ptr;
    uint64_t v_uint64;
  };
};
static_assert(sizeof(TvmFfiAny) == 16, "TVMFFIAny must be 16 bytes");

using TvmFfiSafeCallFn = int (*)(void* handle, const TvmFfiAny* args, int32_t num_args, TvmFfiAny* result);
using TvmFfiFunctionCallFn = int (*)(void* func_handle, const TvmFfiAny* args, int32_t num_args, TvmFfiAny* result);

TvmFfiFunctionCallFn get_tvm_ffi_call() {
  static TvmFfiFunctionCallFn fn = []() -> TvmFfiFunctionCallFn {
    return reinterpret_cast<TvmFfiFunctionCallFn>(dlsym(RTLD_DEFAULT, "TVMFFIFunctionCall"));
  }();
  return fn;
}

constexpr int kKfArgs = 16;
constexpr int kKfTensors = 10;
constexpr int kMaxDims = 5;

struct KfCallCtx {
  TvmFfiSafeCallFn safe_fn = nullptr;
  void* func_handle = nullptr;
  TvmFfiFunctionCallFn ffi_call = nullptr;
  std::array<TvmFfiAny, kKfArgs> args{};
  std::array<DLTensor, kKfTensors> dlts{};
  std::array<std::array<int64_t, kMaxDims>, kKfTensors> shapes{};
  std::array<std::array<int64_t, kMaxDims>, kKfTensors> strides{};
  int32_t kInt = 1, kFloat = 3, kOpaquePtr = 4, kDLTensorPtr = 7;

  void bind_tensor(int ai, int ti, const at::Tensor& t) {
    DLTensor& d = dlts[ti];
    d.data = t.data_ptr();
    d.device.device_type = t.is_cuda() ? kDLCUDA : kDLCPU;
    d.device.device_id = t.is_cuda() ? t.get_device() : 0;
    d.ndim = static_cast<int32_t>(t.dim());
    d.dtype = at::getDLDataType(t);
    for (int i = 0; i < d.ndim; ++i) {
      shapes[ti][i] = t.size(i);
      strides[ti][i] = t.stride(i);
    }
    d.shape = shapes[ti].data();
    d.strides = strides[ti].data();
    d.byte_offset = 0;
    args[ai].type_index = kDLTensorPtr;
    args[ai].zero_padding = 0;
    args[ai].v_ptr = &dlts[ti];
  }

  void bind_int(int ai, int64_t v) {
    args[ai].type_index = kInt;
    args[ai].zero_padding = 0;
    args[ai].v_int64 = v;
  }

  void bind_float(int ai, double v) {
    args[ai].type_index = kFloat;
    args[ai].zero_padding = 0;
    args[ai].v_float64 = v;
  }

  void bind_ptr(int ai, void* p) {
    args[ai].type_index = kOpaquePtr;
    args[ai].zero_padding = 0;
    args[ai].v_ptr = p;
  }

  void invoke(void* q_ptr, void* kv_ptr, void* out_ptr) {
    dlts[0].data = q_ptr;
    dlts[1].data = kv_ptr;
    dlts[3].data = out_ptr;
    TvmFfiAny ret{};
    int rc = 0;
    if (safe_fn != nullptr) {
      rc = safe_fn(nullptr, args.data(), kKfArgs, &ret);
    } else {
      rc = ffi_call(func_handle, args.data(), kKfArgs, &ret);
    }
    TORCH_CHECK(rc == 0, "attn_mixed_replay: KF TVM-FFI call failed with rc=", rc);
  }
};

bool attn_mixed_replay(
    const std::vector<int64_t>& graph_execs,
    const std::vector<at::Tensor>& q_prefill_list,
    const std::vector<at::Tensor>& out_prefill_list,
    const std::vector<at::Tensor>& kv_prefill_list,
    const std::vector<at::Tensor>& q_decode_list,
    const std::vector<at::Tensor>& out_decode_list,
    const std::vector<at::Tensor>& kv_decode_list,
    const std::vector<at::Tensor>& v4_list,

    int64_t kf_fn_ptr, bool kf_use_safe_call, int64_t tvm_int_id, int64_t tvm_float_id, int64_t tvm_ptr_id,
    int64_t tvm_dlt_id, const at::Tensor& kf_bt, const at::Tensor& kf_plan, const at::Tensor& kf_bins,
    const at::Tensor& kf_po, const at::Tensor& kf_pml, const at::Tensor& kf_mrg, const at::Tensor& kf_mbin,
    int64_t kf_cnt_base, double kf_bmm1_log2, double kf_bmm2, int64_t kf_nwork, int64_t kf_nslot,

    int64_t num_decodes, const std::optional<at::Tensor>& dl_page_table, const std::optional<at::Tensor>& dl_kv_lens,
    const std::optional<at::Tensor>& dl_cu_q, const std::optional<at::Tensor>& dl_sm_die,
    const std::optional<at::Tensor>& dl_workspace, int64_t dl_max_q_len, int64_t dl_die_split, int64_t dl_stripe,
    int64_t dl_chunks_per_sm, bool dl_steal, double dl_softmax_scale, bool dl_k_only, int64_t dl_v4_page_bytes,
    bool dl_pdl, bool dl_const_stripe,

    bool single_store, const std::optional<at::Tensor>& img_scratch, const std::optional<at::Tensor>& img_pt,
    const std::optional<at::Tensor>& img_page_table, const std::optional<at::Tensor>& img_kv_lens,
    const std::optional<at::Tensor>& img_cu_q, int64_t img_first_seq, int64_t img_num_seqs, int64_t img_max_pages,
    int64_t img_page_bytes, bool img_pdl) {
  const size_t n_layers = q_prefill_list.size();

  const bool skip_g0 = graph_execs.size() == n_layers;
  if (n_layers == 0 || (!skip_g0 && graph_execs.size() != n_layers + 1) || out_prefill_list.size() != n_layers ||
      kv_prefill_list.size() != n_layers || kf_fn_ptr == 0) {
    return false;
  }
  if (num_decodes > 0 && (q_decode_list.size() != n_layers || out_decode_list.size() != n_layers ||
                          kv_decode_list.size() != n_layers || !dl_page_table || !dl_kv_lens || !dl_cu_q ||
                          !dl_workspace)) {
    return false;
  }
  if (single_store && (kv_decode_list.size() != n_layers || v4_list.size() != n_layers || !img_scratch || !img_pt ||
                       !img_page_table || !img_kv_lens || !img_cu_q)) {
    return false;
  }
  const bool has_v4 = !v4_list.empty();
  if (has_v4 && v4_list.size() != n_layers) return false;

  KfCallCtx kf;
  kf.kInt = static_cast<int32_t>(tvm_int_id);
  kf.kFloat = static_cast<int32_t>(tvm_float_id);
  kf.kOpaquePtr = static_cast<int32_t>(tvm_ptr_id);
  kf.kDLTensorPtr = static_cast<int32_t>(tvm_dlt_id);
  if (kf_use_safe_call) {
    kf.safe_fn = reinterpret_cast<TvmFfiSafeCallFn>(kf_fn_ptr);
  } else {
    kf.ffi_call = get_tvm_ffi_call();
    kf.func_handle = reinterpret_cast<void*>(kf_fn_ptr);
    if (kf.ffi_call == nullptr) return false;
  }

  const at::cuda::OptionalCUDAGuard guard(q_prefill_list[0].device());
  const cudaStream_t stream = q36_ops::stream_for(q_prefill_list[0]);

  kf.bind_tensor(0, 0, q_prefill_list[0]);
  kf.bind_tensor(1, 1, kv_prefill_list[0]);
  kf.bind_tensor(2, 2, kf_bt);
  kf.bind_tensor(3, 3, out_prefill_list[0]);
  kf.bind_tensor(4, 4, kf_plan);
  kf.bind_tensor(5, 5, kf_bins);
  kf.bind_tensor(6, 6, kf_po);
  kf.bind_tensor(7, 7, kf_pml);
  kf.bind_tensor(8, 8, kf_mrg);
  kf.bind_tensor(9, 9, kf_mbin);
  kf.bind_int(10, kf_cnt_base);
  kf.bind_float(11, kf_bmm1_log2);
  kf.bind_float(12, kf_bmm2);
  kf.bind_int(13, kf_nwork);
  kf.bind_int(14, kf_nslot);
  kf.bind_ptr(15, reinterpret_cast<void*>(stream));

  for (size_t i = 0; i < n_layers; ++i) {
    if (!skip_g0 || i > 0) {
      const size_t gidx = skip_g0 ? (i - 1) : i;
      Q36_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_execs[gidx]), stream));
    }
    const std::optional<at::Tensor> v4_i = has_v4 ? std::optional<at::Tensor>(v4_list[i]) : std::nullopt;
    if (single_store) {
      if (num_decodes > 0) {
        q36_attn::launch_decode_dl_impl(out_decode_list[i], q_decode_list[i], kv_decode_list[i], v4_i, *dl_page_table,
                                        *dl_kv_lens, *dl_cu_q, dl_sm_die, *dl_workspace, num_decodes, dl_max_q_len,
                                        dl_die_split, dl_stripe, dl_chunks_per_sm, dl_steal, dl_softmax_scale,
                                        dl_k_only, dl_v4_page_bytes, dl_pdl, dl_const_stripe);
      }
      q36_attn::launch_image_k8v4_impl(*img_scratch, *img_pt, kv_decode_list[i], v4_list[i], *img_page_table,
                                       *img_kv_lens, *img_cu_q, img_first_seq, img_num_seqs, img_max_pages,
                                       img_page_bytes, img_page_bytes, img_pdl);
      kf.invoke(q_prefill_list[i].data_ptr(), kv_prefill_list[i].data_ptr(), out_prefill_list[i].data_ptr());
    } else {
      kf.invoke(q_prefill_list[i].data_ptr(), kv_prefill_list[i].data_ptr(), out_prefill_list[i].data_ptr());
      if (num_decodes > 0) {
        q36_attn::launch_decode_dl_impl(out_decode_list[i], q_decode_list[i], kv_decode_list[i], v4_i, *dl_page_table,
                                        *dl_kv_lens, *dl_cu_q, dl_sm_die, *dl_workspace, num_decodes, dl_max_q_len,
                                        dl_die_split, dl_stripe, dl_chunks_per_sm, dl_steal, dl_softmax_scale,
                                        dl_k_only, dl_v4_page_bytes, dl_pdl, dl_const_stripe);
      }
    }
  }
  Q36_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_execs.back()), stream));
  return true;
}

using TvmFfiEnvSetStreamFn = int (*)(int32_t device_type, int32_t device_id, void* stream, void** opt_out_orig);

TvmFfiEnvSetStreamFn get_tvm_env_set_stream() {
  static TvmFfiEnvSetStreamFn fn = []() -> TvmFfiEnvSetStreamFn {
    return reinterpret_cast<TvmFfiEnvSetStreamFn>(dlsym(RTLD_DEFAULT, "TVMFFIEnvSetStream"));
  }();
  return fn;
}

constexpr int kGenMaxArgs = 48;
constexpr int kGenMaxTensors = 24;
constexpr int kGenMaxDims = 6;

struct GenCallCtx {
  TvmFfiSafeCallFn safe_fn = nullptr;
  void* func_handle = nullptr;
  TvmFfiFunctionCallFn ffi_call = nullptr;
  int n_args = 0;
  std::array<TvmFfiAny, kGenMaxArgs> args{};
  std::array<DLTensor, kGenMaxTensors> dlts{};
  std::array<std::array<int64_t, kGenMaxDims>, kGenMaxTensors> shapes{};
  std::array<std::array<int64_t, kGenMaxDims>, kGenMaxTensors> strides{};
  std::array<int, kGenMaxArgs> tslot{};

  bool bind_tensor(int ai, int ti, const at::Tensor& t, int32_t k_dlt) {
    if (ti >= kGenMaxTensors || t.dim() > kGenMaxDims) return false;
    DLTensor& d = dlts[ti];
    d.data = t.data_ptr();
    d.device.device_type = t.is_cuda() ? kDLCUDA : kDLCPU;
    d.device.device_id = t.is_cuda() ? t.get_device() : 0;
    d.ndim = static_cast<int32_t>(t.dim());
    d.dtype = at::getDLDataType(t);
    for (int i = 0; i < d.ndim; ++i) {
      shapes[ti][i] = t.size(i);
      strides[ti][i] = t.stride(i);
    }
    d.shape = shapes[ti].data();
    d.strides = strides[ti].data();
    d.byte_offset = 0;
    args[ai].type_index = k_dlt;
    args[ai].zero_padding = 0;
    args[ai].v_ptr = &dlts[ti];
    tslot[ai] = ti;
    return true;
  }

  void invoke() {
    TvmFfiAny ret{};
    int rc = safe_fn != nullptr ? safe_fn(nullptr, args.data(), n_args, &ret)
                                : ffi_call(func_handle, args.data(), n_args, &ret);
    TORCH_CHECK(rc == 0, "attn_mixed_replay_gen: trtllm-gen decode TVM-FFI call failed with rc=", rc);
  }
};

bool attn_mixed_replay_gen(
    const std::vector<int64_t>& graph_execs, const std::vector<at::Tensor>& q_prefill_list,
    const std::vector<at::Tensor>& out_prefill_list, const std::vector<at::Tensor>& kv_prefill_list,
    const std::vector<at::Tensor>& q_decode_list, const std::vector<at::Tensor>& out_decode_list,
    const std::vector<at::Tensor>& k_decode_list, const std::vector<at::Tensor>& v_decode_list,
    int64_t kf_fn_ptr, bool kf_use_safe_call, int64_t tvm_int_id, int64_t tvm_float_id, int64_t tvm_ptr_id,
    int64_t tvm_dlt_id, const at::Tensor& kf_bt, const at::Tensor& kf_plan, const at::Tensor& kf_bins,
    const at::Tensor& kf_po, const at::Tensor& kf_pml, const at::Tensor& kf_mrg, const at::Tensor& kf_mbin,
    int64_t kf_cnt_base, double kf_bmm1_log2, double kf_bmm2, int64_t kf_nwork, int64_t kf_nslot,
    int64_t gen_fn_ptr, bool gen_use_safe_call, int64_t tvm_none_id, int64_t tvm_bool_id,
    const std::vector<int64_t>& gen_kinds, const std::vector<int64_t>& gen_ivals,
    const std::vector<double>& gen_fvals, const std::vector<at::Tensor>& gen_tensors,
    const std::vector<int64_t>& gen_tensor_idx, int64_t gi_out, int64_t gi_q, int64_t gi_k, int64_t gi_v) {
  const size_t n_layers = q_prefill_list.size();
  const bool skip_g0 = graph_execs.size() == n_layers;
  const size_t n_args = gen_kinds.size();
  if (n_layers == 0 || (!skip_g0 && graph_execs.size() != n_layers + 1) || out_prefill_list.size() != n_layers ||
      kv_prefill_list.size() != n_layers || kf_fn_ptr == 0 || gen_fn_ptr == 0 || q_decode_list.size() != n_layers ||
      out_decode_list.size() != n_layers || k_decode_list.size() != n_layers || v_decode_list.size() != n_layers ||
      n_args == 0 || n_args > static_cast<size_t>(kGenMaxArgs) || gen_ivals.size() != n_args ||
      gen_fvals.size() != n_args || gen_tensor_idx.size() != n_args) {
    return false;
  }
  for (int64_t gi : {gi_out, gi_q, gi_k, gi_v}) {
    if (gi < 0 || gi >= static_cast<int64_t>(n_args) || gen_kinds[gi] != 4) return false;
  }
  auto env_set_stream = get_tvm_env_set_stream();
  if (env_set_stream == nullptr) return false;

  KfCallCtx kf;
  kf.kInt = static_cast<int32_t>(tvm_int_id);
  kf.kFloat = static_cast<int32_t>(tvm_float_id);
  kf.kOpaquePtr = static_cast<int32_t>(tvm_ptr_id);
  kf.kDLTensorPtr = static_cast<int32_t>(tvm_dlt_id);
  if (kf_use_safe_call) {
    kf.safe_fn = reinterpret_cast<TvmFfiSafeCallFn>(kf_fn_ptr);
  } else {
    kf.ffi_call = get_tvm_ffi_call();
    kf.func_handle = reinterpret_cast<void*>(kf_fn_ptr);
    if (kf.ffi_call == nullptr) return false;
  }
  GenCallCtx gen;
  gen.n_args = static_cast<int>(n_args);
  if (gen_use_safe_call) {
    gen.safe_fn = reinterpret_cast<TvmFfiSafeCallFn>(gen_fn_ptr);
  } else {
    gen.ffi_call = get_tvm_ffi_call();
    gen.func_handle = reinterpret_cast<void*>(gen_fn_ptr);
    if (gen.ffi_call == nullptr) return false;
  }

  for (size_t a = 0; a < n_args; ++a) {
    TvmFfiAny& v = gen.args[a];
    v.zero_padding = 0;
    v.v_int64 = 0;
    switch (gen_kinds[a]) {
      case 0: v.type_index = static_cast<int32_t>(tvm_none_id); break;
      case 1: v.type_index = static_cast<int32_t>(tvm_int_id); v.v_int64 = gen_ivals[a]; break;
      case 2: v.type_index = static_cast<int32_t>(tvm_bool_id); v.v_int64 = gen_ivals[a] != 0 ? 1 : 0; break;
      case 3: v.type_index = static_cast<int32_t>(tvm_float_id); v.v_float64 = gen_fvals[a]; break;
      case 4: {
        const int64_t ti = gen_tensor_idx[a];
        if (ti < 0 || ti >= static_cast<int64_t>(gen_tensors.size())) return false;
        if (!gen.bind_tensor(static_cast<int>(a), static_cast<int>(ti), gen_tensors[ti],
                             static_cast<int32_t>(tvm_dlt_id))) {
          return false;
        }
        break;
      }
      default: return false;
    }
  }
  DLTensor& d_out = gen.dlts[gen.tslot[gi_out]];
  DLTensor& d_q = gen.dlts[gen.tslot[gi_q]];
  DLTensor& d_k = gen.dlts[gen.tslot[gi_k]];
  DLTensor& d_v = gen.dlts[gen.tslot[gi_v]];

  const at::cuda::OptionalCUDAGuard guard(q_prefill_list[0].device());
  const cudaStream_t stream = q36_ops::stream_for(q_prefill_list[0]);
  const int32_t dev = static_cast<int32_t>(q_prefill_list[0].get_device());

  kf.bind_tensor(0, 0, q_prefill_list[0]);
  kf.bind_tensor(1, 1, kv_prefill_list[0]);
  kf.bind_tensor(2, 2, kf_bt);
  kf.bind_tensor(3, 3, out_prefill_list[0]);
  kf.bind_tensor(4, 4, kf_plan);
  kf.bind_tensor(5, 5, kf_bins);
  kf.bind_tensor(6, 6, kf_po);
  kf.bind_tensor(7, 7, kf_pml);
  kf.bind_tensor(8, 8, kf_mrg);
  kf.bind_tensor(9, 9, kf_mbin);
  kf.bind_int(10, kf_cnt_base);
  kf.bind_float(11, kf_bmm1_log2);
  kf.bind_float(12, kf_bmm2);
  kf.bind_int(13, kf_nwork);
  kf.bind_int(14, kf_nslot);
  kf.bind_ptr(15, reinterpret_cast<void*>(stream));

  struct StreamRestore {
    TvmFfiEnvSetStreamFn fn;
    int32_t dev;
    void* orig;
    ~StreamRestore() { fn(kDLCUDA, dev, orig, nullptr); }
  };
  void* orig_stream = nullptr;
  TORCH_CHECK(env_set_stream(kDLCUDA, dev, reinterpret_cast<void*>(stream), &orig_stream) == 0,
              "attn_mixed_replay_gen: TVMFFIEnvSetStream failed");
  {
  const StreamRestore restore{env_set_stream, dev, orig_stream};
  for (size_t i = 0; i < n_layers; ++i) {
    if (!skip_g0 || i > 0) {
      const size_t gidx = skip_g0 ? (i - 1) : i;
      Q36_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_execs[gidx]), stream));
    }
    kf.invoke(q_prefill_list[i].data_ptr(), kv_prefill_list[i].data_ptr(), out_prefill_list[i].data_ptr());
    d_out.data = out_decode_list[i].data_ptr();
    d_q.data = q_decode_list[i].data_ptr();
    d_k.data = k_decode_list[i].data_ptr();
    d_v.data = v_decode_list[i].data_ptr();
    gen.invoke();
  }
  }
  Q36_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_execs.back()), stream));
  return true;
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "attn_mixed_replay(int[] graph_execs, Tensor[] q_prefill, Tensor[] out_prefill, Tensor[] kv_prefill, "
      "Tensor[] q_decode, Tensor[] out_decode, Tensor[] kv_decode, Tensor[] v4_list, "
      "int kf_fn_ptr, bool kf_use_safe_call, int tvm_int_id, int tvm_float_id, int tvm_ptr_id, int tvm_dlt_id, "
      "Tensor kf_bt, Tensor kf_plan, Tensor kf_bins, Tensor kf_po, Tensor kf_pml, Tensor kf_mrg, Tensor kf_mbin, "
      "int kf_cnt_base, float kf_bmm1_log2, float kf_bmm2, int kf_nwork, int kf_nslot, "
      "int num_decodes, Tensor? dl_page_table, Tensor? dl_kv_lens, Tensor? dl_cu_q, Tensor? dl_sm_die, "
      "Tensor? dl_workspace, int dl_max_q_len, int dl_die_split, int dl_stripe, int dl_chunks_per_sm, "
      "bool dl_steal, float dl_softmax_scale, bool dl_k_only, int dl_v4_page_bytes, bool dl_pdl, "
      "bool dl_const_stripe, bool single_store, Tensor? img_scratch, Tensor? img_pt, Tensor? img_page_table, "
      "Tensor? img_kv_lens, Tensor? img_cu_q, int img_first_seq, int img_num_seqs, int img_max_pages, "
      "int img_page_bytes, bool img_pdl) -> bool",
      &attn_mixed_replay);
  m.def(
      "attn_mixed_replay_gen(int[] graph_execs, Tensor[] q_prefill, Tensor[] out_prefill, Tensor[] kv_prefill, "
      "Tensor[] q_decode, Tensor[] out_decode, Tensor[] k_decode, Tensor[] v_decode, "
      "int kf_fn_ptr, bool kf_use_safe_call, int tvm_int_id, int tvm_float_id, int tvm_ptr_id, int tvm_dlt_id, "
      "Tensor kf_bt, Tensor kf_plan, Tensor kf_bins, Tensor kf_po, Tensor kf_pml, Tensor kf_mrg, Tensor kf_mbin, "
      "int kf_cnt_base, float kf_bmm1_log2, float kf_bmm2, int kf_nwork, int kf_nslot, "
      "int gen_fn_ptr, bool gen_use_safe_call, int tvm_none_id, int tvm_bool_id, int[] gen_kinds, int[] gen_ivals, "
      "float[] gen_fvals, Tensor[] gen_tensors, int[] gen_tensor_idx, int gi_out, int gi_q, int gi_k, int gi_v) "
      "-> bool",
      &attn_mixed_replay_gen);
}
