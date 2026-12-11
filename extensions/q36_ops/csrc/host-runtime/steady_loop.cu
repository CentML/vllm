// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "early_shm.h"
#include "q36_ops/common.h"

namespace {

constexpr int64_t kPadSlot = -1;
constexpr int kMaxGroups = 64;

inline double now_monotonic_secs() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline int64_t now_monotonic_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline bool event_done(cudaEvent_t ev) {
  const cudaError_t e = cudaEventQuery(ev);
  if (e == cudaSuccess) return true;
  if (e == cudaErrorNotReady) return false;
  TORCH_CHECK(false, "steady_decode_burst: cudaEventQuery: ", cudaGetErrorString(e));
}

inline void spin_wait_event(cudaEvent_t ev, int64_t spin_us) {
  if (ev == nullptr || event_done(ev)) return;
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const auto spin_end = spin_us < 0 ? clk::time_point::max() : t0 + std::chrono::microseconds(spin_us);
  while (clk::now() < spin_end) {
    if (event_done(ev)) return;
    sched_yield();
  }
  Q36_CUDA_CHECK(cudaEventSynchronize(ev));
}

class EarlyShmProducer {
 public:
  EarlyShmProducer(int32_t engine_index, bool create_shm) : engine_index_(engine_index) {
    if (!create_shm) return;
    static std::atomic<uint64_t> g_seq{0};
    const uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
    shm_name_ = "/vllm_q36_early_" + std::to_string(getpid()) + "_" +
                std::to_string(engine_index) + "_" + std::to_string(seq);
    int fd = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
      shm_unlink(shm_name_.c_str());
      fd = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    }
    TORCH_CHECK(fd >= 0, "shm_open failed for ", shm_name_);
    const size_t sz = sizeof(q36_host::EarlyShmRegion);
    if (ftruncate(fd, static_cast<off_t>(sz)) != 0) {
      ::close(fd);
      shm_unlink(shm_name_.c_str());
      TORCH_CHECK(false, "ftruncate failed for ", shm_name_);
    }
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
      shm_unlink(shm_name_.c_str());
      TORCH_CHECK(false, "mmap failed for ", shm_name_);
    }
    std::memset(ptr, 0, sz);
    region_ = reinterpret_cast<q36_host::EarlyShmRegion*>(ptr);
    region_->wake.wake_flag.store(0, std::memory_order_relaxed);
    region_->wake.closed_flag.store(0, std::memory_order_relaxed);
    region_->prod.magic = q36_host::EARLY_SHM_MAGIC;
    region_->prod.version = q36_host::EARLY_SHM_VERSION;
    region_->prod.capacity = q36_host::EARLY_SHM_RING_CAP;
    region_->prod.engine_index = static_cast<uint32_t>(engine_index);
    region_->prod.tail.store(0, std::memory_order_relaxed);
    region_->prod.dropped.store(0, std::memory_order_relaxed);
    region_->cons.head.store(0, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
  }

  ~EarlyShmProducer() { close(); }

  void close() {
    if (region_ != nullptr) {
      region_->wake.closed_flag.store(1, std::memory_order_release);
      q36_host::early_shm_futex_wake(&region_->prod.tail);
      munmap(region_, sizeof(q36_host::EarlyShmRegion));
      region_ = nullptr;
    }
    if (!shm_name_.empty()) {
      shm_unlink(shm_name_.c_str());
      shm_name_.clear();
    }
  }

  bool is_open() const { return region_ != nullptr; }
  const std::string& shm_name() const { return shm_name_; }
  int32_t engine_index() const { return engine_index_; }

  void signal_py_wake() { py_wake_.store(1, std::memory_order_release); }

  void clear_wakes() {
    py_wake_.store(0, std::memory_order_release);
    if (region_ != nullptr) {
      region_->wake.wake_flag.store(0, std::memory_order_release);
    }
  }

  inline bool has_wake() const {
    if (py_wake_.load(std::memory_order_acquire) != 0) return true;
    if (region_ != nullptr && region_->wake.wake_flag.load(std::memory_order_acquire) != 0) {
      return true;
    }
    return false;
  }

  inline uint32_t load_tail() const {
    return region_ != nullptr ? region_->prod.tail.load(std::memory_order_relaxed) : 0u;
  }

  inline uint32_t load_head() const {
    return region_ != nullptr ? region_->cons.head.load(std::memory_order_acquire) : 0u;
  }

  inline uint32_t load_dropped() const {
    return region_ != nullptr ? region_->prod.dropped.load(std::memory_order_relaxed) : 0u;
  }

  inline bool stage_entry(uint32_t& cur_tail, uint32_t cur_head,
                          const char* req_id, size_t req_id_len,
                          uint32_t gen_offset, const int32_t* tokens,
                          uint8_t num_tokens, double timestamp) {
    if (region_ == nullptr || num_tokens == 0 ||
        num_tokens > q36_host::EARLY_SHM_MAX_TOKENS ||
        req_id_len == 0 || req_id_len > q36_host::EARLY_SHM_MAX_REQ_ID) {
      return false;
    }
    if (cur_tail - cur_head >= q36_host::EARLY_SHM_RING_CAP) {
      region_->prod.dropped.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    q36_host::EarlyShmEntry& e = region_->entries[cur_tail & (q36_host::EARLY_SHM_RING_CAP - 1)];
    e.seq = cur_tail + 1;
    e.gen_offset = gen_offset;
    e.req_id_len = static_cast<uint16_t>(req_id_len);
    e.num_tokens = num_tokens;
    e.flags = 0;
    for (uint8_t i = 0; i < num_tokens; ++i) {
      e.token_ids[i] = tokens[i];
    }
    e.pad_align = 0;
    e.timestamp = timestamp;
    std::memcpy(e.req_id, req_id, req_id_len);
    ++cur_tail;
    return true;
  }

  inline void commit_tail(uint32_t new_tail) {
    if (region_ == nullptr) return;
    region_->prod.tail.store(new_tail, std::memory_order_release);
    q36_host::early_shm_futex_wake(&region_->prod.tail);
  }

 private:
  int32_t engine_index_{0};
  std::string shm_name_;
  q36_host::EarlyShmRegion* region_{nullptr};
  alignas(64) std::atomic<uint8_t> py_wake_{0};
};

std::mutex g_shm_mu;
std::unordered_map<int64_t, std::shared_ptr<EarlyShmProducer>> g_shms;
std::atomic<int64_t> g_next_shm_id{1};

std::shared_ptr<EarlyShmProducer> lookup_shm(int64_t handle) {
  if (handle <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(g_shm_mu);
  auto it = g_shms.find(handle);
  return it != g_shms.end() ? it->second : nullptr;
}

int64_t early_shm_create(int64_t engine_index, bool create_shm) {
  auto p = std::make_shared<EarlyShmProducer>(static_cast<int32_t>(engine_index), create_shm);
  const int64_t id = g_next_shm_id.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(g_shm_mu);
  g_shms.emplace(id, std::move(p));
  return id;
}

void early_shm_close(int64_t handle) {
  std::shared_ptr<EarlyShmProducer> p;
  {
    std::lock_guard<std::mutex> lk(g_shm_mu);
    auto it = g_shms.find(handle);
    if (it != g_shms.end()) {
      p = std::move(it->second);
      g_shms.erase(it);
    }
  }
  if (p) p->close();
}

void early_shm_signal_py_wake(int64_t handle) {
  if (auto p = lookup_shm(handle)) p->signal_py_wake();
}

void early_shm_clear_wakes(int64_t handle) {
  if (auto p = lookup_shm(handle)) p->clear_wakes();
}

std::string early_shm_name(int64_t handle) {
  if (auto p = lookup_shm(handle)) return p->shm_name();
  return {};
}

std::vector<int64_t> early_shm_stats(int64_t handle) {
  auto p = lookup_shm(handle);
  if (!p) return {0, 0, 0, 0, 0, 0};
  return {
      p->is_open() ? 1 : 0,
      static_cast<int64_t>(q36_host::EARLY_SHM_RING_CAP),
      static_cast<int64_t>(sizeof(q36_host::EarlyShmEntry)),
      static_cast<int64_t>(q36_host::EARLY_SHM_VERSION),
      static_cast<int64_t>(p->load_tail()),
      static_cast<int64_t>(p->load_dropped()),
  };
}

struct SteadyPrepArgs {
  const int64_t* idx;
  int n;
  int q;
  const int32_t* num_computed;
  const int32_t* prefill_len;
  const int64_t* last_sampled;
  int64_t last_sampled_stride;
  const int64_t* draft_tokens;
  int64_t draft_stride;
  int64_t* positions;
  int32_t* seq_lens;
  int32_t* input_ids;
  int num_groups;
  const uint64_t* src_bt;
  const int64_t* bt_strides;
  const int32_t* block_sizes;
  const bool* slot_enabled;
  int64_t* slot_mappings;
  int64_t slot_stride;
  int64_t* rope_positions;
  int64_t rope_stride;
  int rope_dims;
  const int32_t* rope_prefill_positions;
  int64_t rope_prefill_stride0;
  int64_t rope_prefill_stride1;
  const int32_t* rope_delta;
};

__global__ void __launch_bounds__(64) steady_decode_prep_kernel(const SteadyPrepArgs a) {
  const int i = blockIdx.x;
  if (i >= a.n) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t r = a.idx[i];
  const int64_t t0 = static_cast<int64_t>(i) * a.q;
  const int32_t nc = a.num_computed[r];

  if (warp == 0) {
    const int32_t prefill = a.prefill_len[r];
    const int32_t delta = a.rope_positions != nullptr ? a.rope_delta[r] : 0;
    const int32_t seq_len = nc + a.q;
    if (lane == 0) {
      a.seq_lens[i] = seq_len;
    }
    for (int j = lane; j < a.q; j += 32) {
      const int64_t t = t0 + j;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      a.positions[t] = pos;
      if (seq_len > prefill) {
        if (j == 0) {
          if (nc >= prefill) {
            a.input_ids[t] = static_cast<int32_t>(a.last_sampled[r * a.last_sampled_stride]);
          }
        } else {
          a.input_ids[t] = static_cast<int32_t>(a.draft_tokens[r * a.draft_stride + (j - 1)]);
        }
      }
      if (a.rope_positions != nullptr) {
        const bool is_prefill = nc < prefill;
        for (int d = 0; d < a.rope_dims; ++d) {
          const int64_t p =
              is_prefill ? static_cast<int64_t>(
                               a.rope_prefill_positions[r * a.rope_prefill_stride0 + d * a.rope_prefill_stride1 + pos])
                         : pos + delta;
          a.rope_positions[d * a.rope_stride + t] = p;
        }
      }
    }
  } else {
    for (int e = lane; e < a.num_groups * a.q; e += 32) {
      const int g = e / a.q;
      const int j = e - g * a.q;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      const int64_t bs = a.block_sizes[g];
      int64_t slot = kPadSlot;
      if (a.slot_enabled[g] && r >= 0) {
        const int32_t* src = reinterpret_cast<const int32_t*>(a.src_bt[g]) + r * a.bt_strides[g];
        slot = static_cast<int64_t>(src[pos / bs]) * bs + pos % bs;
      }
      a.slot_mappings[g * a.slot_stride + t0 + j] = slot;
    }
  }
}

inline int32_t read_elem_i32(const void* base, bool is_i64, int64_t idx) {
  if (is_i64) return static_cast<int32_t>(reinterpret_cast<const int64_t*>(base)[idx]);
  return reinterpret_cast<const int32_t*>(base)[idx];
}

std::vector<int64_t> host_steady_decode_burst(
    int64_t shm_handle,
    int64_t max_burst,
    int64_t init_parity,
    int64_t spin_us,
    int64_t graph_exec_0,
    int64_t graph_exec_1,
    int64_t event_0,
    int64_t event_1,
    const at::Tensor& sampled_0,
    const at::Tensor& sampled_1,
    const at::Tensor& ns_0,
    const at::Tensor& ns_1,
    const std::optional<at::Tensor>& nans_0,
    const std::optional<at::Tensor>& nans_1,
    const at::Tensor& req_ids_utf8,
    const at::Tensor& req_id_offsets,
    const at::Tensor& eos_token_id,
    const at::Tensor& ignore_eos,
    const at::Tensor& stop_token_ids,
    const at::Tensor& stop_offsets,
    const at::Tensor& max_tokens,
    at::Tensor& cur_out_len,
    at::Tensor& cur_computed,
    const at::Tensor& safe_upper,
    int64_t max_model_len,
    const at::Tensor& allow_shm,
    at::Tensor& out_tokens,
    at::Tensor& out_ns,
    const at::Tensor& idx,
    int64_t q,
    const at::Tensor& num_computed_gpu,
    const at::Tensor& prefill_len_gpu,
    const at::Tensor& last_sampled_gpu,
    const at::Tensor& draft_tokens_gpu,
    at::Tensor& positions_gpu,
    at::Tensor& seq_lens_gpu,
    at::Tensor& input_ids_gpu,
    const at::Tensor& src_bt_ptrs,
    const at::Tensor& bt_strides,
    const at::Tensor& block_sizes,
    const at::Tensor& slot_enabled,
    at::Tensor& slot_mappings,
    const std::optional<at::Tensor>& rope_positions,
    const std::optional<at::Tensor>& rope_prefill_positions,
    const std::optional<at::Tensor>& rope_delta) {
  const int64_t B = idx.size(0);
  const int64_t K = q - 1;
  TORCH_CHECK(B >= 1 && q >= 1 && q <= q36_host::EARLY_SHM_MAX_TOKENS, "bad B / q");
  TORCH_CHECK(max_burst >= 1 && out_tokens.size(0) >= max_burst && out_tokens.size(1) == B && out_tokens.size(2) == q,
              "out_tokens shape mismatch");
  TORCH_CHECK(out_ns.size(0) >= max_burst && out_ns.size(1) == B, "out_ns shape mismatch");
  TORCH_CHECK(graph_exec_0 != 0 && graph_exec_1 != 0, "null cudaGraphExec_t");
  TORCH_CHECK(event_0 != 0 && event_1 != 0, "null verified cudaEvent_t");

  auto shm = lookup_shm(shm_handle);
  const at::cuda::OptionalCUDAGuard guard(idx.device());
  const cudaStream_t stream = q36_ops::stream_for(idx);

  SteadyPrepArgs prep{};
  prep.idx = idx.data_ptr<int64_t>();
  prep.n = static_cast<int>(B);
  prep.q = static_cast<int>(q);
  prep.num_computed = num_computed_gpu.data_ptr<int32_t>();
  prep.prefill_len = prefill_len_gpu.data_ptr<int32_t>();
  prep.last_sampled = last_sampled_gpu.data_ptr<int64_t>();
  prep.last_sampled_stride = last_sampled_gpu.stride(0);
  prep.draft_tokens = draft_tokens_gpu.data_ptr<int64_t>();
  prep.draft_stride = draft_tokens_gpu.dim() > 1 ? draft_tokens_gpu.stride(0) : 0;
  prep.positions = positions_gpu.data_ptr<int64_t>();
  prep.seq_lens = seq_lens_gpu.data_ptr<int32_t>();
  prep.input_ids = input_ids_gpu.data_ptr<int32_t>();
  prep.num_groups = static_cast<int>(src_bt_ptrs.numel());
  prep.src_bt = reinterpret_cast<const uint64_t*>(src_bt_ptrs.data_ptr());
  prep.bt_strides = bt_strides.data_ptr<int64_t>();
  prep.block_sizes = block_sizes.data_ptr<int32_t>();
  prep.slot_enabled = slot_enabled.data_ptr<bool>();
  prep.slot_mappings = slot_mappings.data_ptr<int64_t>();
  prep.slot_stride = slot_mappings.stride(0);
  if (rope_positions.has_value()) {
    prep.rope_positions = rope_positions->data_ptr<int64_t>();
    prep.rope_stride = rope_positions->stride(0);
    prep.rope_dims = static_cast<int>(rope_positions->size(0));
    prep.rope_prefill_positions = rope_prefill_positions->data_ptr<int32_t>();
    prep.rope_prefill_stride1 = rope_prefill_positions->size(1);
    prep.rope_prefill_stride0 = prep.rope_prefill_stride1 * prep.rope_dims;
    prep.rope_delta = rope_delta->data_ptr<int32_t>();
  }

  cudaGraphExec_t execs[2] = {
      reinterpret_cast<cudaGraphExec_t>(static_cast<intptr_t>(graph_exec_0)),
      reinterpret_cast<cudaGraphExec_t>(static_cast<intptr_t>(graph_exec_1)),
  };
  cudaEvent_t events[2] = {
      reinterpret_cast<cudaEvent_t>(static_cast<intptr_t>(event_0)),
      reinterpret_cast<cudaEvent_t>(static_cast<intptr_t>(event_1)),
  };
  const void* sampled_ptrs[2] = {sampled_0.data_ptr(), sampled_1.data_ptr()};
  const int64_t sampled_strides[2] = {sampled_0.stride(0), sampled_1.stride(0)};
  const bool sampled_i64[2] = {sampled_0.scalar_type() == at::kLong, sampled_1.scalar_type() == at::kLong};
  const void* ns_ptrs[2] = {ns_0.data_ptr(), ns_1.data_ptr()};
  const bool ns_i64[2] = {ns_0.scalar_type() == at::kLong, ns_1.scalar_type() == at::kLong};
  const void* nan_ptrs[2] = {
      nans_0.has_value() ? nans_0->data_ptr() : nullptr,
      nans_1.has_value() ? nans_1->data_ptr() : nullptr,
  };
  const bool nan_i64[2] = {
      nans_0.has_value() && nans_0->scalar_type() == at::kLong,
      nans_1.has_value() && nans_1->scalar_type() == at::kLong,
  };

  const char* rid_bytes = reinterpret_cast<const char*>(req_ids_utf8.data_ptr<uint8_t>());
  const int32_t* rid_off = req_id_offsets.data_ptr<int32_t>();
  const int32_t* eos_arr = eos_token_id.data_ptr<int32_t>();
  const int8_t* ign_eos_arr = ignore_eos.data_ptr<int8_t>();
  const int32_t* stop_ids = stop_token_ids.data_ptr<int32_t>();
  const int32_t* stop_off = stop_offsets.data_ptr<int32_t>();
  const int32_t* max_tok_arr = max_tokens.data_ptr<int32_t>();
  int32_t* cur_out = cur_out_len.data_ptr<int32_t>();
  int32_t* cur_comp = cur_computed.data_ptr<int32_t>();
  const int32_t* safe_ub = safe_upper.data_ptr<int32_t>();
  const int8_t* allow_shm_arr = allow_shm.data_ptr<int8_t>();

  int32_t* out_tok_base = out_tokens.data_ptr<int32_t>();
  int32_t* out_ns_base = out_ns.data_ptr<int32_t>();

  int parity = static_cast<int>(init_parity & 1);
  int64_t steps_done = 0;
  int64_t exit_reason = 5;
  int64_t total_wait_ns = 0;
  int64_t total_crit_ns = 0;
  int64_t total_launch_ns = 0;
  std::vector<int32_t> prev_out(B);

  for (int64_t s = 0; s < max_burst; ++s) {
    const int64_t t0 = now_monotonic_ns();
    spin_wait_event(events[parity], spin_us);
    const int64_t t1 = now_monotonic_ns();
    total_wait_ns += (t1 - t0);

    bool nan_hit = false;
    bool stop_hit = false;
    bool max_tok_hit = false;
    bool boundary_hit = false;

    const void* sptr = sampled_ptrs[parity];
    const int64_t sstride = sampled_strides[parity];
    const bool si64 = sampled_i64[parity];
    const void* nptr = ns_ptrs[parity];
    const bool ni64 = ns_i64[parity];
    const void* nanp = nan_ptrs[parity];
    const bool nani64 = nan_i64[parity];

    int32_t* step_tok_row = out_tok_base + s * B * q;
    int32_t* step_ns_row = out_ns_base + s * B;

    for (int64_t r = 0; r < B; ++r) {
      if (nanp != nullptr && read_elem_i32(nanp, nani64, r) > 0) {
        nan_hit = true;
      }
      const int32_t raw_ns = read_elem_i32(nptr, ni64, r);
      if (raw_ns <= 0 || raw_ns > q) {
        nan_hit = true;
      }
      const int32_t ns = std::clamp<int32_t>(raw_ns, 0, static_cast<int32_t>(q));
      step_ns_row[r] = ns;
      int32_t* dst = step_tok_row + r * q;

      const int32_t eos_id = eos_arr[r];
      const bool ign_eos = (ign_eos_arr[r] != 0);
      const int32_t st_b = stop_off[r];
      const int32_t st_e = stop_off[r + 1];
      const int32_t max_t = max_tok_arr[r];
      const int32_t po = cur_out[r];
      prev_out[r] = po;

      int32_t ns_emit = 0;
      bool row_stopped = false;
      for (int32_t j = 0; j < ns; ++j) {
        const int32_t tok = read_elem_i32(sptr, si64, r * sstride + j);
        dst[j] = tok;
        if (row_stopped) continue;
        ++ns_emit;
        bool hit_stop = false;
        if (!ign_eos && eos_id >= 0 && tok == eos_id) {
          hit_stop = true;
        } else if (st_b < st_e) {
          for (int32_t idx_s = st_b; idx_s < st_e; ++idx_s) {
            if (tok == stop_ids[idx_s]) {
              hit_stop = true;
              break;
            }
          }
        }
        if (hit_stop) {
          stop_hit = true;
          row_stopped = true;
        } else if (max_t > 0 && (po + ns_emit) >= max_t) {
          max_tok_hit = true;
          row_stopped = true;
        }
      }
      if (!stop_hit && !max_tok_hit && !nan_hit) {
        const int32_t next_comp = cur_comp[r] + ns;
        if (next_comp + K >= max_model_len) {
          max_tok_hit = true;
        } else if (next_comp + K >= safe_ub[r]) {
          boundary_hit = true;
        }
      }
      cur_out[r] = po + ns_emit;
      cur_comp[r] += ns;
    }

    if (shm && shm->is_open() && !nan_hit && !stop_hit && !max_tok_hit) {
      uint32_t tail = shm->load_tail();
      const uint32_t head = shm->load_head();
      const double ts = now_monotonic_secs();
      uint32_t staged = 0;
      for (int64_t r = 0; r < B; ++r) {
        const int32_t ns = step_ns_row[r];
        if (allow_shm_arr[r] != 0 && prev_out[r] > 0 && ns > 0) {
          const int32_t r0 = rid_off[r];
          const int32_t r1 = rid_off[r + 1];
          if (shm->stage_entry(tail, head, rid_bytes + r0, static_cast<size_t>(r1 - r0),
                               static_cast<uint32_t>(prev_out[r]),
                               step_tok_row + r * q, static_cast<uint8_t>(ns), ts)) {
            ++staged;
          }
        }
      }
      if (staged > 0) {
        shm->commit_tail(tail);
      }
    }

    steps_done = s + 1;
    const bool wake_hit = shm ? shm->has_wake() : false;
    if (nan_hit) {
      exit_reason = 6;
    } else if (stop_hit) {
      exit_reason = 1;
    } else if (max_tok_hit) {
      exit_reason = 2;
    } else if (boundary_hit) {
      exit_reason = 3;
    } else if (wake_hit) {
      exit_reason = 4;
    } else if (steps_done >= max_burst) {
      exit_reason = 5;
    } else {
      exit_reason = 0;
    }

    const int64_t t2 = now_monotonic_ns();
    total_crit_ns += (t2 - t1);

    if (exit_reason != 0) {
      break;
    }

    parity ^= 1;
    steady_decode_prep_kernel<<<static_cast<int>(B), 64, 0, stream>>>(prep);
    Q36_CUDA_CHECK(cudaGetLastError());
    Q36_CUDA_CHECK(cudaGraphLaunch(execs[parity], stream));
    const int64_t t3 = now_monotonic_ns();
    total_launch_ns += (t3 - t2);
  }

  return {
      steps_done,
      exit_reason,
      static_cast<int64_t>(parity),
      total_wait_ns / 1000,
      total_crit_ns / 1000,
      total_launch_ns / 1000,
  };
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("early_shm_create(int engine_index, bool create_shm) -> int", &early_shm_create);
  m.def("early_shm_close(int handle) -> ()", &early_shm_close);
  m.def("early_shm_signal_py_wake(int handle) -> ()", &early_shm_signal_py_wake);
  m.def("early_shm_clear_wakes(int handle) -> ()", &early_shm_clear_wakes);
  m.def("early_shm_name(int handle) -> str", &early_shm_name);
  m.def("early_shm_stats(int handle) -> int[]", &early_shm_stats);
  m.def(
      "host_steady_decode_burst("
      "int shm_handle, int max_burst, int init_parity, int spin_us, "
      "int graph_exec_0, int graph_exec_1, int event_0, int event_1, "
      "Tensor sampled_0, Tensor sampled_1, Tensor ns_0, Tensor ns_1, "
      "Tensor? nans_0, Tensor? nans_1, "
      "Tensor req_ids_utf8, Tensor req_id_offsets, Tensor eos_token_id, Tensor ignore_eos, "
      "Tensor stop_token_ids, Tensor stop_offsets, Tensor max_tokens, "
      "Tensor(a!) cur_out_len, Tensor(b!) cur_computed, Tensor safe_upper, int max_model_len, "
      "Tensor allow_shm, Tensor(c!) out_tokens, Tensor(d!) out_ns, "
      "Tensor idx, int q, Tensor num_computed_gpu, Tensor prefill_len_gpu, "
      "Tensor last_sampled_gpu, Tensor draft_tokens_gpu, "
      "Tensor(e!) positions_gpu, Tensor(f!) seq_lens_gpu, Tensor(g!) input_ids_gpu, "
      "Tensor src_bt_ptrs, Tensor bt_strides, Tensor block_sizes, Tensor slot_enabled, "
      "Tensor(h!) slot_mappings, Tensor(i!)? rope_positions, "
      "Tensor? rope_prefill_positions, Tensor? rope_delta"
      ") -> int[]",
      &host_steady_decode_burst);
}
