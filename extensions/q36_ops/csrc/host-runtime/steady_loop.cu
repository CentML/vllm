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
#include "graph_prep.cuh"
#include "q36_ops/common.h"
#include "tp_line.h"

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

class TpLine {
 public:

  TpLine(const std::string& name, bool owner) : owner_(owner) {
    const size_t sz = sizeof(q36_host::TpLineRegion);
    int fd = -1;
    if (owner) {
      static std::atomic<uint64_t> g_seq{0};
      const uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
      name_ = "/vllm_q36_tpline_" + std::to_string(getpid()) + "_" + std::to_string(seq);
      fd = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
      if (fd < 0) {
        shm_unlink(name_.c_str());
        fd = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
      }
      TORCH_CHECK(fd >= 0, "tp line: shm_open(create) failed for ", name_);
      if (ftruncate(fd, static_cast<off_t>(sz)) != 0) {
        ::close(fd);
        shm_unlink(name_.c_str());
        TORCH_CHECK(false, "tp line: ftruncate failed for ", name_);
      }
    } else {
      name_ = name;
      fd = shm_open(name_.c_str(), O_RDWR, 0600);
      TORCH_CHECK(fd >= 0, "tp line: shm_open(map) failed for ", name_);
      struct stat st {};
      if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sz) {
        ::close(fd);
        TORCH_CHECK(false, "tp line: region too small for ", name_);
      }
    }
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
      if (owner) shm_unlink(name_.c_str());
      TORCH_CHECK(false, "tp line: mmap failed for ", name_);
    }
    region_ = reinterpret_cast<q36_host::TpLineRegion*>(ptr);
    if (owner) {
      std::memset(ptr, 0, sz);
      region_->hdr.version = q36_host::TP_LINE_VERSION;
      region_->hdr.size = static_cast<uint32_t>(sz);
      std::atomic_thread_fence(std::memory_order_release);
      reinterpret_cast<std::atomic<uint32_t>*>(&region_->hdr.magic)->store(q36_host::TP_LINE_MAGIC,
                                                                          std::memory_order_release);
    } else {
      const uint32_t magic =
          reinterpret_cast<std::atomic<uint32_t>*>(&region_->hdr.magic)->load(std::memory_order_acquire);
      if (magic != q36_host::TP_LINE_MAGIC || region_->hdr.version != q36_host::TP_LINE_VERSION) {
        munmap(region_, sz);
        region_ = nullptr;
        TORCH_CHECK(false, "tp line: bad magic/version in ", name_);
      }
    }
  }

  ~TpLine() { close(); }

  void close() {
    if (region_ != nullptr) {
      if (owner_) region_->wake.closed.store(1, std::memory_order_release);
      munmap(region_, sizeof(q36_host::TpLineRegion));
      region_ = nullptr;
    }
    if (owner_ && !name_.empty()) shm_unlink(name_.c_str());
    name_.clear();
  }

  q36_host::TpLineRegion* region() const { return region_; }
  const std::string& name() const { return name_; }

 private:
  bool owner_{false};
  std::string name_;
  q36_host::TpLineRegion* region_{nullptr};
};

std::mutex g_line_mu;
std::unordered_map<int64_t, std::shared_ptr<TpLine>> g_lines;
std::atomic<int64_t> g_next_line_id{1};

std::shared_ptr<TpLine> lookup_line(int64_t handle) {
  if (handle <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(g_line_mu);
  auto it = g_lines.find(handle);
  return it != g_lines.end() ? it->second : nullptr;
}

int64_t register_line(std::shared_ptr<TpLine> p) {
  const int64_t id = g_next_line_id.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(g_line_mu);
  g_lines.emplace(id, std::move(p));
  return id;
}

int64_t tp4_line_create() { return register_line(std::make_shared<TpLine>(std::string(), true)); }

int64_t tp4_line_open(const std::string& name) { return register_line(std::make_shared<TpLine>(name, false)); }

void tp4_line_close(int64_t handle) {

  std::shared_ptr<TpLine> p;
  {
    std::lock_guard<std::mutex> lk(g_line_mu);
    auto it = g_lines.find(handle);
    if (it != g_lines.end()) {
      p = std::move(it->second);
      g_lines.erase(it);
    }
  }
}

std::string tp4_line_name(int64_t handle) {
  if (auto p = lookup_line(handle)) return p->name();
  return {};
}

void tp4_line_wake(int64_t handle) {
  if (auto p = lookup_line(handle)) {
    if (auto* r = p->region()) {
      r->wake.wake.store(1, std::memory_order_release);
      r->wake.wake_count.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void tp4_line_clear(int64_t handle) {
  if (auto p = lookup_line(handle)) {
    if (auto* r = p->region()) r->wake.wake.store(0, std::memory_order_release);
  }
}

std::vector<int64_t> tp4_line_stats(int64_t handle) {
  auto p = lookup_line(handle);
  q36_host::TpLineRegion* r = p ? p->region() : nullptr;
  if (r == nullptr) return {0, 0, 0, 0, -1, 0};
  int64_t mask = 0;
  int64_t first_step = -1;
  for (int i = 0; i < q36_host::TP_LINE_MAX_RANKS; ++i) {
    if (r->ack[i].fault.load(std::memory_order_acquire) != 0) {
      mask |= (int64_t{1} << i);
      if (first_step < 0) first_step = static_cast<int64_t>(r->ack[i].fault_step);
    }
  }
  return {
      1,
      static_cast<int64_t>(r->wake.wake.load(std::memory_order_acquire)),
      static_cast<int64_t>(r->wake.wake_count.load(std::memory_order_relaxed)),
      mask,
      first_step,
      static_cast<int64_t>(r->wake.closed.load(std::memory_order_acquire)),
  };
}

void tp4_line_log_begin(int64_t handle, int64_t burst_id, int64_t q, at::IntArrayRef order) {
  auto p = lookup_line(handle);
  q36_host::TpLineRegion* r = p ? p->region() : nullptr;
  TORCH_CHECK(r != nullptr, "tp4_line_log_begin: unknown TP line handle ", handle);
  TORCH_CHECK(!order.empty() && static_cast<int64_t>(order.size()) <= q36_host::TP_LINE_LOG_MAX_B &&
                  q >= 1 && q <= q36_host::TP_LINE_MAX_Q,
              "tp4_line_log_begin: B ", order.size(), " / q ", q, " out of range");
  q36_host::TpLineLogHdr& h = r->log_hdr;
  h.burst.store(0, std::memory_order_relaxed);
  h.count.store(0, std::memory_order_relaxed);
  h.B = static_cast<int32_t>(order.size());
  h.q = static_cast<int32_t>(q);
  for (size_t i = 0; i < order.size(); ++i) h.order[i] = static_cast<int32_t>(order[i]);
  h.burst.store(static_cast<uint64_t>(burst_id), std::memory_order_release);
}

std::vector<int64_t> tp4_line_log_read(int64_t handle, int64_t burst_id, int64_t from_step) {
  auto p = lookup_line(handle);
  q36_host::TpLineRegion* r = p ? p->region() : nullptr;
  if (r == nullptr) return {};
  const q36_host::TpLineLogHdr& h = r->log_hdr;
  if (h.burst.load(std::memory_order_acquire) != static_cast<uint64_t>(burst_id)) return {};
  const int64_t count = static_cast<int64_t>(h.count.load(std::memory_order_acquire));
  const int64_t B = h.B, q = h.q;
  std::vector<int64_t> out;
  const int64_t from = std::max<int64_t>(0, from_step);
  out.reserve(3 + B + std::max<int64_t>(0, count - from) * B * (q + 1));
  out.push_back(count);
  out.push_back(B);
  out.push_back(q);
  for (int64_t i = 0; i < B; ++i) out.push_back(h.order[i]);
  for (int64_t st = from; st < count; ++st) {
    const q36_host::TpLineLogEntry& e = r->log[st];
    for (int64_t i = 0; i < B; ++i) out.push_back(e.ns[i]);
    for (int64_t i = 0; i < B * q; ++i) out.push_back(e.tok[i]);
  }
  return out;
}

inline void cpu_relax() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

struct TpSync {
  q36_host::TpLineRegion* line{nullptr};
  int rank{0};
  int world{1};
  int64_t burst_id{0};
  bool use_wake{false};
  bool check_tokens{false};
  bool log_tokens{false};
  int64_t timeout_ns{30'000'000'000LL};
  int64_t sync_ns{0};
  int32_t local_fault{0};
};

template <class Done>
inline void tp_spin(Done done, const TpSync& tp, const char* what, int64_t step) {
  if (done()) return;
  const int64_t t0 = now_monotonic_ns();
  uint32_t it = 0;
  while (!done()) {
    if (++it < 128) {
      cpu_relax();
      continue;
    }
    sched_yield();
    if ((it & 1023) == 0 && now_monotonic_ns() - t0 > tp.timeout_ns) {
      TORCH_CHECK(false, "q36 TP burst: rank ", tp.rank, " timed out waiting for ", what, " (burst ", tp.burst_id,
                  ", step ", step, ")");
    }
  }
}

inline void tp_wait_acks(const TpSync& tp, uint64_t tag, int64_t step) {
  for (int r = 1; r < tp.world; ++r) {
    auto& a = tp.line->ack[r].tag;
    tp_spin([&] { return a.load(std::memory_order_acquire) >= tag; }, tp, "acks", step);
  }
}

inline bool tp_any_fault(const TpSync& tp) {
  for (int r = 1; r < tp.world; ++r) {
    if (tp.line->ack[r].fault.load(std::memory_order_acquire) != 0) return true;
  }
  return false;
}

// One step of the rank-synchronized decision. `d` = this rank's own exit reason for step s (rank 0 includes the

inline int64_t tp_sync_step(TpSync& tp, int64_t s, int64_t d, int64_t B, int64_t q, const int32_t* ns_row,
                            const int32_t* tok_row) {
  q36_host::TpLineRegion* L = tp.line;
  const uint64_t tag = q36_host::tp_line_tag(tp.burst_id, s);
  q36_host::TpLineSlot& slot = L->slot[s % q36_host::TP_LINE_SLOTS];
  const bool payload = tp.check_tokens && B <= q36_host::TP_LINE_MAX_B && q <= q36_host::TP_LINE_MAX_Q;
  if (tp.rank == 0) {

    if (s >= 1) tp_wait_acks(tp, q36_host::tp_line_tag(tp.burst_id, s - 1), s);
    if (tp_any_fault(tp)) d = 7;
    slot.decision = static_cast<int32_t>(d);
    slot.q = static_cast<int32_t>(q);
    if (payload) {
      slot.B = static_cast<int32_t>(B);
      for (int64_t r = 0; r < B; ++r) {
        const int32_t n = ns_row[r];
        slot.ns[r] = n;
        for (int32_t j = 0; j < n; ++j) slot.tok[r * q + j] = tok_row[r * q + j];
      }
    } else {
      slot.B = 0;
    }
    slot.tag.store(tag, std::memory_order_release);
    if (d == 0 && tp.log_tokens && B <= q36_host::TP_LINE_LOG_MAX_B && q <= q36_host::TP_LINE_MAX_Q &&
        s < q36_host::TP_LINE_LOG_STEPS) {

      q36_host::TpLineLogEntry& e = L->log[s];
      for (int64_t r = 0; r < B; ++r) {
        const int32_t n = ns_row[r];
        e.ns[r] = n;
        for (int32_t j = 0; j < n; ++j) e.tok[r * q + j] = tok_row[r * q + j];
      }
      L->log_hdr.count.store(static_cast<uint32_t>(s + 1), std::memory_order_release);
    }
    if (d != 0) {

      tp_wait_acks(tp, tag, s);
      if (tp_any_fault(tp)) d = 7;
    }
    return d;
  }
  tp_spin(
      [&] {
        const uint64_t t = slot.tag.load(std::memory_order_acquire);
        TORCH_CHECK(t <= tag || q36_host::tp_line_tag_burst(t) <= static_cast<uint64_t>(tp.burst_id),
                    "q36 TP burst: rank ", tp.rank, " found a newer burst in the mailbox (burst ", tp.burst_id,
                    ", step ", s, ")");
        return t == tag;
      },
      tp, "rank 0's decision", s);
  const int64_t d0 = slot.decision;
  bool bad = !(d0 == d || (d0 == 4 && (d == 0 || d == 5)) || d0 == 7);
  if (payload && slot.B > 0) {
    if (slot.B != B || slot.q != q) {
      bad = true;
    } else {
      for (int64_t r = 0; r < B && !bad; ++r) {
        const int32_t n = ns_row[r];
        if (slot.ns[r] != n) {
          bad = true;
          break;
        }
        for (int32_t j = 0; j < n; ++j) {
          if (slot.tok[r * q + j] != tok_row[r * q + j]) {
            bad = true;
            break;
          }
        }
      }
    }
  }
  q36_host::TpLineAck& ack = L->ack[tp.rank];
  if (bad && tp.local_fault == 0) {
    tp.local_fault = 1;
    ack.fault_step = static_cast<uint32_t>(s);
    ack.fault_burst = static_cast<uint64_t>(tp.burst_id);
    ack.fault.store(1, std::memory_order_release);
  }
  ack.tag.store(tag, std::memory_order_release);
  if (d0 != 0 && tp.local_fault != 0) return 7;
  return d0;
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

struct FullPrep {
  bool set = false;
  bool check_order = false;
  q36_graph_prep::Args args[2];
};
thread_local FullPrep g_full_prep;

inline int32_t read_elem_i32(const void* base, bool is_i64, int64_t idx) {
  if (is_i64) return static_cast<int32_t>(reinterpret_cast<const int64_t*>(base)[idx]);
  return reinterpret_cast<const int32_t*>(base)[idx];
}

std::vector<int64_t> burst_impl(
    TpSync* tp,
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

  FullPrep full_prep_copy;
  const FullPrep* full_prep = nullptr;
  if (tp == nullptr && g_full_prep.set) {
    full_prep_copy = g_full_prep;
    g_full_prep.set = false;
    TORCH_CHECK(full_prep_copy.args[0].n == B && full_prep_copy.args[0].q == q, "host_steady_burst_prep: B / q mismatch");
    full_prep = &full_prep_copy;
  }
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

    bool order_hit = false;
    if (full_prep != nullptr && full_prep->check_order) {
      for (int64_t r = 1; r < B; ++r) {
        if (cur_comp[r - 1] <= cur_comp[r]) {
          order_hit = true;
          break;
        }
      }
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

    const bool wake_hit = shm ? shm->has_wake()
                              : (tp != nullptr && tp->rank == 0 && tp->use_wake &&
                                 tp->line->wake.wake.load(std::memory_order_acquire) != 0);
    if (nan_hit) {
      exit_reason = 6;
    } else if (stop_hit) {
      exit_reason = 1;
    } else if (max_tok_hit) {
      exit_reason = 2;
    } else if (boundary_hit) {
      exit_reason = 3;
    } else if (order_hit) {
      exit_reason = 8;
    } else if (wake_hit) {
      exit_reason = 4;
    } else if (steps_done >= max_burst) {
      exit_reason = 5;
    } else {
      exit_reason = 0;
    }

    if (tp != nullptr) {
      const int64_t ts = now_monotonic_ns();
      exit_reason = tp_sync_step(*tp, s, exit_reason, B, q, step_ns_row, step_tok_row);
      tp->sync_ns += now_monotonic_ns() - ts;
    }

    const int64_t t2 = now_monotonic_ns();
    total_crit_ns += (t2 - t1);

    if (exit_reason != 0) {
      break;
    }

    parity ^= 1;
    if (full_prep != nullptr) {
      q36_graph_prep::graph_prep_kernel<<<static_cast<int>(B), 64, 0, stream>>>(full_prep->args[parity]);
    } else {
      steady_decode_prep_kernel<<<static_cast<int>(B), 64, 0, stream>>>(prep);
    }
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

#define Q36_BURST_PARAMS                                                                                            \
  int64_t shm_handle, int64_t max_burst, int64_t init_parity, int64_t spin_us, int64_t graph_exec_0,               \
      int64_t graph_exec_1, int64_t event_0, int64_t event_1, const at::Tensor &sampled_0,                          \
      const at::Tensor &sampled_1, const at::Tensor &ns_0, const at::Tensor &ns_1,                                  \
      const std::optional<at::Tensor> &nans_0, const std::optional<at::Tensor> &nans_1,                             \
      const at::Tensor &req_ids_utf8, const at::Tensor &req_id_offsets, const at::Tensor &eos_token_id,             \
      const at::Tensor &ignore_eos, const at::Tensor &stop_token_ids, const at::Tensor &stop_offsets,               \
      const at::Tensor &max_tokens, at::Tensor &cur_out_len, at::Tensor &cur_computed,                              \
      const at::Tensor &safe_upper, int64_t max_model_len, const at::Tensor &allow_shm, at::Tensor &out_tokens,     \
      at::Tensor &out_ns, const at::Tensor &idx, int64_t q, const at::Tensor &num_computed_gpu,                     \
      const at::Tensor &prefill_len_gpu, const at::Tensor &last_sampled_gpu, const at::Tensor &draft_tokens_gpu,    \
      at::Tensor &positions_gpu, at::Tensor &seq_lens_gpu, at::Tensor &input_ids_gpu,                               \
      const at::Tensor &src_bt_ptrs, const at::Tensor &bt_strides, const at::Tensor &block_sizes,                  \
      const at::Tensor &slot_enabled, at::Tensor &slot_mappings, const std::optional<at::Tensor> &rope_positions,   \
      const std::optional<at::Tensor> &rope_prefill_positions, const std::optional<at::Tensor> &rope_delta

#define Q36_BURST_ARGS                                                                                              \
  shm_handle, max_burst, init_parity, spin_us, graph_exec_0, graph_exec_1, event_0, event_1, sampled_0, sampled_1, \
      ns_0, ns_1, nans_0, nans_1, req_ids_utf8, req_id_offsets, eos_token_id, ignore_eos, stop_token_ids,          \
      stop_offsets, max_tokens, cur_out_len, cur_computed, safe_upper, max_model_len, allow_shm, out_tokens,       \
      out_ns, idx, q, num_computed_gpu, prefill_len_gpu, last_sampled_gpu, draft_tokens_gpu, positions_gpu,        \
      seq_lens_gpu, input_ids_gpu, src_bt_ptrs, bt_strides, block_sizes, slot_enabled, slot_mappings,              \
      rope_positions, rope_prefill_positions, rope_delta

std::vector<int64_t> host_steady_decode_burst(Q36_BURST_PARAMS) { return burst_impl(nullptr, Q36_BURST_ARGS); }

std::vector<int64_t> host_steady_decode_burst_tp(int64_t line_handle, int64_t rank, int64_t world, int64_t burst_id,
                                                 int64_t flags, Q36_BURST_PARAMS) {
  auto line = lookup_line(line_handle);
  TORCH_CHECK(line && line->region() != nullptr, "host_steady_decode_burst_tp: unknown TP line handle ",
              line_handle);
  TORCH_CHECK(world >= 1 && world <= q36_host::TP_LINE_MAX_RANKS && rank >= 0 && rank < world,
              "host_steady_decode_burst_tp: bad rank/world ", rank, "/", world);
  TORCH_CHECK(burst_id >= 1 && burst_id < (int64_t{1} << 39), "host_steady_decode_burst_tp: bad burst_id");
  TORCH_CHECK(max_burst < (int64_t{1} << 24), "host_steady_decode_burst_tp: max_burst too large");
  TpSync tp;
  tp.line = line->region();
  tp.rank = static_cast<int>(rank);
  tp.world = static_cast<int>(world);
  tp.burst_id = burst_id;
  tp.use_wake = (flags & 1) != 0;
  tp.check_tokens = (flags & 2) != 0;

  tp.log_tokens = (flags & 4) != 0 && rank == 0 &&
                  tp.line->log_hdr.burst.load(std::memory_order_acquire) == static_cast<uint64_t>(burst_id);
  std::vector<int64_t> res = burst_impl(&tp, Q36_BURST_ARGS);
  res.push_back(tp.sync_ns / 1000);
  res.push_back(static_cast<int64_t>(tp.local_fault));
  return res;
}

#undef Q36_BURST_ARGS
#undef Q36_BURST_PARAMS

void host_steady_burst_prep(const at::Tensor& idx_cpu, int64_t n, int64_t q, const at::Tensor& num_computed,
                            const at::Tensor& prefill_len, const at::Tensor& last_sampled,
                            const at::Tensor& draft_tokens, at::Tensor& positions, at::Tensor& seq_lens,
                            at::Tensor& input_ids, const at::Tensor& src_bt_ptrs, const at::Tensor& bt_strides,
                            const at::Tensor& block_sizes, const at::Tensor& slot_enabled, at::Tensor& slot_mappings,
                            const std::optional<at::Tensor>& rope_positions,
                            const std::optional<at::Tensor>& rope_prefill_positions,
                            const std::optional<at::Tensor>& rope_delta,
                            const std::optional<at::Tensor>& num_accepted, const std::optional<at::Tensor>& src_off,
                            const std::optional<at::Tensor>& state_idx, const std::optional<at::Tensor>& src_col,
                            const std::optional<at::Tensor>& acc_batch, at::TensorList builder_acc,
                            const at::Tensor& cap_idx_0, const at::Tensor& cap_exp_idx_0, const at::Tensor& cap_idx_1,
                            const at::Tensor& cap_exp_idx_1, bool check_order) {
  for (int p = 0; p < 2; ++p) {
    g_full_prep.args[p] = q36_graph_prep::make_args(
        idx_cpu, n, q, num_computed, prefill_len, last_sampled, draft_tokens, positions, seq_lens, input_ids,
        src_bt_ptrs, bt_strides, block_sizes, slot_enabled, slot_mappings, rope_positions, rope_prefill_positions,
        rope_delta, num_accepted, src_off, state_idx, src_col, acc_batch, builder_acc, p == 0 ? cap_idx_0 : cap_idx_1,
        p == 0 ? cap_exp_idx_0 : cap_exp_idx_1);
  }
  g_full_prep.check_order = check_order;
  g_full_prep.set = true;
}

}

#define Q36_BURST_SCHEMA_ARGS                                                                                       \
  "int shm_handle, int max_burst, int init_parity, int spin_us, "                                                    \
  "int graph_exec_0, int graph_exec_1, int event_0, int event_1, "                                                   \
  "Tensor sampled_0, Tensor sampled_1, Tensor ns_0, Tensor ns_1, "                                                   \
  "Tensor? nans_0, Tensor? nans_1, "                                                                                 \
  "Tensor req_ids_utf8, Tensor req_id_offsets, Tensor eos_token_id, Tensor ignore_eos, "                             \
  "Tensor stop_token_ids, Tensor stop_offsets, Tensor max_tokens, "                                                  \
  "Tensor(a!) cur_out_len, Tensor(b!) cur_computed, Tensor safe_upper, int max_model_len, "                          \
  "Tensor allow_shm, Tensor(c!) out_tokens, Tensor(d!) out_ns, "                                                     \
  "Tensor idx, int q, Tensor num_computed_gpu, Tensor prefill_len_gpu, "                                             \
  "Tensor last_sampled_gpu, Tensor draft_tokens_gpu, "                                                               \
  "Tensor(e!) positions_gpu, Tensor(f!) seq_lens_gpu, Tensor(g!) input_ids_gpu, "                                    \
  "Tensor src_bt_ptrs, Tensor bt_strides, Tensor block_sizes, Tensor slot_enabled, "                                 \
  "Tensor(h!) slot_mappings, Tensor(i!)? rope_positions, "                                                           \
  "Tensor? rope_prefill_positions, Tensor? rope_delta"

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

  m.def("tp4_line_create() -> int", &tp4_line_create);
  m.def("tp4_line_open(str name) -> int", &tp4_line_open);
  m.def("tp4_line_close(int handle) -> ()", &tp4_line_close);
  m.def("tp4_line_name(int handle) -> str", &tp4_line_name);
  m.def("tp4_line_wake(int handle) -> ()", &tp4_line_wake);
  m.def("tp4_line_clear(int handle) -> ()", &tp4_line_clear);
  m.def("tp4_line_stats(int handle) -> int[]", &tp4_line_stats);
  m.def("tp4_line_log_begin(int handle, int burst_id, int q, int[] order) -> ()", &tp4_line_log_begin);
  m.def("tp4_line_log_read(int handle, int burst_id, int from_step) -> int[]", &tp4_line_log_read);
  m.def("host_steady_burst_prep(Tensor idx_cpu, int n, int q, Tensor num_computed, Tensor prefill_len, "
        "Tensor last_sampled, Tensor draft_tokens, Tensor(a!) positions, Tensor(b!) seq_lens, Tensor(c!) input_ids, "
        "Tensor src_bt_ptrs, Tensor bt_strides, Tensor block_sizes, Tensor slot_enabled, Tensor(d!) slot_mappings, "
        "Tensor(e!)? rope_positions, Tensor? rope_prefill_positions, Tensor? rope_delta, Tensor? num_accepted, "
        "Tensor(f!)? src_off, Tensor? state_idx, Tensor(m!)? src_col, Tensor(g!)? acc_batch, Tensor(h!)[] builder_acc, Tensor(i!) cap_idx_0, "
        "Tensor(j!) cap_exp_idx_0, Tensor(k!) cap_idx_1, Tensor(l!) cap_exp_idx_1, bool check_order) -> ()",
        &host_steady_burst_prep);
  m.def("host_steady_decode_burst_tp(int line_handle, int rank, int world, int burst_id, int flags, "
        Q36_BURST_SCHEMA_ARGS ") -> int[]",
        &host_steady_decode_burst_tp);
}

#undef Q36_BURST_SCHEMA_ARGS
