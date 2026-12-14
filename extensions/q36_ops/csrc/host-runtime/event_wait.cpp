// SPDX-License-Identifier: Apache-2.0

#include <sched.h>
#include <time.h>

#include <chrono>

#include "q36_ops/common.h"

namespace {

inline bool event_done(cudaEvent_t ev) {
  const cudaError_t e = cudaEventQuery(ev);
  if (e == cudaSuccess) return true;
  if (e == cudaErrorNotReady) return false;
  TORCH_CHECK(false, "host_event_wait: cudaEventQuery: ", cudaGetErrorString(e));
}

int64_t host_event_wait(int64_t event, int64_t spin_us, int64_t sleep_us, bool yield_cpu) {
  TORCH_CHECK(event != 0, "host_event_wait: event handle is null (record the event first)");
  auto ev = reinterpret_cast<cudaEvent_t>(static_cast<intptr_t>(event));
  if (event_done(ev)) return 0;
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const auto spin_end = spin_us < 0 ? clk::time_point::max() : t0 + std::chrono::microseconds(spin_us);

  while (clk::now() < spin_end) {
    if (event_done(ev)) {
      return std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count();
    }
    if (yield_cpu) {
      sched_yield();
    } else {
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
    }
  }
  if (sleep_us <= 0) {
    Q36_CUDA_CHECK(cudaEventSynchronize(ev));
  } else {
    timespec ts{static_cast<time_t>(sleep_us / 1000000), static_cast<long>((sleep_us % 1000000) * 1000)};
    while (!event_done(ev)) nanosleep(&ts, nullptr);
  }
  return std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count();
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("host_event_wait(int event, int spin_us, int sleep_us, bool yield_cpu=True) -> int", &host_event_wait);
}
