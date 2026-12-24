/* Copyright 2022 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "cpp/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/flags/flag.h"
#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"
#include <cstdio>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <pthread.h>
extern "C" {
int __ulock_wait(uint32_t operation, void* addr, uint64_t value,
                 uint32_t timeout_us);
int __ulock_wake(uint32_t operation, void* addr, uint64_t wake_value);
}  // extern "C"
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

ABSL_FLAG(uint32_t, array_record_global_pool_size, 64,
          "Number of threads for ArrayRecordGlobalPool");

namespace array_record {
namespace {

// Thread-local pointer to the pool currently executing on this thread, used to
// detect nested/re-entrant `Run()` calls from inside worker threads.
thread_local const ARThreadPool* tls_current_pool = nullptr;

// Heuristic queue depth above which nested/contended `Run()` executes serially
// on the calling thread to prevent unbounded queue growth.
constexpr size_t kMaxFallbackQueueDepth = 1024;

#if defined(THREAD_SANITIZER)
// Avoid spin-burning under TSan so tests stay fast and exercise futex paths.
constexpr int kAdaptiveSpinIters = 0;
constexpr int kBarrierSpinIters = 0;
#else
// ~15-25us of pause iterations on modern x86_64/ARM64 cores.
constexpr int kAdaptiveSpinIters = 2000;
constexpr int kBarrierSpinIters = 512;
#endif

inline void CpuPause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#elif defined(__linux__) || defined(__APPLE__)
  sched_yield();
#elif defined(_WIN32)
  SwitchToThread();
#endif
}

#if defined(_WIN32)
struct Win32SynchApi {
  using WaitOnAddressFn = BOOL(WINAPI*)(volatile VOID*, PVOID, SIZE_T, DWORD);
  using WakeByAddressSingleFn = VOID(WINAPI*)(PVOID);
  using WakeByAddressAllFn = VOID(WINAPI*)(PVOID);

  WaitOnAddressFn wait_on_address = nullptr;
  WakeByAddressSingleFn wake_by_address_single = nullptr;
  WakeByAddressAllFn wake_by_address_all = nullptr;
};

const Win32SynchApi& GetWin32SynchApi() {
  // Resolve Windows 8+ WaitOnAddress / WakeByAddress* dynamically from the
  // always-loaded synch API set (matching MSVC STL and LLVM libc++), avoiding
  // an explicit synchronization.lib link dependency for downstream consumers.
  static const Win32SynchApi api = []() {
    Win32SynchApi resolved;
    HMODULE synch = GetModuleHandleW(L"api-ms-win-core-synch-l1-2-0.dll");
    if (synch != nullptr) {
      auto wait_fn = reinterpret_cast<Win32SynchApi::WaitOnAddressFn>(
          GetProcAddress(synch, "WaitOnAddress"));
      auto wake_single_fn =
          reinterpret_cast<Win32SynchApi::WakeByAddressSingleFn>(
              GetProcAddress(synch, "WakeByAddressSingle"));
      auto wake_all_fn = reinterpret_cast<Win32SynchApi::WakeByAddressAllFn>(
          GetProcAddress(synch, "WakeByAddressAll"));
      if (wait_fn != nullptr && wake_single_fn != nullptr &&
          wake_all_fn != nullptr) {
        resolved.wait_on_address = wait_fn;
        resolved.wake_by_address_single = wake_single_fn;
        resolved.wake_by_address_all = wake_all_fn;
      }
    }
    return resolved;
  }();
  return api;
}
#endif

inline void FutexWaitOnce(std::atomic<uint32_t>& word, uint32_t expected) {
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAIT_PRIVATE,
          expected, nullptr, nullptr, 0);
#elif defined(__APPLE__)
  constexpr uint32_t kUlCompareAndWait = 1;
  constexpr uint32_t kUlfNoErrno = 0x01000000;
  __ulock_wait(kUlCompareAndWait | kUlfNoErrno, &word, expected, 0);
#elif defined(_WIN32)
  const Win32SynchApi& api = GetWin32SynchApi();
  if (api.wait_on_address != nullptr) {
    api.wait_on_address(&word, &expected, sizeof(uint32_t), INFINITE);
  } else {
    SwitchToThread();
  }
#elif __cplusplus >= 202002L
  word.wait(expected, std::memory_order_acquire);
#else
  (void)word;
  (void)expected;
  CpuPause();
#endif
}

inline void FutexWake(std::atomic<uint32_t>& word, int count) {
  if (count <= 0) return;
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE,
          count, nullptr, nullptr, 0);
#elif defined(__APPLE__)
  constexpr uint32_t kUlCompareAndWait = 1;
  constexpr uint32_t kUlfWakeAll = 0x00000100;
  constexpr uint32_t kUlfNoErrno = 0x01000000;
  const uint32_t op =
      kUlCompareAndWait | kUlfNoErrno | (count > 1 ? kUlfWakeAll : 0);
  __ulock_wake(op, &word, 0);
#elif defined(_WIN32)
  const Win32SynchApi& api = GetWin32SynchApi();
  if (api.wake_by_address_single != nullptr) {
    if (count == 1) {
      api.wake_by_address_single(&word);
    } else {
      api.wake_by_address_all(&word);
    }
  }
#elif __cplusplus >= 202002L
  if (count == 1) {
    word.notify_one();
  } else {
    word.notify_all();
  }
#else
  (void)word;
  (void)count;
#endif
}

inline void FutexWakeAll(std::atomic<uint32_t>& word) {
  FutexWake(word, std::numeric_limits<int>::max());
}

void PinCurrentThreadIfRequested(const std::vector<int>& affinity, size_t idx) {
#if defined(__linux__)
  if (affinity.empty()) return;
  const int cpu = affinity[idx % affinity.size()];
  if (cpu < 0 || cpu >= CPU_SETSIZE) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
#else
  (void)affinity;
  (void)idx;
#endif
}

uint32_t Gcd(uint32_t a, uint32_t b) {
  while (b != 0) {
    const uint32_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

uint32_t FindCoprime(uint32_t n, uint32_t start) {
  if (n <= 2) return 1;
  uint32_t x = start % n;
  if (x == 0) x = 1;
  for (uint32_t tries = 0; tries < n; ++tries) {
    if (Gcd(x, n) == 1) return x;
    x = (x + 1) % n;
    if (x == 0) x = 1;
  }
  return 1;
}

// Cooperative state for concurrent or nested `Run()` calls. Held via
// `std::shared_ptr` so late-starting helper lambdas that wake up after the
// caller returns never touch freed memory or the caller's stack-allocated
// functor.
struct FallbackJob {
  static constexpr uint64_t kClosedBit = uint64_t{1} << 63;
  static constexpr uint64_t kActiveMask = kClosedBit - 1;

  using TaskFn = void (*)(void*, size_t);

  FallbackJob(size_t begin, size_t end, TaskFn fn_in, void* ctx_in)
      : next_task(begin), end_task(end), fn(fn_in), ctx(ctx_in) {}

  void ExecuteTasks() {
    for (;;) {
      const size_t t = next_task.fetch_add(1, std::memory_order_relaxed);
      if (ABSL_PREDICT_FALSE(t >= end_task)) break;
      fn(ctx, t);
    }
  }

  void HelperRun() {
    // Atomically join only if the caller has not closed the job.
    uint64_t s = state.load(std::memory_order_acquire);
    for (;;) {
      if ((s & kClosedBit) != 0) return;
      if (state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
        break;
      }
    }

    ExecuteTasks();

    const uint64_t prev = state.fetch_sub(1, std::memory_order_acq_rel);
    if ((prev & kClosedBit) != 0 && (prev & kActiveMask) == 1) {
      done_flag.store(1, std::memory_order_release);
      FutexWakeAll(done_flag);
    }
  }

  void CallerFinish() {
    // Close the job so no late-starting helper can enter `fn`.
    const uint64_t prev = state.fetch_or(kClosedBit, std::memory_order_acq_rel);
    if ((prev & kActiveMask) == 0) return;

    for (int i = 0; i < kBarrierSpinIters; ++i) {
      if ((state.load(std::memory_order_acquire) & kActiveMask) == 0) return;
      CpuPause();
    }
    while ((state.load(std::memory_order_acquire) & kActiveMask) != 0) {
      if (done_flag.load(std::memory_order_acquire) != 0) break;
      FutexWaitOnce(done_flag, 0);
    }
  }

  std::atomic<size_t> next_task;
  const size_t end_task;
  const TaskFn fn;
  void* const ctx;
  std::atomic<uint64_t> state{0};
  std::atomic<uint32_t> done_flag{0};
};

}  // namespace

struct ARThreadPool::WorkerThread {
  WorkerThread(const std::string& name_prefix, size_t worker_idx,
               absl::AnyInvocable<void() &&> body)
      : thread([name_prefix, worker_idx, body = std::move(body)]() mutable {
          char buf[16] = {};
          std::snprintf(buf, sizeof(buf), "%.10s-%zu", name_prefix.c_str(),
                        worker_idx);
#if defined(__linux__)
          pthread_setname_np(pthread_self(), buf);
#elif defined(__APPLE__)
          pthread_setname_np(buf);
#else
          (void)buf;
#endif
          std::move(body)();
        }) {}
  void Join() {
    if (thread.joinable()) {
      thread.join();
    }
  }
  std::thread thread;
};

ARThreadPool::ARThreadPool(size_t num_threads)
    : ARThreadPool(num_threads, Options{}) {}

ARThreadPool::ARThreadPool(size_t num_threads, Options options)
    : num_threads_(num_threads),
      options_(std::move(options)),
      wait_mode_(options_.wait_mode) {
  if (num_threads_ == 0) return;

  workers_ = std::make_unique<WorkerState[]>(num_threads_);
  fj_slots_ = std::make_unique<ForkJoinSlot[]>(num_threads_ + 1);

  const uint32_t total_slots = static_cast<uint32_t>(num_threads_ + 1);
  for (size_t w = 0; w < num_threads_; ++w) {
    WorkerState& worker = workers_[w];
    worker.index = w;
    const uint32_t my_slot = static_cast<uint32_t>(1 + w);
    const uint32_t coprime =
        FindCoprime(total_slots, static_cast<uint32_t>((w + 1) * 257 + 13));
    const size_t n_victims = std::min<size_t>(kMaxVictims, num_threads_);
    worker.num_victims = n_victims;
    uint32_t cur = my_slot;
    for (size_t i = 0; i < n_victims; ++i) {
      cur = (cur + coprime) % total_slots;
      if (cur == my_slot) {
        cur = (cur + 1) % total_slots;
      }
      worker.victims[i] = cur;
    }
  }

  threads_.reserve(num_threads_);
  for (size_t w = 0; w < num_threads_; ++w) {
    threads_.push_back(std::make_unique<WorkerThread>(
        options_.name_prefix, w, [this, w]() { WorkerLoop(w); }));
  }
}

ARThreadPool::~ARThreadPool() {
  if (num_threads_ == 0) return;
  stop_.store(true, std::memory_order_release);
  WakeWorkers(std::numeric_limits<int>::max());
  for (std::unique_ptr<WorkerThread>& t : threads_) {
    t->Join();
  }
}

void ARThreadPool::Schedule(absl::AnyInvocable<void()> fn) {
  if (num_threads_ == 0) {
    fn();
    return;
  }
  {
    absl::MutexLock lock(queue_mutex_);
    async_queue_.push_back(std::move(fn));
    queued_tasks_.fetch_add(1, std::memory_order_release);
  }
  WakeWorkers(1);
}

void ARThreadPool::SetWaitMode(WaitMode mode) {
  wait_mode_.store(mode, std::memory_order_release);
  if (mode == WaitMode::kSpin) {
    WakeWorkers(std::numeric_limits<int>::max());
  }
}

void ARThreadPool::RunImpl(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx) {
  // Fast path: external (non-worker) caller acquires the single-owner FJ slot.
  if (ABSL_PREDICT_TRUE(tls_current_pool != this) &&
      ABSL_PREDICT_TRUE(!fj_busy_.exchange(true, std::memory_order_acquire))) {
    RunForkJoinFastPath(begin, end, num_workers, fn, ctx);
    return;
  }

  // Contended or nested `Run()`: fall back to serial execution if the async
  // queue is heavily backlogged, otherwise dispatch a cooperative fallback job.
  if (QueueCount() >= kMaxFallbackQueueDepth) {
    for (size_t i = begin; i < end; ++i) {
      fn(ctx, i);
    }
    return;
  }
  RunForkJoinFallback(begin, end, num_workers, fn, ctx);
}

void ARThreadPool::RunForkJoinFastPath(size_t begin, size_t end,
                                       size_t num_workers, TaskFn fn,
                                       void* ctx) {
  const size_t total_tasks = end - begin;
  const size_t num_slots = 1 + num_workers;

  // Partition [begin, end) into `num_slots` contiguous slices.
  const size_t base = total_tasks / num_slots;
  const size_t rem = total_tasks % num_slots;
  size_t cur = begin;
  for (size_t s = 0; s < num_slots; ++s) {
    const size_t len = base + (s < rem ? 1 : 0);
    fj_slots_[s].next_task.store(cur, std::memory_order_relaxed);
    fj_slots_[s].end_task = cur + len;
    cur += len;
  }

  fj_fn_ = fn;
  fj_ctx_ = ctx;
  fj_num_slots_ = num_slots;
  fj_direct_map_ = (num_workers == num_threads_);
  fj_claimed_.store(0, std::memory_order_relaxed);

  // Advance epoch from ODD (closed) to EVEN non-zero (open).
  uint64_t open_epoch = fj_epoch_.load(std::memory_order_relaxed) + 1;
  if (ABSL_PREDICT_FALSE(static_cast<uint32_t>(open_epoch) == 0)) {
    open_epoch += 2;
  }
  const uint32_t ep32 = static_cast<uint32_t>(open_epoch);

  // Publish job to workers.
  fj_epoch_.store(open_epoch, std::memory_order_release);
  WakeWorkers(fj_direct_map_ ? std::numeric_limits<int>::max()
                             : static_cast<int>(num_workers));

  // Execute caller's primary slice (slot 0), then sweep remaining slots so all
  // tasks complete even if some workers are busy in async Schedule() tasks.
  DrainSlot(0, fn, ctx);
  for (size_t s = 1; s < num_slots; ++s) {
    if (fj_slots_[s].next_task.load(std::memory_order_relaxed) <
        fj_slots_[s].end_task) {
      DrainSlot(s, fn, ctx);
    }
  }

  // Close epoch (EVEN -> ODD) with full Dekker fence so any worker that enters
  // after this point observes the closed epoch, and any worker that entered
  // before this point is visible in `workers_[w].fj_entered`.
  fj_epoch_.store(open_epoch + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  // Wait only for workers that actually entered `ep32`.
  const uint32_t waiting_val = ep32 | 1U;
  for (size_t w = 0; w < num_threads_; ++w) {
    WorkerState& worker = workers_[w];
    uint32_t state = worker.fj_entered.load(std::memory_order_acquire);
    if (state != ep32) continue;

    for (int i = 0; i < kBarrierSpinIters; ++i) {
      CpuPause();
      state = worker.fj_entered.load(std::memory_order_acquire);
      if (state != ep32) break;
    }

    while (state == ep32 || state == waiting_val) {
      if (state == ep32) {
        if (!worker.fj_entered.compare_exchange_strong(
                state, waiting_val, std::memory_order_acq_rel,
                std::memory_order_acquire)) {
          continue;
        }
        state = waiting_val;
      }
      FutexWaitOnce(worker.fj_entered, waiting_val);
      state = worker.fj_entered.load(std::memory_order_acquire);
    }
  }

  fj_busy_.store(false, std::memory_order_release);
}

void ARThreadPool::RunForkJoinFallback(size_t begin, size_t end,
                                       size_t num_workers, TaskFn fn,
                                       void* ctx) {
  auto job = std::make_shared<FallbackJob>(begin, end, fn, ctx);
  {
    absl::MutexLock lock(queue_mutex_);
    for (size_t i = 0; i < num_workers; ++i) {
      async_queue_.push_back([job]() { job->HelperRun(); });
    }
    queued_tasks_.fetch_add(num_workers, std::memory_order_release);
  }
  WakeWorkers(static_cast<int>(num_workers));

  job->ExecuteTasks();
  job->CallerFinish();
}

void ARThreadPool::DrainSlot(size_t slot_idx, TaskFn fn, void* ctx) {
  ForkJoinSlot& slot = fj_slots_[slot_idx];
  const size_t slot_end = slot.end_task;
  for (;;) {
    const size_t t = slot.next_task.fetch_add(1, std::memory_order_relaxed);
    if (ABSL_PREDICT_FALSE(t >= slot_end)) break;
    fn(ctx, t);
  }
}

bool ARThreadPool::TryRunForkJoin(WorkerState& worker) {
  const uint64_t ep = fj_epoch_.load(std::memory_order_acquire);
  if ((ep & 1U) != 0 || ep == worker.last_fj_epoch) {
    return false;
  }

  const uint32_t ep32 = static_cast<uint32_t>(ep);
  // Dekker step 1: advertise participation in our own cache line.
  worker.fj_entered.store(ep32, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  // Dekker step 2: re-check that `ep` is still open before reading job state.
  if (fj_epoch_.load(std::memory_order_acquire) == ep) {
    worker.last_fj_epoch = ep;
    const TaskFn fn = fj_fn_;
    void* const ctx = fj_ctx_;
    const size_t num_slots = fj_num_slots_;
    const bool direct_map = fj_direct_map_;
    const size_t my_slot =
        direct_map ? (1 + worker.index)
                   : (1 + fj_claimed_.fetch_add(1, std::memory_order_relaxed));

    if (my_slot < num_slots) {
      DrainSlot(my_slot, fn, ctx);
      if (direct_map) {
        for (size_t i = 0; i < worker.num_victims; ++i) {
          const size_t v = worker.victims[i];
          if (fj_slots_[v].next_task.load(std::memory_order_relaxed) <
              fj_slots_[v].end_task) {
            DrainSlot(v, fn, ctx);
          }
        }
      } else {
        const size_t max_steals = std::min<size_t>(kMaxVictims, num_slots - 1);
        for (size_t step = 1; step <= max_steals; ++step) {
          const size_t v = (my_slot + step) % num_slots;
          if (fj_slots_[v].next_task.load(std::memory_order_relaxed) <
              fj_slots_[v].end_task) {
            DrainSlot(v, fn, ctx);
          }
        }
      }
    }
  }

  // Dekker step 3: clear participation; wake caller only if it parked on us.
  if (ABSL_PREDICT_FALSE(
          (worker.fj_entered.exchange(0, std::memory_order_acq_rel) & 1U) !=
          0)) {
    FutexWakeAll(worker.fj_entered);
  }
  return true;
}

bool ARThreadPool::TryRunAsyncTask() {
  if (queued_tasks_.load(std::memory_order_acquire) == 0) {
    return false;
  }
  absl::AnyInvocable<void()> task;
  {
    absl::MutexLock lock(queue_mutex_);
    if (async_queue_.empty()) {
      return false;
    }
    task = std::move(async_queue_.front());
    async_queue_.pop_front();
    queued_tasks_.fetch_sub(1, std::memory_order_relaxed);
  }
  task();
  return true;
}

bool ARThreadPool::HasWork(const WorkerState& worker) const {
  const uint64_t ep = fj_epoch_.load(std::memory_order_acquire);
  if ((ep & 1U) == 0 && ep != worker.last_fj_epoch) return true;
  if (queued_tasks_.load(std::memory_order_acquire) > 0) return true;
  if (stop_.load(std::memory_order_acquire)) return true;
  return false;
}

void ARThreadPool::WakeWorkers(int count) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (parked_workers_.load(std::memory_order_relaxed) > 0) {
    wake_word_.fetch_add(1, std::memory_order_release);
    FutexWake(wake_word_, count);
  }
}

void ARThreadPool::WorkerLoop(size_t worker_idx) {
  PinCurrentThreadIfRequested(options_.cpu_affinity, worker_idx);

  const ARThreadPool* const prev_pool = tls_current_pool;
  tls_current_pool = this;

  WorkerState& worker = workers_[worker_idx];
  for (;;) {
    if (TryRunForkJoin(worker)) continue;
    if (TryRunAsyncTask()) continue;

    if (stop_.load(std::memory_order_acquire)) {
      if (TryRunAsyncTask()) continue;
      break;
    }

    const WaitMode mode = wait_mode_.load(std::memory_order_relaxed);
    if (mode == WaitMode::kSpin) {
      CpuPause();
      continue;
    }

    if (mode == WaitMode::kAdaptiveSpin) {
      bool woke_early = false;
      for (int spin = 0; spin < kAdaptiveSpinIters; ++spin) {
        if (HasWork(worker) || wait_mode_.load(std::memory_order_relaxed) !=
                                   WaitMode::kAdaptiveSpin) {
          woke_early = true;
          break;
        }
        CpuPause();
      }
      if (woke_early) continue;
    }

    // Two-phase seq_cst park protocol (guaranteed zero lost wakeups).
    const uint32_t observed_wake = wake_word_.load(std::memory_order_acquire);
    if (HasWork(worker)) continue;
    parked_workers_.fetch_add(1, std::memory_order_seq_cst);
    if (!HasWork(worker) &&
        wake_word_.load(std::memory_order_acquire) == observed_wake &&
        wait_mode_.load(std::memory_order_acquire) != WaitMode::kSpin) {
      FutexWaitOnce(wake_word_, observed_wake);
    }
    parked_workers_.fetch_sub(1, std::memory_order_relaxed);
  }

  tls_current_pool = prev_pool;
}

ARThreadPool* ArrayRecordGlobalPool() {
  static ARThreadPool* pool_ = []() -> ARThreadPool* {
    ARThreadPool::Options options;
    options.name_prefix = "ArrayRecordGlobalPool";
    return new ARThreadPool(absl::GetFlag(FLAGS_array_record_global_pool_size),
                            std::move(options));
  }();
  return pool_;
}

}  // namespace array_record
