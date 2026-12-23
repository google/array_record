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

#ifndef ARRAY_RECORD_CPP_THREAD_POOL_H_
#define ARRAY_RECORD_CPP_THREAD_POOL_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"

namespace array_record {

// Hybrid thread pool designed specifically for ArrayRecord's parallel I/O,
// compression, and bulk decoding workloads.
//
// Design Rationale (why a dedicated pool API instead of a `Schedule()`-only
// thread pool):
//   1. Zero-allocation fork-join `Run()` vs. per-task `Schedule()`:
//      Traditional `Schedule()`-only thread pools heap-allocate a closure and
//      contend on a shared queue mutex on every dispatch, adding tens of
//      microseconds of overhead to short parallel loops. `ARThreadPool::Run()`
//      publishes a single cache-line-aligned epoch to pre-allocated per-worker
//      range slots, balances work via lock-free coprime work-stealing, and
//      synchronizes completion with a Dekker-fenced per-worker OS futex
//      barrier.
//   2. Configurable idle wait modes (`kBlock`, `kAdaptiveSpin`, `kSpin`):
//      `kBlock` (default) parks idle workers on OS futexes (0% idle CPU),
//      `kAdaptiveSpin` (~20us spin before parking) hides futex wake latency on
//      bursty loops, and `kSpin` minimizes barrier latency on dedicated cores.
//   3. CPU affinity / socket pinning (`Options::cpu_affinity`):
//      Pinning workers to a single NUMA socket or dedicated physical cores
//      prevents OS scheduler migration and cross-socket cache-line bouncing on
//      multi-socket servers.
//   4. Unified, minimal-dependency implementation:
//      Supports both synchronous `Run()` and move-only asynchronous
//      `Schedule(absl::AnyInvocable<void()>)` without requiring `Eigen`.
//
// Measured performance impact (2M-element Linear Regression Coding bulk
// benchmarks on dual-socket Intel Xeon Ice Lake, 48 physical cores):
//   * 8T `books` (uint32): bulk decode 20.9 -> 41-45 G/s (~2.0x in `kBlock`,
//     62 G/s with pinned `kSpin`); bulk encode 5.64 -> 7.3 G/s (~1.3x).
//   * 8T `fb` (uint64): bulk decode 14.0 -> 18.0-18.6 G/s (~1.3x in `kBlock`,
//     20.3 G/s with pinned `kSpin`); bulk encode 3.34 -> 4.2-4.4 G/s (~1.3x).
//   * 24T / 48T pinned `kSpin`: bulk decode scales to 154 G/s (24T single
//     socket) and 171 G/s (48T dual socket) on `books`, and 94-112 G/s on `fb`.
//
// Callers passing a pool to `ArrayRecordReader`, `ArrayRecordWriter`, or
// `ParallelFor` interact via `ARThreadPoolRef` below, which accepts
// `ARThreadPool*` with zero overhead on the fork-join fast path.
class ARThreadPool {
 public:
  // Controls how idle worker threads wait for new work.
  enum class WaitMode : uint8_t {
    // Workers park on the OS futex immediately when idle (0% idle CPU).
    kBlock = 0,
    // Workers spin briefly (~20us) after finishing work before parking on the
    // OS futex. Eliminates futex wake latency on back-to-back `Run()` bursts
    // while dropping to 0% CPU when idle.
    kAdaptiveSpin = 1,
    // Workers spin continuously while idle for minimum wake latency on
    // dedicated cores (burns CPU while idle).
    kSpin = 2,
  };

  struct Options {
    std::string name_prefix = "ARThreadPool";
    WaitMode wait_mode = WaitMode::kBlock;
    // Optional OS CPU affinity list (Linux only; ignored on other platforms).
    // When non-empty, worker `i` is pinned to `cpu_affinity[i % size]`.
    std::vector<int> cpu_affinity;
  };

  explicit ARThreadPool(size_t num_threads);
  ARThreadPool(size_t num_threads, Options options);

  // Drains all previously scheduled asynchronous tasks and joins all workers.
  ~ARThreadPool();

  ARThreadPool(const ARThreadPool&) = delete;
  ARThreadPool& operator=(const ARThreadPool&) = delete;

  // Schedules an asynchronous fire-and-forget task. Thread-safe and safe to
  // call from inside worker threads. If `NumThreads() == 0`, executes inline.
  void Schedule(absl::AnyInvocable<void()> fn);

  // Schedules an asynchronous task and returns true (compatibility wrapper).
  bool TrySchedule(absl::AnyInvocable<void()> fn) {
    Schedule(std::move(fn));
    return true;
  }

  // Returns the number of worker threads owned by this pool.
  size_t NumThreads() const { return num_threads_; }
  size_t num_threads() const { return num_threads_; }

  // Returns the approximate number of queued asynchronous tasks.
  size_t QueueCount() const {
    return queued_tasks_.load(std::memory_order_relaxed);
  }
  size_t queue_count() const { return QueueCount(); }

  // Updates the idle wait mode for worker threads. Thread-safe.
  void SetWaitMode(WaitMode mode);

  // Executes `fn(task_idx)` for every `task_idx` in `[begin, end)` across the
  // calling thread and up to `max_parallelism - 1` pool workers.
  //
  // Thread-safe and re-entrant:
  //   - Uncontended external callers take the zero-allocation, lock-free
  //     fork-join fast path (static per-worker slices + work-stealing).
  //   - Concurrent callers or nested calls from inside a worker take a
  //     deadlock-free cooperative fallback path where the caller also drains
  //     work directly.
  template <typename Fn>
  void Run(size_t begin, size_t end, Fn&& fn,
           size_t max_parallelism = std::numeric_limits<size_t>::max()) {
    if (begin >= end) return;
    const size_t total_tasks = end - begin;
    if (total_tasks == 1 || max_parallelism <= 1 || num_threads_ == 0) {
      for (size_t i = begin; i < end; ++i) {
        fn(i);
      }
      return;
    }
    const size_t num_workers =
        std::min({num_threads_, total_tasks - 1, max_parallelism - 1});
    auto trampoline = [](void* ctx, size_t task_idx) {
      (*static_cast<std::remove_reference_t<Fn>*>(ctx))(task_idx);
    };
    RunImpl(begin, end, num_workers, trampoline, &fn);
  }

 private:
  static constexpr size_t kCacheLineSize = 64;
  static constexpr size_t kMaxVictims = 4;

  using TaskFn = void (*)(void* ctx, size_t task_idx);

  struct WorkerThread;

  struct alignas(kCacheLineSize) ForkJoinSlot {
    std::atomic<size_t> next_task{0};
    size_t end_task = 0;
  };

  struct alignas(kCacheLineSize) WorkerState {
    // Dekker-synchronized participation marker for the active fast-path FJ
    // epoch:
    //   0           -> worker is not executing a fast-path FJ job.
    //   ep32 (even) -> worker is executing epoch `ep32`, caller not parked.
    //   ep32 | 1    -> worker is executing epoch `ep32`, caller parked on this
    //                  futex word and must be woken on exit.
    std::atomic<uint32_t> fj_entered{0};
    uint64_t last_fj_epoch = 0;
    size_t index = 0;
    size_t num_victims = 0;
    std::array<uint32_t, kMaxVictims> victims{};
  };

  void RunImpl(size_t begin, size_t end, size_t num_workers, TaskFn fn,
               void* ctx);
  void RunForkJoinFastPath(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx);
  void RunForkJoinFallback(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx);

  void WorkerLoop(size_t worker_idx);
  bool TryRunForkJoin(WorkerState& worker);
  bool TryRunAsyncTask();
  bool HasWork(const WorkerState& worker) const;
  void DrainSlot(size_t slot_idx, TaskFn fn, void* ctx);
  void WakeWorkers(int count);

  const size_t num_threads_;
  const Options options_;

  // Per-worker state and pre-allocated fast-path fork-join range slots
  // (1 + num_threads_ slots: slot 0 is the caller, 1..num_threads_ are
  // workers). Stored in unique_ptr arrays so elements never move and keep
  // cache-line alignment.
  std::unique_ptr<WorkerState[]> workers_;
  std::unique_ptr<ForkJoinSlot[]> fj_slots_;

  // Fast-path fork-join coordination.
  // `fj_epoch_` is ODD when closed (initial = 1) and EVEN non-zero when open.
  alignas(kCacheLineSize) std::atomic<bool> fj_busy_{false};
  alignas(kCacheLineSize) std::atomic<uint64_t> fj_epoch_{1};
  alignas(kCacheLineSize) std::atomic<size_t> fj_claimed_{0};
  TaskFn fj_fn_ = nullptr;
  void* fj_ctx_ = nullptr;
  size_t fj_num_slots_ = 0;
  bool fj_direct_map_ = false;

  // Unified sleep/wake state for idle workers.
  alignas(kCacheLineSize) std::atomic<uint32_t> wake_word_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> parked_workers_{0};
  alignas(kCacheLineSize) std::atomic<WaitMode> wait_mode_{WaitMode::kBlock};
  alignas(kCacheLineSize) std::atomic<bool> stop_{false};

  // General asynchronous task queue (`Schedule` and contended `Run` fallback).
  alignas(kCacheLineSize) std::atomic<size_t> queued_tasks_{0};
  absl::Mutex queue_mutex_;
  std::deque<absl::AnyInvocable<void()>> async_queue_
      ABSL_GUARDED_BY(queue_mutex_);

  std::vector<std::unique_ptr<WorkerThread>> threads_;
};

// Lightweight, non-owning handle to a thread pool accepted by
// `ArrayRecordReader`, `ArrayRecordWriter`, and `ParallelFor`.
//
// Because `ARThreadPool` introduces a fork-join `Run()` API, wait modes, and
// CPU affinity options that are not part of a generic `Schedule()`-only pool
// interface, `ARThreadPoolRef` serves as the uniform parameter type:
//   * Passing `ARThreadPool*` (including `ArrayRecordGlobalPool()`) dispatches
//     directly to `ARThreadPool::Run()` with zero virtual dispatch or
//     allocation overhead.
//   * Passing `nullptr` (or default-constructing) executes serially on the
//     calling thread.
class ARThreadPoolRef {
 public:
  ARThreadPoolRef() = default;
  ARThreadPoolRef(std::nullptr_t) {}  // NOLINT(google-explicit-constructor)
  // NOLINTNEXTLINE(google-explicit-constructor)
  ARThreadPoolRef(ARThreadPool* pool) : ar_pool_(pool) {}

  explicit operator bool() const {
    return ar_pool_ != nullptr;
  }
  bool operator==(std::nullptr_t) const { return !static_cast<bool>(*this); }
  bool operator!=(std::nullptr_t) const { return static_cast<bool>(*this); }

  ARThreadPool* ar_pool() const { return ar_pool_; }

  size_t NumThreads() const {
    if (ar_pool_ != nullptr) return ar_pool_->NumThreads();
    return 0;
  }
  size_t num_threads() const { return NumThreads(); }

  void Schedule(absl::AnyInvocable<void()> fn) const {
    if (ar_pool_ != nullptr) {
      ar_pool_->Schedule(std::move(fn));
      return;
    }
    fn();
  }

  template <typename Fn>
  void Run(size_t begin, size_t end, Fn&& fn,
           size_t max_parallelism =
               std::numeric_limits<size_t>::max()) const {
    if (ar_pool_ != nullptr) {
      ar_pool_->Run(begin, end, std::forward<Fn>(fn), max_parallelism);
      return;
    }
    for (size_t i = begin; i < end; ++i) {
      fn(i);
    }
  }

 private:
  ARThreadPool* ar_pool_ = nullptr;
};

ARThreadPool* ArrayRecordGlobalPool();

}  // namespace array_record

#endif  // ARRAY_RECORD_CPP_THREAD_POOL_H_
