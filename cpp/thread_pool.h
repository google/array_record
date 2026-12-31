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
//   1. Zero-closure-allocation fork-join `Run()` vs. per-task `Schedule()`:
//      Traditional `Schedule()`-only thread pools heap-allocate a closure and
//      contend on a shared queue mutex on every dispatch, adding tens of
//      microseconds of overhead to short parallel loops. `ARThreadPool::Run()`
//      publishes a single cache-line-aligned epoch to pre-allocated per-worker
//      range slots (zero closure/queue allocation), balances work via lock-free
//      coprime work-stealing, and synchronizes completion with a Dekker-fenced
//      per-worker OS futex barrier. Additional pre-allocated lock-free
//      concurrent fork-join slots handle multi-caller and nested `Run()`
//      without mutex or closure heap overhead.
//   2. Socket-aware two-tier LIFO parking & sharded async `Schedule()` queues:
//      Workers are split into a single-socket primary tier and an elastic
//      overflow tier that spawns and scales up lazily only for I/O-bound or
//      deeply oversubscribed workloads. Each worker parks on its own
//      cache-line-aligned futex word in a LIFO idle stack with binary-tree
//      chained wakeup, avoiding kernel futex contention and macOS/Windows
//      broadcast thundering herds. Asynchronous `Schedule()` pushes into
//      sharded circular ring buffers with inline context storage and suppresses
//      redundant wakeups when idle-awake workers already cover the queue.
//   3. Unified, minimal-dependency implementation:
//      Supports both synchronous `Run()` and move-only asynchronous
//      `Schedule(absl::AnyInvocable<void() &&>)` without requiring `Eigen`.
//
// Callers passing a pool to `ArrayRecordReader`, `ArrayRecordWriter`, or
// `ParallelFor` interact via `ARThreadPoolRef` below, which accepts
// `ARThreadPool*` with zero overhead on the fork-join fast path.
class ARThreadPool {
 public:
  struct Options {
    std::string name_prefix = "ARThreadPool";
    // Number of primary (single-socket) workers kept warm and woken first in
    // LIFO order. `0` auto-detects the single-socket physical core count
    // (clamped to `num_threads` and container CPU quota). Workers in
    // `[primary_threads, num_threads)` form an elastic overflow tier that is
    // woken only when workloads are I/O-bound or deeply oversubscribed.
    size_t primary_threads = 0;
    // When true, worker threads are spawned lazily on demand: 0 threads at
    // construction, primary workers on the first `Run()` or `Schedule()`, and
    // overflow workers only on elastic I/O scale-up or oversubscription.
    bool lazy_threads = false;
    // Note: Configurable idle wait modes (spin/adaptive-spin) and explicit OS
    // CPU affinity pinning may be added here in the future if dedicated-core
    // workloads require them.
  };

  explicit ARThreadPool(size_t num_threads);
  ARThreadPool(size_t num_threads, Options options);

  // Drains all previously scheduled asynchronous tasks and joins all workers.
  ~ARThreadPool();

  ARThreadPool(const ARThreadPool&) = delete;
  ARThreadPool& operator=(const ARThreadPool&) = delete;

  // Schedules an asynchronous fire-and-forget task. Thread-safe and safe to
  // call from inside worker threads. If `NumThreads() == 0`, executes inline.
  void Schedule(absl::AnyInvocable<void() &&> fn);

  // Returns the maximum number of worker threads owned by this pool.
  size_t NumThreads() const { return num_threads_; }

  // Returns the number of primary (single-socket) workers woken first.
  size_t PrimaryThreads() const { return primary_threads_; }

  // Returns the number of OS worker threads currently spawned.
  size_t SpawnedThreads() const {
    return spawned_threads_.load(std::memory_order_relaxed);
  }

  // Returns the approximate number of queued asynchronous tasks.
  size_t QueueCount() const {
    return queued_tasks_.load(std::memory_order_relaxed);
  }

  // Executes `fn(task_idx)` for every `task_idx` in `[begin, end)` across the
  // calling thread and up to `max_parallelism - 1` pool workers.
  //
  // Thread-safe and re-entrant:
  //   - Uncontended external callers take the lock-free fork-join fast path
  //     (static per-worker slices + coprime work-stealing).
  //   - Additional concurrent external callers or nested calls from inside a
  //     worker take pre-allocated lock-free concurrent fork-join slots (zero
  //     closure heap allocation, zero mutex), falling back to a deadlock-free
  //     cooperative queue only if all concurrent slots are saturated.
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
    if constexpr (std::is_function_v<std::remove_reference_t<Fn>>) {
      auto fn_ptr = &fn;
      auto trampoline = [](void* ctx, size_t task_idx) {
        (*static_cast<decltype(&fn_ptr)>(ctx))(task_idx);
      };
      RunImpl(begin, end, num_workers, trampoline, &fn_ptr);
    } else {
      auto trampoline = [](void* ctx, size_t task_idx) {
        (*static_cast<std::remove_reference_t<Fn>*>(ctx))(task_idx);
      };
      RunImpl(begin, end, num_workers, trampoline,
              const_cast<void*>(static_cast<const void*>(&fn)));
    }
  }

 private:
  static constexpr size_t kCacheLineSize = 64;
  static constexpr size_t kNumConcFjSlots = 16;
  static constexpr size_t kMaxAsyncShards = 16;
  static constexpr uint32_t kNoWorker = std::numeric_limits<uint32_t>::max();
  // Low 2 bits of `fj_entered` encode caller wait type (open epochs are
  // multiples of 4).
  static constexpr uint32_t kFjOsWaitBit = 1U;
  static constexpr uint32_t kFjFiberWaitBit = 2U;
  static constexpr uint32_t kFjWaitMask = kFjOsWaitBit | kFjFiberWaitBit;

  using TaskFn = void (*)(void* ctx, size_t task_idx);

  struct WorkerThread;

  struct alignas(kCacheLineSize) ForkJoinSlot {
    std::atomic<size_t> next_task{0};
    size_t end_task = 0;
  };

  // Pre-allocated lock-free slot for concurrent or nested `Run()` callers.
  struct alignas(kCacheLineSize) ConcurrentFjSlot {
    static constexpr uint32_t kClosedBit = uint32_t{1} << 31;
    static constexpr uint32_t kWaitingBit = uint32_t{1} << 30;
    static constexpr uint32_t kFiberWaitingBit = uint32_t{1} << 29;
    static constexpr uint32_t kActiveMask = kFiberWaitingBit - 1;

    std::atomic<uint32_t> state{kClosedBit};
    std::atomic<size_t> next_task{0};
    std::atomic<size_t> end_task{0};
    std::atomic<size_t> max_helpers{0};
    TaskFn fn = nullptr;
    void* ctx = nullptr;
  };

  struct AsyncTask {
    absl::AnyInvocable<void() &&> fn;
  };

  // Sharded circular ring buffer for `Schedule()` tasks (zero steady-state
  // allocations; workers skip empty shards via `count` without locking).
  struct alignas(kCacheLineSize) AsyncShard {
    std::atomic<size_t> count{0};
    absl::Mutex mutex;
    std::vector<AsyncTask> buf ABSL_GUARDED_BY(mutex);
    size_t head ABSL_GUARDED_BY(mutex) = 0;
    size_t size ABSL_GUARDED_BY(mutex) = 0;
  };

  // LIFO idle-worker stack for a wakeup tier (primary single-socket tier or
  // elastic overflow tier). Guarded by an `absl::Mutex` held only for O(1)
  // doubly-linked list pointer updates (never across syscalls), avoiding
  // spinlock preemption livelock on oversubscribed containers.
  struct alignas(kCacheLineSize) IdleTier {
    std::atomic<uint32_t> parked_count{0};
    std::atomic<uint32_t> wake_budget{0};
    absl::Mutex mutex;
    uint32_t head ABSL_GUARDED_BY(mutex) = kNoWorker;
  };

  struct alignas(kCacheLineSize) WorkerState {
    // Dekker-synchronized participation marker for the primary fast-path FJ
    // epoch (open epochs are non-zero multiples of 4):
    //   0             -> worker is not executing a fast-path FJ job.
    //   ep32          -> worker is executing epoch `ep32`, no caller parked.
    //   ep32 | 1      -> OS-thread caller parked on `fj_entered` futex.
    std::atomic<uint32_t> fj_entered{0};
    // Per-worker LIFO sleep/wake futex word: 1 = parked in IdleTier, 0 = awake.
    std::atomic<uint32_t> park_word{0};
    uint64_t last_fj_epoch = 0;
    size_t index = 0;
    uint32_t idle_prev = kNoWorker;
    uint32_t idle_next = kNoWorker;
    bool in_idle_list = false;
    bool is_overflow = false;
    uint32_t coprime = 1;
    uint32_t primary_coprime = 1;
  };

  void RunImpl(size_t begin, size_t end, size_t num_workers, TaskFn fn,
               void* ctx);
  void RunForkJoinFastPath(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx);
  void RunConcurrentForkJoin(size_t slot_idx, size_t begin, size_t end,
                             size_t num_workers, TaskFn fn, void* ctx);
  void RunForkJoinFallback(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx);

  void WorkerLoop(size_t worker_idx);
  bool TryRunForkJoin(WorkerState& worker);
  bool TryRunConcurrentForkJoin(WorkerState& worker);
  bool TryRunAsyncTask(size_t worker_idx);
  bool HasWork(const WorkerState& worker) const;
  void DrainSlot(size_t slot_idx, TaskFn fn, void* ctx);
  void EnqueueAsyncTask(size_t shard_idx, AsyncTask&& task);
  bool TryPopFromShard(size_t shard_idx, AsyncTask& out);
  void EnsurePrimaryThreads();
  void EnsureOverflowThreads();
  void WakeTier(IdleTier& tier, size_t count, bool allow_chain);
  void WakeAllTier(IdleTier& tier);
  void WakeWorkers(size_t count, bool allow_overflow);
  void ParkWorker(WorkerState& worker, IdleTier& tier);
  void UnlinkIdleLocked(WorkerState& worker, IdleTier& tier)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(tier.mutex);
  void RecordIoSample(uint64_t wall_ns, uint64_t cpu_ns);

  const size_t num_threads_;
  const Options options_;
  size_t primary_threads_ = 0;
  size_t num_async_shards_ = 0;

  // Per-worker state and pre-allocated primary fast-path fork-join range slots
  // (1 + num_threads_ slots: slot 0 is the caller, 1..num_threads_ are
  // workers). Stored in unique_ptr arrays so elements never move and keep
  // cache-line alignment.
  std::unique_ptr<WorkerState[]> workers_;
  std::unique_ptr<ForkJoinSlot[]> fj_slots_;
  std::unique_ptr<ConcurrentFjSlot[]> conc_slots_;
  std::unique_ptr<AsyncShard[]> async_shards_;

  // Primary fast-path fork-join coordination.
  // `fj_epoch_` is non-zero multiple of 4 when open, and `(open + 1)` when
  // closed (initial = 1).
  alignas(kCacheLineSize) std::atomic<bool> fj_busy_{false};
  alignas(kCacheLineSize) std::atomic<uint64_t> fj_epoch_{1};
  alignas(kCacheLineSize) std::atomic<size_t> fj_claimed_{0};
  alignas(kCacheLineSize) std::atomic<bool> fj_overflow_open_{false};
  std::atomic<size_t> fj_overflow_claimed_{0};
  std::atomic<size_t> fj_max_overflow_helpers_{0};
  alignas(kCacheLineSize) TaskFn fj_fn_ = nullptr;
  void* fj_ctx_ = nullptr;
  size_t fj_num_slots_ = 0;
  bool fj_direct_map_ = false;
  std::atomic<bool> fj_primary_only_{false};

  // Concurrent / nested lock-free fork-join bitmasks (untouched on single-caller
  // primary FJ fast path to avoid cache-line invalidation).
  alignas(kCacheLineSize) std::atomic<uint32_t> conc_slot_claimed_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> conc_active_mask_{0};

  // Two-tier LIFO idle stacks: primary (single-socket) and elastic overflow.
  IdleTier primary_idle_;
  IdleTier overflow_idle_;

  // Elastic I/O scale-up hysteresis counter (>0 -> wake overflow tier eagerly
  // for I/O-bound batches; decays back to 0 on CPU-bound batches).
  alignas(kCacheLineSize) std::atomic<uint32_t> io_scale_budget_{0};
  alignas(kCacheLineSize) std::atomic<bool> stop_{false};

  // Asynchronous task queue counters and shard hints.
  alignas(kCacheLineSize) std::atomic<size_t> queued_tasks_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> async_busy_workers_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> async_hot_catchers_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> async_push_cursor_{0};
  alignas(kCacheLineSize) std::atomic<uint32_t> async_last_shard_{0};

  // Lazy thread spawning state.
  alignas(kCacheLineSize) std::atomic<size_t> spawned_threads_{0};
  absl::Mutex spawn_mutex_;
  std::vector<std::unique_ptr<WorkerThread>> threads_;
};

// Lightweight, non-owning handle to a thread pool accepted by
// `ArrayRecordReader`, `ArrayRecordWriter`, and `ParallelFor`.
//
// Because `ARThreadPool` introduces a fork-join `Run()` API that is not part of
// a generic `Schedule()`-only pool interface, `ARThreadPoolRef` serves as the
// uniform parameter type:
//   * Passing `ARThreadPool*` (including `ArrayRecordGlobalPool()`) dispatches
//     directly to `ARThreadPool::Run()` with zero virtual dispatch or closure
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
  friend bool operator==(std::nullptr_t, ARThreadPoolRef ref) {
    return !static_cast<bool>(ref);
  }
  friend bool operator!=(std::nullptr_t, ARThreadPoolRef ref) {
    return static_cast<bool>(ref);
  }

  size_t NumThreads() const {
    if (ar_pool_ != nullptr) return ar_pool_->NumThreads();
    return 0;
  }

  void Schedule(absl::AnyInvocable<void() &&> fn) const {
    if (ar_pool_ != nullptr) {
      ar_pool_->Schedule(std::move(fn));
      return;
    }
    std::move(fn)();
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
