/* Copyright 2026 Google LLC. All Rights Reserved.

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
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include <thread>

namespace array_record {
namespace {

std::atomic<size_t> g_plain_fn_sum{0};
void PlainFunctionTask(size_t i) {
  g_plain_fn_sum.fetch_add(i + 1, std::memory_order_relaxed);
}

TEST(ARThreadPoolTest, ZeroThreadPoolRunsInline) {
  ARThreadPool pool(0);
  EXPECT_EQ(pool.NumThreads(), 0);

  int scheduled_sum = 0;
  pool.Schedule([&]() { scheduled_sum += 42; });
  EXPECT_EQ(scheduled_sum, 42);

  std::vector<int> values(100, 0);
  pool.Run(0, values.size(), [&](size_t i) { values[i] = static_cast<int>(i); });
  for (size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], static_cast<int>(i));
  }
}

TEST(ARThreadPoolTest, ScheduleMoveOnlyAndDrainOnDestruct) {
  constexpr int kNumTasks = 4000;
  std::atomic<int> completed{0};
  {
    ARThreadPool pool(4);
    for (int i = 0; i < kNumTasks; ++i) {
      auto payload = std::make_unique<int>(1);
      pool.Schedule([p = std::move(payload), &completed, &pool, i]() {
        completed.fetch_add(*p, std::memory_order_relaxed);
        // Recursively schedule a child task on every 8th task.
        if ((i & 7) == 0) {
          pool.Schedule(
              [&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
        }
      });
    }
  }  // Destructor must drain all tasks (including recursively scheduled ones).
  EXPECT_EQ(completed.load(std::memory_order_acquire),
            kNumTasks + kNumTasks / 8);
}

TEST(ARThreadPoolTest, RunCoversAllRangesAndMaxParallelism) {
  ARThreadPool pool(8);
  EXPECT_EQ(pool.NumThreads(), 8);

  // Empty and inverted ranges should be no-ops.
  std::atomic<int> called{0};
  pool.Run(5, 5, [&](size_t) { called.fetch_add(1); });
  pool.Run(10, 5, [&](size_t) { called.fetch_add(1); });
  EXPECT_EQ(called.load(), 0);

  for (size_t begin : {size_t{0}, size_t{7}}) {
    for (size_t count : {size_t{1}, size_t{3}, size_t{8}, size_t{9}, size_t{37},
                         size_t{1000}}) {
      for (size_t max_p : {size_t{1}, size_t{2}, size_t{4}, size_t{8},
                           size_t{64}}) {
        std::vector<std::atomic<int>> hits(begin + count);
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);

        pool.Run(
            begin, begin + count,
            [&](size_t idx) { hits[idx].fetch_add(1, std::memory_order_relaxed); },
            max_p);

        for (size_t i = 0; i < begin; ++i) {
          EXPECT_EQ(hits[i].load(), 0);
        }
        for (size_t i = begin; i < begin + count; ++i) {
          EXPECT_EQ(hits[i].load(), 1);
        }
      }
    }
  }
}

TEST(ARThreadPoolTest, ConcurrentRunFromMultipleExternalThreads) {
  ARThreadPool pool(8);
  constexpr int kCallers = 6;
  constexpr int kIterations = 150;
  constexpr size_t kTasks = 257;

  std::vector<std::thread> callers;
  callers.reserve(kCallers);
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&]() {
      std::vector<int> out(kTasks, 0);
      for (int iter = 0; iter < kIterations; ++iter) {
        std::fill(out.begin(), out.end(), 0);
        pool.Run(0, kTasks, [&](size_t i) { out[i] = static_cast<int>(i + 1); });
        for (size_t i = 0; i < kTasks; ++i) {
          ASSERT_EQ(out[i], static_cast<int>(i + 1));
        }
      }
    });
  }
  for (std::thread& t : callers) {
    t.join();
  }
}

TEST(ARThreadPoolTest, NestedRunNeverDeadlocks) {
  ARThreadPool pool(4);
  constexpr size_t kOuter = 16;
  constexpr size_t kInner = 32;
  std::vector<std::atomic<int>> grid(kOuter * kInner);
  for (auto& cell : grid) cell.store(0, std::memory_order_relaxed);

  pool.Run(0, kOuter, [&](size_t i) {
    pool.Run(0, kInner, [&](size_t j) {
      grid[i * kInner + j].fetch_add(1, std::memory_order_relaxed);
    });
  });

  for (size_t k = 0; k < grid.size(); ++k) {
    EXPECT_EQ(grid[k].load(), 1);
  }
}

TEST(ARThreadPoolTest, NestedRunInsideScheduleNeverDeadlocks) {
  ARThreadPool pool(4);
  constexpr int kScheduled = 16;
  constexpr size_t kInner = 64;
  absl::BlockingCounter done(kScheduled);
  std::atomic<size_t> total{0};

  for (int s = 0; s < kScheduled; ++s) {
    pool.Schedule([&]() {
      pool.Run(0, kInner, [&](size_t) {
        total.fetch_add(1, std::memory_order_relaxed);
      });
      done.DecrementCount();
    });
  }
  done.Wait();
  EXPECT_EQ(total.load(), kScheduled * kInner);
}

TEST(ARThreadPoolTest, RunCompletesWhenAllWorkersBlockedInSchedule) {
  constexpr size_t kWorkers = 4;
  ARThreadPool pool(kWorkers);
  absl::BlockingCounter all_blocked(kWorkers);
  absl::Notification release_workers;
  absl::BlockingCounter all_released(kWorkers);

  // Occupy every worker thread in a blocking Schedule() task.
  for (size_t w = 0; w < kWorkers; ++w) {
    pool.Schedule([&]() {
      all_blocked.DecrementCount();
      release_workers.WaitForNotification();
      all_released.DecrementCount();
    });
  }
  all_blocked.Wait();

  // Synchronous Run() must still complete immediately by draining all slices
  // on the calling thread without waiting on the blocked workers.
  constexpr size_t kTasks = 500;
  std::vector<int> out(kTasks, 0);
  pool.Run(0, kTasks, [&](size_t i) { out[i] = static_cast<int>(i + 7); });
  for (size_t i = 0; i < kTasks; ++i) {
    EXPECT_EQ(out[i], static_cast<int>(i + 7));
  }

  release_workers.Notify();
  all_released.Wait();
}

TEST(ARThreadPoolTest, StealsAcrossAllSlotsWhenWorkersBusyAndOnSkewedTail) {
  // 1. Even when >4 workers are blocked in Schedule(), remaining free workers
  //    must steal across all slots rather than stopping after 4 victims.
  constexpr size_t kWorkers = 10;
  constexpr size_t kBlocked = 6;
  ARThreadPool::Options opts;
  opts.primary_threads = kWorkers;
  ARThreadPool pool(kWorkers, std::move(opts));

  absl::BlockingCounter blocked_ready(kBlocked);
  absl::Notification release_blocked;
  absl::BlockingCounter blocked_done(kBlocked);
  for (size_t w = 0; w < kBlocked; ++w) {
    pool.Schedule([&]() {
      blocked_ready.DecrementCount();
      release_blocked.WaitForNotification();
      blocked_done.DecrementCount();
    });
  }
  blocked_ready.Wait();

  constexpr size_t kTasks = 40;
  std::vector<std::atomic<int>> hits(kTasks);
  for (auto& h : hits) h.store(0, std::memory_order_relaxed);
  std::atomic<size_t> worker_tasks{0};
  // Track caller thread via thread_local marker so it works on all platforms.
  static thread_local bool is_caller = false;
  is_caller = true;
  pool.Run(0, kTasks, [&](size_t i) {
    absl::SleepFor(absl::Milliseconds(2));
    hits[i].fetch_add(1, std::memory_order_relaxed);
    if (!is_caller) {
      worker_tasks.fetch_add(1, std::memory_order_relaxed);
    }
  });
  is_caller = false;

  for (size_t i = 0; i < kTasks; ++i) {
    EXPECT_EQ(hits[i].load(), 1);
  }
  // 4 free workers should steal a substantial share of the 40 tasks (not leave
  // ~30+ tasks to the caller's serial sweep).
  EXPECT_GE(worker_tasks.load(), kTasks / 3);

  release_blocked.Notify();
  blocked_done.Wait();

  // 2. Skewed-tail non-direct-map run (max_parallelism < NumThreads) uses
  //    coprime full-slot stealing so multiple workers help on tail tasks.
  constexpr size_t kSkewTasks = 160;
  constexpr size_t kSlowTail = 8;
  std::atomic<size_t> slow_worker_tasks{0};
  is_caller = true;
  pool.Run(
      0, kSkewTasks,
      [&](size_t i) {
        if (i >= kSkewTasks - kSlowTail) {
          absl::SleepFor(absl::Milliseconds(5));
          if (!is_caller) {
            slow_worker_tasks.fetch_add(1, std::memory_order_relaxed);
          }
        }
      },
      /*max_parallelism=*/6);
  is_caller = false;
  EXPECT_GE(slow_worker_tasks.load(), 2);
}

TEST(ARThreadPoolTest, CallableFormsAndNullptrComparisons) {
  ARThreadPool pool(4);

  // Const lvalue lambda.
  std::vector<int> out(32, 0);
  const auto const_fn = [&](size_t i) { out[i] = static_cast<int>(i + 10); };
  pool.Run(0, out.size(), const_fn);
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_EQ(out[i], static_cast<int>(i + 10));
  }

  // Plain function reference.
  g_plain_fn_sum.store(0, std::memory_order_relaxed);
  pool.Run(0, 10, PlainFunctionTask);
  EXPECT_EQ(g_plain_fn_sum.load(), 55);

  // Rvalue-qualified move-only callable for Schedule().
  struct RvalueOnlyTask {
    absl::Notification* done;
    int* result;
    std::unique_ptr<int> val;
    void operator()() && {
      *result = *val;
      done->Notify();
    }
  };
  absl::Notification done;
  int result = 0;
  pool.Schedule(RvalueOnlyTask{&done, &result, std::make_unique<int>(123)});
  done.WaitForNotification();
  EXPECT_EQ(result, 123);

  // ARThreadPoolRef nullptr comparisons (both orders) + const/fn-ref Run().
  ARThreadPoolRef empty;
  ARThreadPoolRef ref(&pool);
  EXPECT_TRUE(empty == nullptr);
  EXPECT_TRUE(nullptr == empty);
  EXPECT_FALSE(empty != nullptr);
  EXPECT_FALSE(nullptr != empty);
  EXPECT_TRUE(ref != nullptr);
  EXPECT_TRUE(nullptr != ref);
  EXPECT_FALSE(ref == nullptr);
  EXPECT_FALSE(nullptr == ref);

  g_plain_fn_sum.store(0, std::memory_order_relaxed);
  ref.Run(0, 10, PlainFunctionTask);
  EXPECT_EQ(g_plain_fn_sum.load(), 55);

  absl::Notification ref_done;
  int ref_result = 0;
  ref.Schedule(
      RvalueOnlyTask{&ref_done, &ref_result, std::make_unique<int>(456)});
  ref_done.WaitForNotification();
  EXPECT_EQ(ref_result, 456);
}

#if defined(__cpp_exceptions)
TEST(ARThreadPoolTest, ExceptionSafetyUnwindsCleanly) {
  ARThreadPool pool(4);
  std::atomic<int> in_flight{0};
  std::atomic<bool> saw_overlap_after_catch{false};

  // Trigger an exception from the caller thread on task 0 while workers run
  // slower tasks in parallel; Run() must wait for all active workers before
  // unwinding and leave the pool usable afterward.
  bool caught = false;
  try {
    pool.Run(0, 16, [&](size_t i) {
      if (i == 0) {
        absl::SleepFor(absl::Milliseconds(2));
        throw 42;
      }
      in_flight.fetch_add(1, std::memory_order_relaxed);
      absl::SleepFor(absl::Milliseconds(10));
      in_flight.fetch_sub(1, std::memory_order_release);
    });
  } catch (int e) {
    caught = (e == 42);
    if (in_flight.load(std::memory_order_acquire) != 0) {
      saw_overlap_after_catch.store(true, std::memory_order_relaxed);
    }
  }
  EXPECT_TRUE(caught);
  EXPECT_FALSE(saw_overlap_after_catch.load());

  // Pool must not be wedged after an exception.
  std::vector<int> after(32, 0);
  pool.Run(0, after.size(), [&](size_t i) { after[i] = static_cast<int>(i); });
  for (size_t i = 0; i < after.size(); ++i) {
    EXPECT_EQ(after[i], static_cast<int>(i));
  }
}
#endif

TEST(ARThreadPoolRefTest, NullAndARThreadPool) {
  ARThreadPoolRef empty;
  EXPECT_FALSE(static_cast<bool>(empty));
  EXPECT_EQ(empty, nullptr);
  EXPECT_EQ(empty.NumThreads(), 0);

  int ran = 0;
  empty.Schedule([&]() { ++ran; });
  EXPECT_EQ(ran, 1);

  std::vector<int> serial(16, 0);
  empty.Run(0, serial.size(),
            [&](size_t i) { serial[i] = static_cast<int>(i + 1); });
  for (size_t i = 0; i < serial.size(); ++i) {
    EXPECT_EQ(serial[i], static_cast<int>(i + 1));
  }

  ARThreadPool pool(4);
  ARThreadPoolRef ref(&pool);
  EXPECT_TRUE(static_cast<bool>(ref));
  EXPECT_NE(ref, nullptr);
  EXPECT_EQ(ref.NumThreads(), 4);

  std::vector<int> parallel(200, 0);
  ref.Run(0, parallel.size(),
          [&](size_t i) { parallel[i] = static_cast<int>(i * 3); });
  for (size_t i = 0; i < parallel.size(); ++i) {
    EXPECT_EQ(parallel[i], static_cast<int>(i * 3));
  }
}

TEST(ARThreadPoolTest, LazyThreadsAndElasticIoScaleUp) {
  // Constructing with lazy_threads = true spawns 0 threads (safe across
  // metadata-only open and os.fork()) and destroys cleanly if never used.
  {
    ARThreadPool::Options unused_opts;
    unused_opts.primary_threads = 4;
    unused_opts.lazy_threads = true;
    ARThreadPool unused_pool(12, std::move(unused_opts));
    EXPECT_EQ(unused_pool.SpawnedThreads(), 0);
  }

  ARThreadPool::Options opts;
  opts.primary_threads = 4;
  opts.lazy_threads = true;
  ARThreadPool pool(12, std::move(opts));
  EXPECT_EQ(pool.NumThreads(), 12);
  EXPECT_EQ(pool.PrimaryThreads(), 4);
  EXPECT_EQ(pool.SpawnedThreads(), 0);

  // Fast CPU-bound batches lazily spawn only the primary tier (no overflow).
  std::vector<int> out(32, 0);
  for (int iter = 0; iter < 5; ++iter) {
    pool.Run(0, out.size(), [&](size_t i) { out[i] = static_cast<int>(i + 1); });
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_EQ(out[i], static_cast<int>(i + 1));
    }
  }
  EXPECT_EQ(pool.SpawnedThreads(), 4);

  // An I/O-bound batch (>5ms wall on Unix, >40ms on Windows, <20% caller CPU)
  // triggers elastic scale-up and lazily spawns the overflow tier.
#if defined(_WIN32)
  constexpr absl::Duration kIoSleep = absl::Milliseconds(60);
#else
  constexpr absl::Duration kIoSleep = absl::Milliseconds(15);
#endif
  std::atomic<int> io_done{0};
  pool.Run(0, 24, [&](size_t) {
    absl::SleepFor(kIoSleep);
    io_done.fetch_add(1, std::memory_order_relaxed);
  });
  EXPECT_EQ(io_done.load(), 24);
  EXPECT_EQ(pool.SpawnedThreads(), 12);
}

TEST(ARThreadPoolTest, ConcurrentRunEnforcesMaxParallelismAndOverflowBound) {
  ARThreadPool::Options opts;
  opts.primary_threads = 4;
  opts.lazy_threads = true;
  ARThreadPool pool(12, std::move(opts));

  // Nested Run() routes through RunConcurrentForkJoin; max_parallelism = 2
  // must bound active concurrency to <= 2 and must not spawn overflow threads
  // even on I/O-like sleeps.
  std::atomic<int> active{0};
  std::atomic<int> peak_active{0};
  pool.Run(0, 2, [&](size_t outer) {
    if (outer != 0) return;
    pool.Run(
        0, 12,
        [&](size_t) {
          const int cur = active.fetch_add(1, std::memory_order_acq_rel) + 1;
          int prev = peak_active.load(std::memory_order_relaxed);
          while (cur > prev &&
                 !peak_active.compare_exchange_weak(
                     prev, cur, std::memory_order_relaxed)) {
          }
          absl::SleepFor(absl::Milliseconds(2));
          active.fetch_sub(1, std::memory_order_release);
        },
        /*max_parallelism=*/2);
  });
  EXPECT_LE(peak_active.load(), 2);
  EXPECT_EQ(pool.SpawnedThreads(), 4);
}

TEST(ARThreadPoolTest, MidBatchIoEscalationEnforcesMaxParallelism) {
  ARThreadPool::Options opts;
  opts.primary_threads = 2;
  opts.lazy_threads = true;
  ARThreadPool pool(12, std::move(opts));

#if defined(_WIN32)
  constexpr absl::Duration kIoSleep = absl::Milliseconds(60);
#else
  constexpr absl::Duration kIoSleep = absl::Milliseconds(15);
#endif
  // Trigger mid-batch I/O escalation with max_parallelism = 5 (1 caller +
  // 2 primary + at most 2 overflow helpers), even though EnsureOverflowThreads
  // spawns all 12 threads.
  std::atomic<int> active{0};
  std::atomic<int> peak_active{0};
  std::atomic<int> completed{0};
  pool.Run(
      0, 20,
      [&](size_t) {
        const int cur = active.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = peak_active.load(std::memory_order_relaxed);
        while (cur > prev &&
               !peak_active.compare_exchange_weak(
                   prev, cur, std::memory_order_relaxed)) {
        }
        absl::SleepFor(kIoSleep);
        active.fetch_sub(1, std::memory_order_release);
        completed.fetch_add(1, std::memory_order_relaxed);
      },
      /*max_parallelism=*/5);
  EXPECT_EQ(completed.load(), 20);
  EXPECT_LE(peak_active.load(), 5);
  EXPECT_EQ(pool.SpawnedThreads(), 12);
}

TEST(ARThreadPoolTest, ScheduleSpawnsOverflowWhenPrimaryWorkersBlocked) {
  // Reproduces the small-socket / 2-core runner case where primary_threads <
  // num_threads: blocking all primary workers in Schedule() must still spawn
  // and wake overflow workers when additional tasks are scheduled (even one at
  // a time with queued_tasks == 1).
  ARThreadPool::Options opts;
  opts.primary_threads = 2;
  opts.lazy_threads = true;
  ARThreadPool pool(4, std::move(opts));

  absl::BlockingCounter all_blocked(4);
  absl::Notification release_workers;
  absl::BlockingCounter all_released(4);

  for (int w = 0; w < 4; ++w) {
    pool.Schedule([&]() {
      all_blocked.DecrementCount();
      release_workers.WaitForNotification();
      all_released.DecrementCount();
    });
    // Sleep briefly after occupying the primary tier so queued_tasks drops to 0
    // before scheduling the overflow tasks.
    if (w == 1) {
      absl::SleepFor(absl::Milliseconds(5));
    }
  }
  all_blocked.Wait();
  EXPECT_EQ(pool.SpawnedThreads(), 4);

  release_workers.Notify();
  all_released.Wait();
}

}  // namespace
}  // namespace array_record
