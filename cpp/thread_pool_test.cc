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
#include <thread>

namespace array_record {
namespace {

TEST(ARThreadPoolTest, ZeroThreadPoolRunsInline) {
  ARThreadPool pool(0);
  EXPECT_EQ(pool.NumThreads(), 0);
  EXPECT_EQ(pool.num_threads(), 0);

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

TEST(ARThreadPoolTest, WaitModeTransitionsAndMixedWorkload) {
  ARThreadPool::Options options;
  options.name_prefix = "TestPool";
  options.wait_mode = ARThreadPool::WaitMode::kAdaptiveSpin;
  ARThreadPool pool(4, std::move(options));

  const ARThreadPool::WaitMode modes[] = {
      ARThreadPool::WaitMode::kBlock,
      ARThreadPool::WaitMode::kAdaptiveSpin,
      ARThreadPool::WaitMode::kSpin,
      ARThreadPool::WaitMode::kBlock,
  };

  for (ARThreadPool::WaitMode mode : modes) {
    pool.SetWaitMode(mode);
    std::atomic<int> async_count{0};
    constexpr int kAsyncTasks = 64;
    absl::BlockingCounter async_done(kAsyncTasks);
    for (int i = 0; i < kAsyncTasks; ++i) {
      pool.Schedule([&]() {
        async_count.fetch_add(1, std::memory_order_relaxed);
        async_done.DecrementCount();
      });
    }

    constexpr size_t kTasks = 200;
    std::vector<int> results(kTasks, 0);
    for (int rep = 0; rep < 20; ++rep) {
      pool.Run(0, kTasks,
               [&](size_t i) { results[i] += static_cast<int>(i); });
    }
    async_done.Wait();
    EXPECT_EQ(async_count.load(), kAsyncTasks);
    for (size_t i = 0; i < kTasks; ++i) {
      EXPECT_EQ(results[i], static_cast<int>(i * 20));
    }
  }
}

TEST(ARThreadPoolTest, CpuAffinityOption) {
  ARThreadPool::Options options;
  options.cpu_affinity = {0, 1};
  ARThreadPool pool(2, std::move(options));
  std::vector<int> out(64, 0);
  pool.Run(0, out.size(), [&](size_t i) { out[i] = 1; });
  for (int v : out) {
    EXPECT_EQ(v, 1);
  }
}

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
  EXPECT_EQ(ref.ar_pool(), &pool);
  EXPECT_EQ(ref.NumThreads(), 4);

  std::vector<int> parallel(200, 0);
  ref.Run(0, parallel.size(),
          [&](size_t i) { parallel[i] = static_cast<int>(i * 3); });
  for (size_t i = 0; i < parallel.size(); ++i) {
    EXPECT_EQ(parallel[i], static_cast<int>(i * 3));
  }
}

}  // namespace
}  // namespace array_record
