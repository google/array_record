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

#ifndef ARRAY_RECORD_CPP_PARALLEL_FOR_H_
#define ARRAY_RECORD_CPP_PARALLEL_FOR_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>

#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "cpp/common.h"
#include "cpp/thread_pool.h"

namespace array_record {

// kDynamicBatchSize - when a batch size isn't specified, ParallelFor defaults
// to dividing the work into (4 * num_threads) batches, enabling decently good
// parallelism, while minimizing coordination overhead.
enum : size_t {
  kDynamicBatchSize = std::numeric_limits<size_t>::max(),
};

// Options for ParallelFor.  The defaults are sufficient for most users.
struct ParallelForOptions {
  // It may be desirable to limit parallelism in some cases if e.g.:
  //   1.  A portion of the loop body requires synchronization and Amdahl's Law
  //       prevents scaling past a small number of threads.
  //   2.  You're running on a NUMA system and don't want this loop to execute
  //       across NUMA nodes.
  size_t max_parallelism = std::numeric_limits<size_t>::max();
};

// ParallelFor - execute a for-loop in parallel, using both the calling thread,
// plus the threads available in a ARThreadPool argument.
//
// Arguments:
//
//  * <seq> - the sequence to be processed, eg "Seq(vec.size())".
//
//  * <pool> - the threadpool to use (in addition to the main thread). If this
//  parameter is nullptr, then ParallelFor will compile down to a vanilla
//  single-threaded for-loop. It is permissible for the calling thread to be a
//  member of <pool>.
//
//  * <function> - the method to call for each value in <seq>.
//
//  * <kItersPerBatch> [template param] - the number of calls to <function> that
//  each thread will perform before synchronizing access to the loop counter. If
//  not provided, the array will be divided into (n_threads * 4) work batches,
//  enabling good parallelism in most cases, while minimizing synchronization
//  overhead.
//
//
// Example: Compute 1M sqrts in parallel.
//
//    vector<double> sqrts(1000000);
//    ParallelFor(Seq(sqrts.size()), &pool, [&](size_t i) {
//      sqrts[i] = sqrt(i);
//    });
//
//
// Example: Only the evens, using SeqWithStride.
//
//    ParallelFor(SeqWithStride<2>(0, sqrts.size()), &pool, [&sqrts](size_t i) {
//      sqrts[i] = i;
//    });
//
//
// Example: Execute N expensive tasks in parallel, in batches of 1-at-a-time.
//
//    ParallelFor<1>(Seq(tasks.size()), &pool, [&](size_t j) {
//      DoSomethingExpensive(tasks[j]);
//    });
//
template <size_t kItersPerBatch = kDynamicBatchSize, typename SeqT,
          typename Function>
inline void ParallelFor(SeqT seq, ARThreadPool* pool, Function func,
                        ParallelForOptions opts = ParallelForOptions()) {
  const size_t range_begin = *seq.begin();
  const size_t range_end = *seq.end();
  if (range_begin >= range_end) return;

  constexpr size_t kStride = SeqT::Stride();
  const size_t total_iters = DivRoundUp(range_end - range_begin, kStride);
  constexpr bool kIsDynamicBatch = (kItersPerBatch == kDynamicBatchSize);
  constexpr size_t kMinItersPerBatch = kIsDynamicBatch ? 1 : kItersPerBatch;
  const size_t max_batches = DivRoundUp(total_iters, kMinItersPerBatch);
  const size_t desired_parallelism =
      std::min(opts.max_parallelism, max_batches);

  if (pool == nullptr || desired_parallelism <= 1 || pool->NumThreads() == 0) {
    for (size_t idx : seq) {
      func(idx);
    }
    return;
  }

  const size_t effective_workers =
      std::min(desired_parallelism, pool->NumThreads() + 1);
  const size_t iters_per_batch =
      kIsDynamicBatch
          ? std::max<size_t>(1, total_iters / (4 * effective_workers))
          : kItersPerBatch;
  const size_t batch_step = kStride * iters_per_batch;
  const size_t num_batches = DivRoundUp(range_end - range_begin, batch_step);

  pool->Run(
      0, num_batches,
      [range_begin, range_end, batch_step, &func](size_t batch_idx) {
        const size_t batch_begin = range_begin + batch_idx * batch_step;
        const size_t batch_end = std::min(batch_begin + batch_step, range_end);
        for (size_t idx : SeqWithStride<SeqT::Stride()>(batch_begin, batch_end)) {
          func(idx);
        }
      },
      opts.max_parallelism);
}

// ParallelForWithStatus - Similar to ParallelFor, except it can short circuit
// if an error occurred.
//
// Arguments:
//  * <seq> - the sequence to be processed, eg "Seq(vec.size())".
//
//  * <pool> - the threadpool to use (in addition to the main thread). If this
//  parameter is nullptr, then ParallelFor will compile down to a vanilla
//  single-threaded for-loop. It is permissible for the calling thread to be a
//  member of <pool>.
//
//  * <function> - the method to call for each value in <seq> with type
//  interface of std::function<absl::Status(size_t idx)>.
//
//  * <kItersPerBatch> [template param] - the number of calls to <function> that
//  each thread will perform before synchronizing access to the loop counter. If
//  not provided, the array will be divided into (n_threads * 4) work batches,
//  enabling good parallelism in most cases, while minimizing synchronization
//  overhead.
//
//  Example:
//
//    auto status = ParallelForWithStatus<1>(
//      Seq(tasks.size()), &pool, [&](size_t idx) -> absl::Status {
//      RETURN_IF_ERROR(RunTask(tasks[idx]));
//      return absl::OkStatus();
//    });
//
template <size_t kItersPerBatch = kDynamicBatchSize, typename SeqT,
          typename Function>
inline absl::Status ParallelForWithStatus(
    SeqT seq, ARThreadPool* pool, Function Func,
    ParallelForOptions opts = ParallelForOptions()) {
  absl::Status finite_check_status = absl::OkStatus();

  std::atomic_bool is_ok_status{true};
  absl::Mutex mutex;
  ParallelFor<kItersPerBatch>(
      seq, pool,
      [&](size_t idx) {
        if (!is_ok_status.load(std::memory_order_relaxed)) {
          return;
        }
        absl::Status status = Func(idx);
        if (!status.ok()) {
          absl::MutexLock lock(mutex);
          finite_check_status = status;
          is_ok_status.store(false, std::memory_order_relaxed);
        }
      },
      opts);
  return finite_check_status;
}

}  // namespace array_record

#endif  // ARRAY_RECORD_CPP_PARALLEL_FOR_H_
