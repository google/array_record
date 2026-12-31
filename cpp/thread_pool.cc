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
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/flags/flag.h"
#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#include <unistd.h>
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
          "Maximum number of threads for ArrayRecordGlobalPool (0 = auto-size "
          "from single-socket core count). Primary single-socket threads are "
          "sized automatically and overflow threads scale up lazily for "
          "I/O-bound workloads.");

namespace array_record {
namespace {

// Thread-local pointer to the pool currently executing on this thread (and its
// worker index), used to detect nested/re-entrant `Run()` calls and route
// worker-local `Schedule()` pushes to the worker's own async shard.
thread_local const ARThreadPool* tls_current_pool = nullptr;
thread_local size_t tls_worker_idx = 0;

// Heuristic queue depth above which deeply saturated fallback `Run()` executes
// serially on the calling thread to prevent unbounded queue growth.
constexpr size_t kMaxFallbackQueueDepth = 1024;
constexpr size_t kInitialShardRingCap = 64;

#if defined(THREAD_SANITIZER) || defined(__SANITIZE_THREAD__)
// Avoid spin-burning under TSan so tests stay fast and exercise futex paths.
constexpr int kBarrierSpinIters = 0;
constexpr int kAsyncCatchSpinIters = 0;
#else
constexpr int kBarrierSpinIters = 512;
// Brief ~15us hot-catcher spin for up to 6 workers that just completed an
// async Schedule() task, absorbing bursty producer-consumer streams (e.g.
// ArrayRecordWriter) in user space while dropping to 0% idle CPU after ~15us.
constexpr int kAsyncCatchSpinIters = 1500;
#endif
constexpr uint32_t kMaxAsyncHotCatchers = 6;
constexpr size_t kDirectWakeBatch = 4;
#if defined(_WIN32)
// GetThreadTimes() updates on the 15.6 ms Windows timer tick, so require
// >= 40 ms wall time before classifying a batch as I/O-bound.
constexpr uint64_t kIoMidBatchCheckNs = 35000000ULL;  // 35 ms
constexpr uint64_t kIoBatchMinWallNs = 40000000ULL;   // 40 ms
#else
constexpr uint64_t kIoMidBatchCheckNs = 4000000ULL;  // 4 ms
constexpr uint64_t kIoBatchMinWallNs = 5000000ULL;   // 5 ms
#endif
constexpr uint32_t kIoScaleHysteresis = 8;

inline uint64_t MonotonicNowNs() {
#if defined(__linux__) || defined(__APPLE__)
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
  }
#elif defined(_WIN32)
  static const int64_t freq = []() {
    LARGE_INTEGER f;
    return QueryPerformanceFrequency(&f) ? static_cast<int64_t>(f.QuadPart) : 0;
  }();
  LARGE_INTEGER cnt;
  if (freq > 0 && QueryPerformanceCounter(&cnt)) {
    const int64_t q = static_cast<int64_t>(cnt.QuadPart);
    const int64_t sec = q / freq;
    const int64_t rem = q % freq;
    return static_cast<uint64_t>(sec) * 1000000000ULL +
           (static_cast<uint64_t>(rem) * 1000000000ULL) /
               static_cast<uint64_t>(freq);
  }
#endif
  return 0;
}

inline uint64_t ThreadCpuNowNs() {
#if defined(__linux__) || defined(__APPLE__)
  struct timespec ts;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
  }
#elif defined(_WIN32)
  FILETIME create_t, exit_t, kernel_t, user_t;
  if (GetThreadTimes(GetCurrentThread(), &create_t, &exit_t, &kernel_t,
                     &user_t)) {
    const uint64_t k = (static_cast<uint64_t>(kernel_t.dwHighDateTime) << 32) |
                       kernel_t.dwLowDateTime;
    const uint64_t u = (static_cast<uint64_t>(user_t.dwHighDateTime) << 32) |
                       user_t.dwLowDateTime;
    return (k + u) * 100ULL;
  }
#endif
  return MonotonicNowNs();
}

#if defined(__linux__)
bool ReadInt64File(const char* path, int64_t* out) {
  FILE* f = std::fopen(path, "r");
  if (f == nullptr) return false;
  const int n = std::fscanf(f, "%" SCNd64, out);
  std::fclose(f);
  return n == 1;
}

size_t DetectCgroupCpuLimit() {
  // Cgroup v2: "/sys/fs/cgroup/cpu.max" contains "<quota> <period>" or
  // "max <period>".
  if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
    char quota_buf[64] = {};
    int64_t period = 0;
    const int n = std::fscanf(f, "%63s %" SCNd64, quota_buf, &period);
    std::fclose(f);
    if (n == 2 && period > 0 && quota_buf[0] != 'm') {
      int64_t quota = 0;
      if (std::sscanf(quota_buf, "%" SCNd64, &quota) == 1 && quota > 0) {
        return static_cast<size_t>((quota + period - 1) / period);
      }
    }
  }
  // Cgroup v1 fallback.
  int64_t quota = -1;
  int64_t period = 0;
  if (ReadInt64File("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", &quota) &&
      ReadInt64File("/sys/fs/cgroup/cpu/cpu.cfs_period_us", &period) &&
      quota > 0 && period > 0) {
    return static_cast<size_t>((quota + period - 1) / period);
  }
  return 0;
}
#endif

// Detects the single-socket physical core count (clamped to allowed cpuset and
// container CPU quota when available). Keeps CPU/memory-bound parallel loops
// within one NUMA socket to avoid cross-socket cache/interconnect thrashing.
size_t DetectSingleSocketCores() {
  size_t detected = 0;
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  size_t allowed_cpus = 0;
  if (sched_getaffinity(0, sizeof(cpu_set_t), &mask) == 0) {
    std::map<int64_t, std::set<int64_t>> socket_to_cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &mask)) continue;
      ++allowed_cpus;
      char pkg_path[128];
      char core_path[128];
      std::snprintf(pkg_path, sizeof(pkg_path),
                    "/sys/devices/system/cpu/cpu%d/topology/physical_package_id",
                    cpu);
      std::snprintf(core_path, sizeof(core_path),
                    "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
      int64_t pkg = -1;
      int64_t core = -1;
      if (ReadInt64File(pkg_path, &pkg) && ReadInt64File(core_path, &core) &&
          pkg >= 0 && core >= 0) {
        socket_to_cores[pkg].insert(core);
      }
    }
    for (const auto& entry : socket_to_cores) {
      detected = std::max(detected, entry.second.size());
    }
    if (detected == 0 && allowed_cpus > 0) {
      detected = std::max<size_t>(1, allowed_cpus / 2);
    }
  }
  const size_t cgroup_limit = DetectCgroupCpuLimit();
  if (cgroup_limit > 0) {
    detected = (detected == 0) ? cgroup_limit
                               : std::min(detected, cgroup_limit);
  }
#elif defined(__APPLE__)
  int perf_cores = 0;
  size_t sz = sizeof(perf_cores);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_cores, &sz, nullptr, 0) ==
          0 &&
      perf_cores > 0) {
    detected = static_cast<size_t>(perf_cores);
  } else {
    int phys = 0;
    sz = sizeof(phys);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 &&
        phys > 0) {
      detected = static_cast<size_t>(phys);
    }
  }
#elif defined(_WIN32)
  // Query socket (package) and physical core masks via Win32 topology APIs so
  // multi-socket Windows servers stay within a single socket's physical cores.
  auto query_topology = [](LOGICAL_PROCESSOR_RELATIONSHIP rel,
                           std::vector<uint8_t>& buf) -> bool {
    DWORD len = 0;
    if (GetLogicalProcessorInformationEx(rel, nullptr, &len) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) {
      return false;
    }
    buf.resize(len);
    return GetLogicalProcessorInformationEx(
               rel,
               reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                   buf.data()),
               &len) != 0;
  };
  std::vector<uint8_t> pkg_buf;
  std::vector<uint8_t> core_buf;
  if (query_topology(RelationProcessorPackage, pkg_buf) &&
      query_topology(RelationProcessorCore, core_buf)) {
    std::vector<std::vector<GROUP_AFFINITY>> packages;
    size_t off = 0;
    while (off < pkg_buf.size()) {
      auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
          pkg_buf.data() + off);
      if (info->Size == 0) break;
      if (info->Relationship == RelationProcessorPackage) {
        std::vector<GROUP_AFFINITY> masks(
            info->Processor.GroupMask,
            info->Processor.GroupMask + info->Processor.GroupCount);
        packages.push_back(std::move(masks));
      }
      off += info->Size;
    }
    std::vector<size_t> cores_per_pkg(packages.size(), 0);
    off = 0;
    while (off < core_buf.size()) {
      auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
          core_buf.data() + off);
      if (info->Size == 0) break;
      if (info->Relationship == RelationProcessorCore &&
          info->Processor.GroupCount > 0) {
        const GROUP_AFFINITY& core_mask = info->Processor.GroupMask[0];
        for (size_t p = 0; p < packages.size(); ++p) {
          bool in_pkg = false;
          for (const GROUP_AFFINITY& pm : packages[p]) {
            if (pm.Group == core_mask.Group && (pm.Mask & core_mask.Mask) != 0) {
              in_pkg = true;
              break;
            }
          }
          if (in_pkg) {
            ++cores_per_pkg[p];
            break;
          }
        }
      }
      off += info->Size;
    }
    for (size_t c : cores_per_pkg) {
      detected = std::max(detected, c);
    }
  }
  if (detected == 0) {
    const DWORD active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (active > 0) {
      detected = std::max<size_t>(1, static_cast<size_t>(active) / 2);
    }
  }
#endif
  if (detected == 0) {
#if defined(__linux__) || defined(__APPLE__)
    const int64_t nprocs = static_cast<int64_t>(sysconf(_SC_NPROCESSORS_ONLN));
    detected = (nprocs > 0) ? static_cast<size_t>(nprocs) : 8;
#else
    detected = 8;
#endif
  }
  return std::max<size_t>(1, detected);
}

inline uint32_t CountTrailingZeros32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_ctz(x));
#elif defined(_MSC_VER)
  DWORD idx = 0;
  _BitScanForward(&idx, static_cast<DWORD>(x));
  return static_cast<uint32_t>(idx);
#else
  uint32_t n = 0;
  while ((x & 1U) == 0) {
    x >>= 1;
    ++n;
  }
  return n;
#endif
}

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
  static const Win32SynchApi api = []() {
    Win32SynchApi resolved;
    HMODULE synch = GetModuleHandleW(L"api-ms-win-core-synch-l1-2-0.dll");
    if (synch == nullptr) {
      synch = LoadLibraryExW(L"api-ms-win-core-synch-l1-2-0.dll", nullptr,
                             LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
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
  // Non-Linux/macOS/Windows C++17 platforms lack a standard atomic wait
  // primitive; fall back to a brief yield/pause loop.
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

template <typename Fn>
class ScopeGuard {
 public:
  explicit ScopeGuard(Fn fn) : fn_(std::move(fn)) {}
  ~ScopeGuard() { fn_(); }

  ScopeGuard(const ScopeGuard&) = delete;
  ScopeGuard& operator=(const ScopeGuard&) = delete;

 private:
  Fn fn_;
};

template <typename Fn>
ScopeGuard<Fn> MakeScopeGuard(Fn fn) {
  return ScopeGuard<Fn>(std::move(fn));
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

// Cooperative state for deeply oversubscribed `Run()` calls (when all primary
// and concurrent FJ slots are occupied).
struct FallbackJob {
  static constexpr uint64_t kClosedBit = uint64_t{1} << 63;
  static constexpr uint64_t kFiberWaitingBit = uint64_t{1} << 62;
  static constexpr uint64_t kActiveMask = kFiberWaitingBit - 1;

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
    uint64_t s = state.load(std::memory_order_acquire);
    for (;;) {
      if ((s & kClosedBit) != 0) return;
      if (state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
        break;
      }
    }

    auto exit_guard = MakeScopeGuard([this]() {
      const uint64_t prev = state.fetch_sub(1, std::memory_order_acq_rel);
      if ((prev & kClosedBit) != 0 && (prev & kActiveMask) == 1) {
        done_flag.store(1, std::memory_order_release);
        FutexWakeAll(done_flag);
      }
    });
    ExecuteTasks();
  }

  void CallerFinish() {
    const uint64_t prev = state.fetch_or(kClosedBit, std::memory_order_acq_rel);
    if ((prev & kActiveMask) == 0) return;

    for (int i = 0; i < kBarrierSpinIters; ++i) {
      if ((state.load(std::memory_order_acquire) & kActiveMask) == 0) return;
      CpuPause();
    }
    if ((state.load(std::memory_order_acquire) & kActiveMask) == 0) return;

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
    : num_threads_(num_threads), options_(std::move(options)) {
  if (num_threads_ == 0) return;

  if (options_.primary_threads > 0) {
    primary_threads_ = std::min(num_threads_, options_.primary_threads);
  } else {
    primary_threads_ = std::min(num_threads_, DetectSingleSocketCores());
  }
  num_async_shards_ = std::min<size_t>(num_threads_, kMaxAsyncShards);

  workers_ = std::make_unique<WorkerState[]>(num_threads_);
  fj_slots_ = std::make_unique<ForkJoinSlot[]>(num_threads_ + 1);
  conc_slots_ = std::make_unique<ConcurrentFjSlot[]>(kNumConcFjSlots);
  async_shards_ = std::make_unique<AsyncShard[]>(num_async_shards_);
  for (size_t i = 0; i < num_async_shards_; ++i) {
    absl::MutexLock lock(async_shards_[i].mutex);
    async_shards_[i].buf.resize(kInitialShardRingCap);
  }

  const uint32_t total_slots = static_cast<uint32_t>(num_threads_ + 1);
  const uint32_t primary_slots = static_cast<uint32_t>(primary_threads_ + 1);
  for (size_t w = 0; w < num_threads_; ++w) {
    WorkerState& worker = workers_[w];
    worker.index = w;
    worker.is_overflow = (w >= primary_threads_);
    const uint32_t seed = static_cast<uint32_t>((w + 1) * 257 + 13);
    worker.coprime = FindCoprime(total_slots, seed);
    if (w < primary_threads_) {
      worker.primary_coprime = FindCoprime(primary_slots, seed);
    }
  }

  threads_.resize(num_threads_);
  const size_t initial_spawn = options_.lazy_threads ? 0 : num_threads_;
  for (size_t w = 0; w < initial_spawn; ++w) {
    threads_[w] = std::make_unique<WorkerThread>(
        options_.name_prefix, w, [this, w]() { WorkerLoop(w); });
  }
  spawned_threads_.store(initial_spawn, std::memory_order_release);
}

ARThreadPool::~ARThreadPool() {
  if (num_threads_ == 0) return;
  size_t n_spawned = 0;
  {
    absl::MutexLock lock(spawn_mutex_);
    stop_.store(true, std::memory_order_release);
    n_spawned = spawned_threads_.load(std::memory_order_acquire);
  }
  WakeAllTier(primary_idle_);
  WakeAllTier(overflow_idle_);
  for (size_t w = 0; w < n_spawned; ++w) {
    if (threads_[w] != nullptr) {
      threads_[w]->Join();
    }
  }
}

void ARThreadPool::EnsurePrimaryThreads() {
  if (ABSL_PREDICT_TRUE(spawned_threads_.load(std::memory_order_acquire) >=
                        primary_threads_)) {
    return;
  }
  absl::MutexLock lock(spawn_mutex_);
  if (stop_.load(std::memory_order_acquire)) return;
  const size_t cur = spawned_threads_.load(std::memory_order_relaxed);
  if (cur >= primary_threads_) return;
  for (size_t w = cur; w < primary_threads_; ++w) {
    threads_[w] = std::make_unique<WorkerThread>(
        options_.name_prefix, w, [this, w]() { WorkerLoop(w); });
  }
  spawned_threads_.store(primary_threads_, std::memory_order_release);
}

void ARThreadPool::EnsureOverflowThreads() {
  if (ABSL_PREDICT_TRUE(spawned_threads_.load(std::memory_order_acquire) >=
                        num_threads_)) {
    return;
  }
  absl::MutexLock lock(spawn_mutex_);
  if (stop_.load(std::memory_order_acquire)) return;
  const size_t cur = spawned_threads_.load(std::memory_order_relaxed);
  if (cur >= num_threads_) return;
  for (size_t w = cur; w < num_threads_; ++w) {
    threads_[w] = std::make_unique<WorkerThread>(
        options_.name_prefix, w, [this, w]() { WorkerLoop(w); });
  }
  spawned_threads_.store(num_threads_, std::memory_order_release);
}

void ARThreadPool::EnqueueAsyncTask(size_t shard_idx, AsyncTask&& task) {
  AsyncShard& shard = async_shards_[shard_idx];
  {
    absl::MutexLock lock(shard.mutex);
    if (ABSL_PREDICT_FALSE(shard.size == shard.buf.size())) {
      const size_t old_cap = shard.buf.size();
      const size_t new_cap = old_cap * 2;
      std::vector<AsyncTask> grown(new_cap);
      for (size_t i = 0; i < shard.size; ++i) {
        grown[i] = std::move(shard.buf[(shard.head + i) % old_cap]);
      }
      shard.buf = std::move(grown);
      shard.head = 0;
    }
    const size_t tail = (shard.head + shard.size) % shard.buf.size();
    shard.buf[tail] = std::move(task);
    ++shard.size;
    shard.count.store(shard.size, std::memory_order_release);
  }
}

bool ARThreadPool::TryPopFromShard(size_t shard_idx, AsyncTask& out) {
  AsyncShard& shard = async_shards_[shard_idx];
  if (shard.count.load(std::memory_order_acquire) == 0) {
    return false;
  }
  absl::MutexLock lock(shard.mutex);
  if (shard.size == 0) {
    return false;
  }
  out = std::move(shard.buf[shard.head]);
  shard.head = (shard.head + 1) % shard.buf.size();
  --shard.size;
  shard.count.store(shard.size, std::memory_order_release);
  return true;
}

void ARThreadPool::Schedule(absl::AnyInvocable<void() &&> fn) {
  if (num_threads_ == 0) {
    std::move(fn)();
    return;
  }
  EnsurePrimaryThreads();
  const size_t shard_idx =
      (tls_current_pool == this)
          ? (tls_worker_idx % num_async_shards_)
          : (async_push_cursor_.fetch_add(1, std::memory_order_relaxed) %
             num_async_shards_);
  AsyncTask task;
  task.fn = std::move(fn);
  const size_t q =
      queued_tasks_.fetch_add(1, std::memory_order_acq_rel) + 1;
  EnqueueAsyncTask(shard_idx, std::move(task));
  async_last_shard_.store(static_cast<uint32_t>(shard_idx),
                          std::memory_order_relaxed);

  // Dekker fence paired with ParkWorker's seq_cst fence before parking.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const uint32_t primary_parked =
      primary_idle_.parked_count.load(std::memory_order_relaxed);
  const uint32_t overflow_parked =
      overflow_idle_.parked_count.load(std::memory_order_relaxed);
  const uint32_t total_parked = primary_parked + overflow_parked;
  const size_t spawned = spawned_threads_.load(std::memory_order_relaxed);

  // If any fork-join job is active, awake workers may be occupied in FJ rather
  // than polling async queues, so conservatively wake one worker (LIFO primary
  // first, overflow only if all primary workers are busy). Check
  // `conc_slot_claimed_` rather than `conc_active_mask_` because concurrent FJ
  // clears its visibility bit before executing the final task.
  if (ABSL_PREDICT_FALSE(fj_busy_.load(std::memory_order_relaxed) ||
                         conc_slot_claimed_.load(std::memory_order_relaxed) !=
                             0)) {
    if (primary_parked > 0) {
      WakeTier(primary_idle_, 1, /*allow_chain=*/false);
    } else if (num_threads_ > primary_threads_) {
      EnsureOverflowThreads();
      WakeTier(overflow_idle_, 1, /*allow_chain=*/false);
    }
    return;
  }

  const uint32_t busy = async_busy_workers_.load(std::memory_order_relaxed);
  const int32_t awake_idle = static_cast<int32_t>(spawned) -
                             static_cast<int32_t>(total_parked) -
                             static_cast<int32_t>(busy);
  if (static_cast<int32_t>(q) > awake_idle) {
    if (primary_parked > 0) {
      WakeTier(primary_idle_, 1, /*allow_chain=*/false);
    } else if (q + busy > primary_threads_ && num_threads_ > primary_threads_) {
      EnsureOverflowThreads();
      WakeTier(overflow_idle_, 1, /*allow_chain=*/false);
    }
  }
}

void ARThreadPool::RunImpl(size_t begin, size_t end, size_t num_workers,
                           TaskFn fn, void* ctx) {
  EnsurePrimaryThreads();
  // Primary fast path: uncontended external caller acquires the single-owner
  // contiguous-slice FJ slot (zero cache-line invalidation on concurrent
  // bitmasks, preserving peak LRC scaling).
  if (ABSL_PREDICT_TRUE(tls_current_pool != this) &&
      ABSL_PREDICT_TRUE(!fj_busy_.exchange(true, std::memory_order_acquire))) {
    RunForkJoinFastPath(begin, end, num_workers, fn, ctx);
    return;
  }

  // Secondary lock-free fast path: claim one of the pre-allocated concurrent
  // FJ slots (handles simultaneous external callers and nested Run() with zero
  // heap allocation and zero mutex contention).
  constexpr uint32_t kAllConcMask = (uint32_t{1} << kNumConcFjSlots) - 1;
  uint32_t claimed = conc_slot_claimed_.load(std::memory_order_relaxed);
  while (claimed != kAllConcMask) {
    const uint32_t free_bits = (~claimed) & kAllConcMask;
    const uint32_t slot_idx = CountTrailingZeros32(free_bits);
    const uint32_t bit = uint32_t{1} << slot_idx;
    if (conc_slot_claimed_.compare_exchange_weak(
            claimed, claimed | bit, std::memory_order_acquire,
            std::memory_order_relaxed)) {
      RunConcurrentForkJoin(slot_idx, begin, end, num_workers, fn, ctx);
      return;
    }
  }

  // Deeply oversubscribed (> 1 + kNumConcFjSlots simultaneous Run() callers):
  // execute serially if the async queue is heavily backlogged, otherwise
  // dispatch a cooperative fallback job.
  if (QueueCount() >= kMaxFallbackQueueDepth) {
    for (size_t i = begin; i < end; ++i) {
      fn(ctx, i);
    }
    return;
  }
  RunForkJoinFallback(begin, end, num_workers, fn, ctx);
}

void ARThreadPool::RecordIoSample(uint64_t wall_ns, uint64_t cpu_ns) {
  // Classify as I/O-bound if the batch lasted >= 5 ms and the calling thread
  // spent < 20% of wall time on CPU (> 80% blocked in I/O/network waits).
  if (wall_ns >= kIoBatchMinWallNs && cpu_ns * 5 < wall_ns) {
    io_scale_budget_.store(kIoScaleHysteresis, std::memory_order_relaxed);
  } else {
    uint32_t cur = io_scale_budget_.load(std::memory_order_relaxed);
    if (cur > 0) {
      io_scale_budget_.compare_exchange_weak(cur, cur - 1,
                                             std::memory_order_relaxed);
    }
  }
}

void ARThreadPool::RunForkJoinFastPath(size_t begin, size_t end,
                                       size_t num_workers, TaskFn fn,
                                       void* ctx) {
  auto busy_guard = MakeScopeGuard([this]() {
    fj_busy_.store(false, std::memory_order_release);
  });

  const bool can_scale =
      (num_threads_ > primary_threads_) && (num_workers > primary_threads_);
  bool use_overflow =
      can_scale && (io_scale_budget_.load(std::memory_order_relaxed) > 0);
  if (use_overflow) {
    EnsureOverflowThreads();
  }

  const size_t effective_workers =
      (can_scale && !use_overflow) ? primary_threads_ : num_workers;
  const bool primary_only = (num_threads_ > primary_threads_) && !use_overflow;
  const size_t total_tasks = end - begin;
  const size_t num_slots = 1 + effective_workers;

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
  fj_primary_only_.store(primary_only, std::memory_order_relaxed);
  fj_direct_map_ =
      (effective_workers == num_threads_) ||
      (primary_only && effective_workers == primary_threads_);
  fj_claimed_.store(0, std::memory_order_relaxed);
  fj_overflow_open_.store(false, std::memory_order_relaxed);
  fj_overflow_claimed_.store(0, std::memory_order_relaxed);
  fj_max_overflow_helpers_.store(
      (num_workers > primary_threads_) ? (num_workers - primary_threads_) : 0,
      std::memory_order_relaxed);

  uint64_t wall_start = 0;
  uint64_t cpu_start = 0;
  if (can_scale) {
    wall_start = MonotonicNowNs();
    cpu_start = ThreadCpuNowNs();
  }

  // Advance epoch to the next non-zero multiple of 4 (low 2 bits encode wait
  // state: 0 = open, 1 = OS futex waiter / closed, 2 = Fiber waiter).
  uint64_t open_epoch =
      (fj_epoch_.load(std::memory_order_relaxed) + 3) & ~uint64_t{3};
  if (ABSL_PREDICT_FALSE(static_cast<uint32_t>(open_epoch) == 0)) {
    open_epoch += 4;
  }
  const uint32_t ep32 = static_cast<uint32_t>(open_epoch);

  // Publish job to workers (single-socket LIFO primary tier first).
  fj_epoch_.store(open_epoch, std::memory_order_release);
  bool completed = false;
  auto epoch_guard = MakeScopeGuard([&]() {
    if (ABSL_PREDICT_FALSE(!completed)) {
      for (size_t s = 0; s < num_slots; ++s) {
        fj_slots_[s].next_task.store(fj_slots_[s].end_task,
                                     std::memory_order_relaxed);
      }
    }

    // Close epoch with full Dekker fence so any worker that enters after this
    // point observes the closed epoch, and any worker that entered before this
    // point is visible in `workers_[w].fj_entered`.
    fj_epoch_.store(open_epoch + 1, std::memory_order_release);
    if (conc_active_mask_.load(std::memory_order_relaxed) == 0) {
      primary_idle_.wake_budget.store(0, std::memory_order_relaxed);
      overflow_idle_.wake_budget.store(0, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // Wait only for spawned workers that actually entered `ep32`.
    const size_t scan_threads =
        spawned_threads_.load(std::memory_order_acquire);
    const uint32_t waiting_val = ep32 | kFjOsWaitBit;
    for (size_t w = 0; w < scan_threads; ++w) {
      WorkerState& worker = workers_[w];
      uint32_t state = worker.fj_entered.load(std::memory_order_acquire);
      if (state != ep32) continue;

      for (int i = 0; i < kBarrierSpinIters; ++i) {
        CpuPause();
        state = worker.fj_entered.load(std::memory_order_acquire);
        if (state != ep32) break;
      }
      if (state != ep32) continue;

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

    if (can_scale && completed) {
      RecordIoSample(MonotonicNowNs() - wall_start,
                     ThreadCpuNowNs() - cpu_start);
    }
  });

  WakeWorkers(effective_workers, /*allow_overflow=*/!primary_only);

  // Execute caller's primary slice (slot 0), with mid-batch I/O escalation on
  // cold-start long I/O batches.
  {
    ForkJoinSlot& slot0 = fj_slots_[0];
    const size_t slot0_end = slot0.end_task;
    for (;;) {
      const size_t t = slot0.next_task.fetch_add(1, std::memory_order_relaxed);
      if (ABSL_PREDICT_FALSE(t >= slot0_end)) break;
      fn(ctx, t);
      if (ABSL_PREDICT_FALSE(can_scale && !use_overflow)) {
        const uint64_t wall_now = MonotonicNowNs();
        if (wall_now - wall_start >= kIoMidBatchCheckNs) {
          const uint64_t cpu_now = ThreadCpuNowNs();
          if ((cpu_now - cpu_start) * 5 < (wall_now - wall_start)) {
            use_overflow = true;
            io_scale_budget_.store(kIoScaleHysteresis,
                                   std::memory_order_relaxed);
            EnsureOverflowThreads();
            fj_overflow_open_.store(true, std::memory_order_release);
            WakeTier(overflow_idle_, num_workers - primary_threads_,
                     /*allow_chain=*/true);
          }
        }
      }
    }
  }
  for (size_t s = 1; s < num_slots; ++s) {
    if (fj_slots_[s].next_task.load(std::memory_order_relaxed) <
        fj_slots_[s].end_task) {
      DrainSlot(s, fn, ctx);
    }
  }
  completed = true;
}

void ARThreadPool::RunConcurrentForkJoin(size_t slot_idx, size_t begin,
                                         size_t end, size_t num_workers,
                                         TaskFn fn, void* ctx) {
  ConcurrentFjSlot& slot = conc_slots_[slot_idx];
  const uint32_t bit = uint32_t{1} << slot_idx;
  auto claim_guard = MakeScopeGuard([&]() {
    conc_slot_claimed_.fetch_and(~bit, std::memory_order_release);
  });

  const bool can_scale =
      (num_threads_ > primary_threads_) && (num_workers > primary_threads_);
  bool use_overflow =
      can_scale && (io_scale_budget_.load(std::memory_order_relaxed) > 0);
  if (use_overflow) {
    EnsureOverflowThreads();
  }

  uint64_t wall_start = 0;
  uint64_t cpu_start = 0;
  if (can_scale) {
    wall_start = MonotonicNowNs();
    cpu_start = ThreadCpuNowNs();
  }

  slot.next_task.store(begin, std::memory_order_relaxed);
  slot.end_task.store(end, std::memory_order_relaxed);
  slot.max_helpers.store(num_workers, std::memory_order_relaxed);
  slot.fn = fn;
  slot.ctx = ctx;
  // Open the slot before publishing its bit in `conc_active_mask_`.
  slot.state.store(0, std::memory_order_release);
  conc_active_mask_.fetch_or(bit, std::memory_order_release);

  bool completed = false;
  auto active_guard = MakeScopeGuard([&]() {
    if (ABSL_PREDICT_FALSE(!completed)) {
      slot.next_task.store(end, std::memory_order_relaxed);
    }
    // Unpublish bit and close slot so no new helpers can enter `fn`.
    conc_active_mask_.fetch_and(~bit, std::memory_order_release);
    uint32_t st = slot.state.fetch_or(ConcurrentFjSlot::kClosedBit,
                                      std::memory_order_acq_rel) |
                  ConcurrentFjSlot::kClosedBit;
    if ((st & ConcurrentFjSlot::kActiveMask) != 0) {
      for (int i = 0; i < kBarrierSpinIters; ++i) {
        st = slot.state.load(std::memory_order_acquire);
        if ((st & ConcurrentFjSlot::kActiveMask) == 0) break;
        CpuPause();
      }
      if ((st & ConcurrentFjSlot::kActiveMask) != 0) {
        bool waited_as_fiber = false;
        if (!waited_as_fiber) {
          while ((st & ConcurrentFjSlot::kActiveMask) != 0) {
            if ((st & ConcurrentFjSlot::kWaitingBit) == 0) {
              if (!slot.state.compare_exchange_weak(
                      st, st | ConcurrentFjSlot::kWaitingBit,
                      std::memory_order_acq_rel, std::memory_order_acquire)) {
                continue;
              }
              st |= ConcurrentFjSlot::kWaitingBit;
            }
            FutexWaitOnce(slot.state, st);
            st = slot.state.load(std::memory_order_acquire);
          }
        }
      }
    }

    if (can_scale && completed) {
      RecordIoSample(MonotonicNowNs() - wall_start,
                     ThreadCpuNowNs() - cpu_start);
    }
  });

  const size_t wake_count =
      use_overflow ? num_workers : std::min(num_workers, primary_threads_);
  WakeWorkers(wake_count, /*allow_overflow=*/use_overflow);

  // Caller cooperatively drains tasks directly (prevents nested deadlock).
  for (;;) {
    const size_t t = slot.next_task.fetch_add(1, std::memory_order_relaxed);
    if (ABSL_PREDICT_FALSE(t >= end)) {
      conc_active_mask_.fetch_and(~bit, std::memory_order_release);
      break;
    }
    if (t + 1 >= end) {
      // Clear visibility bit immediately when the final task is claimed so
      // idle workers can park during long I/O tasks instead of spinning.
      conc_active_mask_.fetch_and(~bit, std::memory_order_release);
    }
    fn(ctx, t);
    if (ABSL_PREDICT_FALSE(can_scale && !use_overflow && t + 1 < end)) {
      const uint64_t wall_now = MonotonicNowNs();
      if (wall_now - wall_start >= kIoMidBatchCheckNs) {
        const uint64_t cpu_now = ThreadCpuNowNs();
        if ((cpu_now - cpu_start) * 5 < (wall_now - wall_start)) {
          use_overflow = true;
          io_scale_budget_.store(kIoScaleHysteresis,
                                 std::memory_order_relaxed);
          EnsureOverflowThreads();
          WakeTier(overflow_idle_, num_workers - primary_threads_,
                   /*allow_chain=*/true);
        }
      }
    }
  }
  completed = true;
}

void ARThreadPool::RunForkJoinFallback(size_t begin, size_t end,
                                       size_t num_workers, TaskFn fn,
                                       void* ctx) {
  if (num_threads_ > primary_threads_) {
    EnsureOverflowThreads();
  }
  auto job = std::make_shared<FallbackJob>(begin, end, fn, ctx);
  const uint32_t start_shard =
      async_push_cursor_.fetch_add(static_cast<uint32_t>(num_workers),
                                   std::memory_order_relaxed);
  queued_tasks_.fetch_add(num_workers, std::memory_order_acq_rel);
  for (size_t i = 0; i < num_workers; ++i) {
    AsyncTask task;
    task.fn = [job]() { job->HelperRun(); };
    EnqueueAsyncTask((start_shard + i) % num_async_shards_, std::move(task));
  }
  WakeWorkers(num_workers, /*allow_overflow=*/true);

  bool completed = false;
  auto finish_guard = MakeScopeGuard([&]() {
    if (ABSL_PREDICT_FALSE(!completed)) {
      job->next_task.store(end, std::memory_order_relaxed);
    }
    job->CallerFinish();
  });
  job->ExecuteTasks();
  completed = true;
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
  if ((ep & 3U) != 0 || ep == worker.last_fj_epoch) {
    return false;
  }
  if (ABSL_PREDICT_FALSE(
          worker.is_overflow &&
          fj_primary_only_.load(std::memory_order_relaxed) &&
          (!fj_overflow_open_.load(std::memory_order_acquire) ||
           fj_overflow_claimed_.load(std::memory_order_relaxed) >=
               fj_max_overflow_helpers_.load(std::memory_order_relaxed)))) {
    return false;
  }

  const uint32_t ep32 = static_cast<uint32_t>(ep);
  // Dekker step 1: advertise participation in our own cache line.
  worker.fj_entered.store(ep32, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  auto dekker_exit = MakeScopeGuard([&worker]() {
    // Dekker step 3: clear participation; wake caller only if it parked on us.
    const uint32_t prev =
        worker.fj_entered.exchange(0, std::memory_order_acq_rel);
    if (ABSL_PREDICT_FALSE((prev & kFjWaitMask) != 0)) {
      if ((prev & kFjOsWaitBit) != 0) {
        FutexWakeAll(worker.fj_entered);
      }
    }
  });

  // Dekker step 2: re-check that `ep` is still open before reading job state.
  if (fj_epoch_.load(std::memory_order_acquire) == ep) {
    worker.last_fj_epoch = ep;
    const TaskFn fn = fj_fn_;
    void* const ctx = fj_ctx_;
    const size_t num_slots = fj_num_slots_;
    const bool direct_map = fj_direct_map_;
    const bool primary_only =
        fj_primary_only_.load(std::memory_order_relaxed);

    if (ABSL_PREDICT_FALSE(worker.is_overflow && primary_only)) {
      if (fj_overflow_open_.load(std::memory_order_acquire) &&
          fj_overflow_claimed_.fetch_add(1, std::memory_order_relaxed) <
              fj_max_overflow_helpers_.load(std::memory_order_relaxed)) {
        // Mid-batch I/O escalation: steal from all active primary slots.
        const size_t start_slot = worker.index % num_slots;
        for (size_t i = 0; i < num_slots; ++i) {
          const size_t s = (start_slot + i) % num_slots;
          if (fj_slots_[s].next_task.load(std::memory_order_relaxed) <
              fj_slots_[s].end_task) {
            DrainSlot(s, fn, ctx);
          }
        }
      }
    } else {
      const size_t my_slot =
          direct_map
              ? (1 + worker.index)
              : (1 + fj_claimed_.fetch_add(1, std::memory_order_relaxed));

      if (my_slot < num_slots) {
        DrainSlot(my_slot, fn, ctx);
        const uint32_t n_slots_u32 = static_cast<uint32_t>(num_slots);
        const uint32_t stride =
            direct_map
                ? (primary_only ? worker.primary_coprime : worker.coprime)
                : FindCoprime(
                      n_slots_u32,
                      static_cast<uint32_t>((worker.index + 1) * 257 + 13));
        uint32_t v = static_cast<uint32_t>(my_slot);
        for (size_t step = 1; step < num_slots; ++step) {
          v += stride;
          if (v >= n_slots_u32) v -= n_slots_u32;
          if (fj_slots_[v].next_task.load(std::memory_order_relaxed) <
              fj_slots_[v].end_task) {
            DrainSlot(v, fn, ctx);
          }
        }
      }
    }
  }
  return true;
}

bool ARThreadPool::TryRunConcurrentForkJoin(WorkerState& worker) {
  uint32_t mask = conc_active_mask_.load(std::memory_order_acquire);
  if (ABSL_PREDICT_TRUE(mask == 0)) return false;

  // Rotate starting bit by `worker.index` so workers spread evenly across
  // simultaneously active concurrent callers.
  const uint32_t shift =
      static_cast<uint32_t>(worker.index % kNumConcFjSlots);
  const uint32_t rotated =
      (shift == 0)
          ? mask
          : (((mask >> shift) | (mask << (kNumConcFjSlots - shift))) &
             ((uint32_t{1} << kNumConcFjSlots) - 1));

  bool did_work = false;
  uint32_t m = rotated;
  while (m != 0) {
    const uint32_t rel = CountTrailingZeros32(m);
    m &= (m - 1);
    const size_t slot_idx = (rel + shift) % kNumConcFjSlots;
    ConcurrentFjSlot& slot = conc_slots_[slot_idx];

    uint32_t s = slot.state.load(std::memory_order_acquire);
    const size_t max_helpers = slot.max_helpers.load(std::memory_order_relaxed);
    if ((s & ConcurrentFjSlot::kClosedBit) != 0 ||
        (s & ConcurrentFjSlot::kActiveMask) >= max_helpers) {
      continue;
    }
    if (slot.next_task.load(std::memory_order_relaxed) >=
        slot.end_task.load(std::memory_order_relaxed)) {
      continue;
    }
    bool joined = false;
    while ((s & ConcurrentFjSlot::kClosedBit) == 0 &&
           (s & ConcurrentFjSlot::kActiveMask) <
               slot.max_helpers.load(std::memory_order_relaxed)) {
      if (slot.state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        joined = true;
        break;
      }
    }
    if (!joined) continue;

    auto slot_exit = MakeScopeGuard([&slot]() {
      const uint32_t prev = slot.state.fetch_sub(1, std::memory_order_acq_rel);
      if ((prev & ConcurrentFjSlot::kActiveMask) == 1) {
        if ((prev & ConcurrentFjSlot::kWaitingBit) != 0) {
          FutexWakeAll(slot.state);
        }
      }
    });

    const size_t end_task = slot.end_task.load(std::memory_order_relaxed);
    const TaskFn fn = slot.fn;
    void* const ctx = slot.ctx;
    {
      for (;;) {
        const size_t t =
            slot.next_task.fetch_add(1, std::memory_order_relaxed);
        if (ABSL_PREDICT_FALSE(t >= end_task)) {
          conc_active_mask_.fetch_and(~(uint32_t{1} << slot_idx),
                                      std::memory_order_release);
          break;
        }
        if (t + 1 >= end_task) {
          conc_active_mask_.fetch_and(~(uint32_t{1} << slot_idx),
                                      std::memory_order_release);
        }
        did_work = true;
        fn(ctx, t);
      }
    }
  }
  return did_work;
}

bool ARThreadPool::TryRunAsyncTask(size_t worker_idx) {
  if (queued_tasks_.load(std::memory_order_acquire) == 0) {
    return false;
  }
  AsyncTask task;
  const size_t own_shard = worker_idx % num_async_shards_;
  const size_t hint_shard =
      async_last_shard_.load(std::memory_order_relaxed) % num_async_shards_;
  bool popped = TryPopFromShard(own_shard, task);
  if (!popped && hint_shard != own_shard) {
    popped = TryPopFromShard(hint_shard, task);
  }
  if (!popped) {
    for (size_t i = 1; i < num_async_shards_; ++i) {
      const size_t s = (own_shard + i) % num_async_shards_;
      if (s == hint_shard) continue;
      if (TryPopFromShard(s, task)) {
        popped = true;
        break;
      }
    }
  }
  if (!popped) {
    return false;
  }

  // Mark worker busy BEFORE decrementing `queued_tasks_` so `Schedule()` never
  // observes a transient gap where a task is neither queued nor busy.
  async_busy_workers_.fetch_add(1, std::memory_order_relaxed);
  queued_tasks_.fetch_sub(1, std::memory_order_release);
  auto busy_guard = MakeScopeGuard([this]() {
    async_busy_workers_.fetch_sub(1, std::memory_order_release);
  });
  {
    std::move(task.fn)();
    // Destroy captured state before `with_context` leaves scope.
    task.fn = nullptr;
  }
  return true;
}

bool ARThreadPool::HasWork(const WorkerState& worker) const {
  const uint64_t ep = fj_epoch_.load(std::memory_order_acquire);
  if ((ep & 3U) == 0 && ep != worker.last_fj_epoch) {
    if (!worker.is_overflow ||
        !fj_primary_only_.load(std::memory_order_relaxed) ||
        (fj_overflow_open_.load(std::memory_order_acquire) &&
         fj_overflow_claimed_.load(std::memory_order_relaxed) <
             fj_max_overflow_helpers_.load(std::memory_order_relaxed))) {
      return true;
    }
  }
  uint32_t cm = conc_active_mask_.load(std::memory_order_acquire);
  while (cm != 0) {
    const uint32_t s = CountTrailingZeros32(cm);
    cm &= (cm - 1);
    const ConcurrentFjSlot& slot = conc_slots_[s];
    const uint32_t st = slot.state.load(std::memory_order_acquire);
    if ((st & ConcurrentFjSlot::kClosedBit) == 0 &&
        (st & ConcurrentFjSlot::kActiveMask) <
            slot.max_helpers.load(std::memory_order_relaxed) &&
        slot.next_task.load(std::memory_order_relaxed) <
            slot.end_task.load(std::memory_order_relaxed)) {
      return true;
    }
  }
  if (queued_tasks_.load(std::memory_order_acquire) > 0) return true;
  if (stop_.load(std::memory_order_acquire)) return true;
  return false;
}

void ARThreadPool::UnlinkIdleLocked(WorkerState& worker, IdleTier& tier) {
  const uint32_t prev = worker.idle_prev;
  const uint32_t next = worker.idle_next;
  if (prev != kNoWorker) {
    workers_[prev].idle_next = next;
  } else {
    tier.head = next;
  }
  if (next != kNoWorker) {
    workers_[next].idle_prev = prev;
  }
  worker.idle_prev = kNoWorker;
  worker.idle_next = kNoWorker;
  worker.in_idle_list = false;
  worker.park_word.store(0, std::memory_order_release);
  tier.parked_count.fetch_sub(1, std::memory_order_relaxed);
}

void ARThreadPool::WakeTier(IdleTier& tier, size_t count, bool allow_chain) {
  if (count == 0) return;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (tier.parked_count.load(std::memory_order_relaxed) == 0) return;

  constexpr size_t kMaxLocalWake = 64;
  uint32_t to_wake[kMaxLocalWake];

  if (allow_chain && count > kDirectWakeBatch) {
    size_t n_popped = 0;
    {
      absl::MutexLock guard(tier.mutex);
      while (n_popped < kDirectWakeBatch && tier.head != kNoWorker) {
        const uint32_t w = tier.head;
        UnlinkIdleLocked(workers_[w], tier);
        to_wake[n_popped++] = w;
      }
      if (n_popped > 0) {
        const size_t remaining_needed = count - n_popped;
        const size_t remaining_parked =
            tier.parked_count.load(std::memory_order_relaxed);
        const uint32_t add = static_cast<uint32_t>(
            std::min(remaining_needed, remaining_parked));
        if (add > 0) {
          uint32_t cur = tier.wake_budget.load(std::memory_order_relaxed);
          const uint32_t cap = static_cast<uint32_t>(num_threads_);
          for (;;) {
            const uint32_t next =
                (cur + add > cap) ? cap : (cur + add);
            if (tier.wake_budget.compare_exchange_weak(
                    cur, next, std::memory_order_release,
                    std::memory_order_relaxed)) {
              break;
            }
          }
        }
      }
    }
    for (size_t i = 0; i < n_popped; ++i) {
      FutexWake(workers_[to_wake[i]].park_word, 1);
    }
    return;
  }

  size_t remaining = count;
  while (remaining > 0) {
    const size_t batch = std::min(remaining, kMaxLocalWake);
    size_t n_popped = 0;
    {
      absl::MutexLock guard(tier.mutex);
      while (n_popped < batch && tier.head != kNoWorker) {
        const uint32_t w = tier.head;
        UnlinkIdleLocked(workers_[w], tier);
        to_wake[n_popped++] = w;
      }
    }
    if (n_popped == 0) break;
    for (size_t i = 0; i < n_popped; ++i) {
      FutexWake(workers_[to_wake[i]].park_word, 1);
    }
    remaining -= n_popped;
  }
}

void ARThreadPool::WakeAllTier(IdleTier& tier) {
  tier.wake_budget.store(0, std::memory_order_relaxed);
  WakeTier(tier, num_threads_, /*allow_chain=*/false);
}

void ARThreadPool::WakeWorkers(size_t count, bool allow_overflow) {
  if (count == 0) return;
  const size_t primary_want = std::min(count, primary_threads_);
  WakeTier(primary_idle_, primary_want, /*allow_chain=*/true);
  if (allow_overflow && num_threads_ > primary_threads_) {
    const size_t overflow_want =
        (count > primary_threads_) ? (count - primary_threads_) : count;
    WakeTier(overflow_idle_, overflow_want, /*allow_chain=*/true);
  }
}

void ARThreadPool::ParkWorker(WorkerState& worker, IdleTier& tier) {
  {
    absl::MutexLock guard(tier.mutex);
    const uint32_t w = static_cast<uint32_t>(worker.index);
    const uint32_t old_head = tier.head;
    worker.idle_prev = kNoWorker;
    worker.idle_next = old_head;
    if (old_head != kNoWorker) {
      workers_[old_head].idle_prev = w;
    }
    tier.head = w;
    worker.in_idle_list = true;
    worker.park_word.store(1, std::memory_order_release);
    tier.parked_count.fetch_add(1, std::memory_order_relaxed);
  }

  std::atomic_thread_fence(std::memory_order_seq_cst);
  for (;;) {
    if (HasWork(worker)) {
      absl::MutexLock guard(tier.mutex);
      if (worker.in_idle_list) {
        UnlinkIdleLocked(worker, tier);
      }
      return;
    }
    FutexWaitOnce(worker.park_word, 1);
    if (worker.park_word.load(std::memory_order_acquire) == 0) {
      // Binary-tree chained LIFO wakeup handoff: if more workers are budgeted
      // and work is still available, wake up to 2 more warm LIFO peers.
      uint32_t budget = tier.wake_budget.load(std::memory_order_relaxed);
      if (budget > 0 && HasWork(worker)) {
        while (budget > 0) {
          const uint32_t take = std::min<uint32_t>(budget, 2);
          if (tier.wake_budget.compare_exchange_weak(
                  budget, budget - take, std::memory_order_acq_rel,
                  std::memory_order_relaxed)) {
            WakeTier(tier, take, /*allow_chain=*/false);
            break;
          }
        }
      }
      return;
    }
  }
}

void ARThreadPool::WorkerLoop(size_t worker_idx) {
  const ARThreadPool* const prev_pool = tls_current_pool;
  const size_t prev_idx = tls_worker_idx;
  tls_current_pool = this;
  tls_worker_idx = worker_idx;

  WorkerState& worker = workers_[worker_idx];
  IdleTier& my_tier = worker.is_overflow ? overflow_idle_ : primary_idle_;
  bool just_ran_async = false;

  for (;;) {
    if (TryRunForkJoin(worker)) {
      just_ran_async = false;
      continue;
    }
    if (TryRunConcurrentForkJoin(worker)) {
      just_ran_async = false;
      continue;
    }
    if (TryRunAsyncTask(worker_idx)) {
      just_ran_async = true;
      continue;
    }

    if (stop_.load(std::memory_order_acquire)) {
      if (TryRunAsyncTask(worker_idx)) continue;
      break;
    }

    if (just_ran_async && !worker.is_overflow && kAsyncCatchSpinIters > 0) {
      // Allow at most `kMaxAsyncHotCatchers` primary workers that just
      // completed an async task to spin briefly (~15us) before parking,
      // eliminating futex wake/wait churn on bursty Schedule() streams with 0%
      // idle CPU.
      uint32_t catchers = async_hot_catchers_.load(std::memory_order_relaxed);
      if (catchers < kMaxAsyncHotCatchers &&
          async_hot_catchers_.compare_exchange_weak(
              catchers, catchers + 1, std::memory_order_relaxed)) {
        bool woke_early = false;
        for (int spin = 0; spin < kAsyncCatchSpinIters; ++spin) {
          if (HasWork(worker)) {
            woke_early = true;
            break;
          }
          CpuPause();
        }
        async_hot_catchers_.fetch_sub(1, std::memory_order_relaxed);
        if (woke_early) continue;
      }
      just_ran_async = false;
    }

    if (HasWork(worker)) continue;
    ParkWorker(worker, my_tier);
  }

  tls_current_pool = prev_pool;
  tls_worker_idx = prev_idx;
}

ARThreadPool* ArrayRecordGlobalPool() {
  static ARThreadPool* pool_ = []() -> ARThreadPool* {
    const uint32_t flag_size = absl::GetFlag(FLAGS_array_record_global_pool_size);
    const size_t socket_cores = DetectSingleSocketCores();
    const size_t max_threads =
        (flag_size == 0) ? std::max<size_t>(64, 2 * socket_cores)
                         : static_cast<size_t>(flag_size);
    ARThreadPool::Options options;
    options.name_prefix = "ArrayRecordGlobalPool";
    options.primary_threads = std::min(max_threads, socket_cores);
    options.lazy_threads = true;
    return new ARThreadPool(max_threads, std::move(options));
  }();
  return pool_;
}

}  // namespace array_record
