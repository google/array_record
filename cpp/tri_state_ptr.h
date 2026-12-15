/* Copyright 2024 Google LLC. All Rights Reserved.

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

#ifndef ARRAY_RECORD_CPP_TRI_STATE_PTR_H_
#define ARRAY_RECORD_CPP_TRI_STATE_PTR_H_

#include <stddef.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/synchronization/mutex.h"
#include "cpp/common.h"

namespace array_record {

/** TriStatePtr is a wrapper around a pointer that allows for a unique and
 * shared reference.
 *
 * There are three states:
 *
 * - NoRef: The object does not have shared or unique references.
 * - Sharing: The object is shared.
 * - Unique: The object is referenced by a unique pointer wrapper.
 *
 * The state transition from NoRef to Shared when MakeShared is called.
 * An internal refernce count is incremented when a SharedRef is created.
 *
 *      SharedRef ref = MakeShared();           --
 * NoRef ----------------------------> Sharing /  | MakeShared()
 *         All SharedRef deallocated           <--
 *       <----------------------------
 *
 * The state can also transition to Unique when WaitAndMakeUnique is called.
 * We can only hold one unique reference at a time.
 *
 *      UniqueRef ref = WaitAndMakeUnique();
 * NoRef ----------------------------> Unique
 *         The UniqueRef is deallocated
 *       <----------------------------
 *
 * Other than the state transition above, state transitions methods would block
 * until the specified state is possible. On deallocation, the destructor blocks
 * until the state is NoRef.
 *
 * Example usage:
 *
 *   TriStatePtr<FooBase, Foo> main(riegeli::Maker(...));
 *   // Create a shared reference to work on other threads.
 *   pool->Schedule([refobj = foo_ptr.MakeShared()] {
 *     refobj->FooMethod();
 *   });
 *
 *   // Blocks until refobj is out of scope.
 *   auto unique_ref = main.WaitAndMakeUnique();
 *   unique_ref->CleanupFoo();
 *
 * Synchronization invariants:
 * - `state_` is guarded by `mu_`:
 *   - `kNoRef`   <=> `ref_count_ == 0` and no `UniqueRef` is active.
 *   - `kSharing` <=> `ref_count_ >= 1` (at least one live `SharedRef`).
 *   - `kUnique`  <=> one live `UniqueRef` (`ref_count_ == 0`).
 * - `ref_count_` may be incremented without `mu_` only when copying an already
 *   live `SharedRef` (which guarantees `ref_count_ >= 1` and `kSharing`).
 *   Transitions `0 -> 1` (`MakeShared`) and `1 -> 0` (`SharedRef::Release`)
 *   MUST occur while holding `mu_` so `ref_count_` and `state_` stay in sync.
 * - Memory ordering: copy increments use `memory_order_relaxed` (ownership is
 *   already held by `other`). Release decrements use `memory_order_acq_rel` so
 *   all accesses to `*ptr_` by every `SharedRef` happen-before the final
 *   `1 -> 0` transition under `mu_`, which in turn happens-before
 *   `WaitAndMakeUnique()` and `~TriStatePtr()`.
 */
template <typename BaseT>
class TriStatePtr {
 public:
  DECLARE_IMMOBILE_CLASS(TriStatePtr);
  TriStatePtr() = default;

  ~TriStatePtr() {
    absl::MutexLock l(&mu_);
    mu_.Await(absl::Condition(
        +[](State* sharing_state) { return *sharing_state == State::kNoRef; },
        &state_));
  }

  explicit TriStatePtr(std::unique_ptr<BaseT> ptr) : ptr_(std::move(ptr)) {}

  class SharedRef {
   public:
    SharedRef(TriStatePtr<BaseT>* parent) : parent_(parent) {}

    SharedRef(const SharedRef& other) : parent_(other.parent_) {
      if (parent_ != nullptr) {
        // Safe without `mu_` because `other` is live, so `ref_count_ >= 1` and
        // `state_ == State::kSharing` cannot transition to `kNoRef`.
        parent_->ref_count_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    SharedRef& operator=(const SharedRef& other) {
      // Short-circuit self-assignment and same-parent assignment; skipping this
      // would either leak a reference count or risk dropping `ref_count_` to 0.
      if (parent_ == other.parent_) {
        return *this;
      }
      // Retain `other.parent_` before releasing `parent_` so only one mutex is
      // ever acquired at a time and the target stays alive across `Release()`.
      if (other.parent_ != nullptr) {
        other.parent_->ref_count_.fetch_add(1, std::memory_order_relaxed);
      }
      Release();
      parent_ = other.parent_;
      return *this;
    }
    SharedRef(SharedRef&& other) noexcept
        : parent_(std::exchange(other.parent_, nullptr)) {}
    SharedRef& operator=(SharedRef&& other) noexcept {
      if (this == &other) {
        return *this;
      }
      Release();
      parent_ = std::exchange(other.parent_, nullptr);
      return *this;
    }

    ~SharedRef() { Release(); }

    const BaseT& operator*() const { return *parent_->ptr_.get(); }
    const BaseT* operator->() const { return parent_->ptr_.get(); }
    BaseT& operator*() { return *parent_->ptr_.get(); }
    BaseT* operator->() { return parent_->ptr_.get(); }

   private:
    // Lock-free fast path: atomically decrements `ref_count_` by 1 *once* if
    // and only if `ref_count_ > 1` (at least one other `SharedRef` remains
    // alive). Returns true on that single decrement, or false without
    // decrementing if `ref_count_` reached 1.
    //
    // Why we must NOT decrement `1 -> 0` before acquiring `mu_`:
    //   1) Without re-checking `ref_count_` under `mu_`, a concurrent
    //      `MakeShared()` between `fetch_sub(1)` and `MutexLock(mu_)` revives
    //      `ref_count_` (`0 -> 1`) and returns a live `SharedRef`, which the
    //      delayed destructor then corrupts by setting `state_ = kNoRef`.
    //   2) Even *with* a `ref_count_ == 0` re-check under `mu_`, if Thread 1
    //      decrements `1 -> 0` outside `mu_` and is preempted before locking
    //      `mu_`, Thread 2 can call `MakeShared()` (`0 -> 1`), drop its
    //      `SharedRef` (`1 -> 0`, setting `state_ = kNoRef`), and then:
    //        a) `~TriStatePtr()` observes `kNoRef` and destroys `parent_`
    //           (freeing `mu_`), causing Thread 1's lock to use-after-free; OR
    //        b) `WaitAndMakeUnique()` observes `kNoRef` and sets `kUnique`
    //           (with `ref_count_ == 0`), after which Thread 1 acquires `mu_`,
    //           sees `ref_count_ == 0`, and overwrites `state_ = kNoRef` while
    //           the `UniqueRef` is still live.
    //
    // By refusing to decrement when `count == 1`, this `SharedRef` keeps
    // `ref_count_ >= 1` (pinning `state_ == kSharing` and keeping `parent_`
    // alive) until `mu_` is held in `Release()`.
    bool TryDecrementIfNotLast() {
      int32_t count = parent_->ref_count_.load(std::memory_order_relaxed);
      while (count > 1) {
        if (parent_->ref_count_.compare_exchange_strong(
                count, count - 1, std::memory_order_acq_rel,
                std::memory_order_relaxed)) {
          return true;
        }
      }
      return false;
    }

    void Release() {
      if (parent_ == nullptr) {
        return;
      }
      if (TryDecrementIfNotLast()) {
        return;
      }
      // Slow path: `ref_count_` was observed as 1 (not yet decremented). Lock
      // `mu_` first so `state_` cannot become `kNoRef` and `~TriStatePtr()`
      // cannot destroy `parent_` until after this lock is released. Note that
      // another thread may have called `MakeShared()` before we acquired `mu_`,
      // so we only transition to `kNoRef` if our `fetch_sub(1)` actually
      // performs the `1 -> 0` transition.
      absl::MutexLock l(parent_->mu_);
      if (parent_->ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        parent_->state_ = State::kNoRef;
      }
    }

    TriStatePtr<BaseT>* parent_ = nullptr;
  };

  class UniqueRef {
   public:
    DECLARE_MOVE_ONLY_CLASS(UniqueRef);
    UniqueRef(TriStatePtr<BaseT>* parent) : parent_(parent) {}

    ~UniqueRef() {
      absl::MutexLock l(&parent_->mu_);
      parent_->state_ = State::kNoRef;
    }

    const BaseT& operator*() const { return *parent_->ptr_.get(); }
    const BaseT* operator->() const { return parent_->ptr_.get(); }
    BaseT& operator*() { return *parent_->ptr_.get(); }
    BaseT* operator->() { return parent_->ptr_.get(); }

   private:
    TriStatePtr<BaseT>* parent_;
  };

  SharedRef MakeShared() {
    absl::MutexLock l(&mu_);
    mu_.Await(absl::Condition(
        +[](State* sharing_state) { return *sharing_state != State::kUnique; },
        &state_));
    state_ = State::kSharing;
    ref_count_++;
    return SharedRef(this);
  }

  UniqueRef WaitAndMakeUnique() {
    absl::MutexLock l(&mu_);
    mu_.Await(absl::Condition(
        +[](State* sharing_state) { return *sharing_state == State::kNoRef; },
        &state_));
    state_ = State::kUnique;
    return UniqueRef(this);
  }

  enum class State {
    kNoRef = 0,
    kSharing = 1,
    kUnique = 2,
  };

  State state() const {
    absl::MutexLock l(&mu_);
    return state_;
  }

 private:
  mutable absl::Mutex mu_;
  std::atomic_int32_t ref_count_ = 0;
  State state_ ABSL_GUARDED_BY(mu_) = State::kNoRef;
  std::unique_ptr<BaseT> ptr_;
};

}  // namespace array_record

#endif  // ARRAY_RECORD_CPP_TRI_STATE_PTR_H_
