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

#include "cpp/tri_state_ptr.h"

#include <atomic>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>

#include "gtest/gtest.h"
#include "absl/synchronization/notification.h"
#include "cpp/common.h"
#include "cpp/thread_pool.h"
#include "riegeli/base/maker.h"

namespace array_record {
namespace {

class FooBase {
 public:
  virtual ~FooBase() = default;
  virtual int value() const = 0;
  virtual void add_value(int v) = 0;
  virtual void mul_value(int v) = 0;
};

class Foo : public FooBase {
 public:
  explicit Foo(int v) : value_(v) {}
  DECLARE_MOVE_ONLY_CLASS(Foo);

  int value() const override { return value_; };
  void add_value(int v) override { value_ += v; }
  void mul_value(int v) override { value_ *= v; }

 private:
  int value_;
};

class TriStatePtrTest : public testing::Test {
 public:
  TriStatePtrTest() : pool_(ArrayRecordGlobalPool()) {}

 protected:
  ARThreadPool* pool_;
};

TEST_F(TriStatePtrTest, SanityTest) {
  TriStatePtr<FooBase> foo_main(std::move(riegeli::Maker<Foo>(1)));
  EXPECT_EQ(foo_main.state(), TriStatePtr<FooBase>::State::kNoRef);
  absl::Notification notification;
  {
    pool_->Schedule(
        [foo_shared = foo_main.MakeShared(), &notification]() mutable {
          notification.WaitForNotification();
          EXPECT_EQ(foo_shared->value(), 1);
          const auto second_foo_shared = foo_shared;
          foo_shared->add_value(1);
          EXPECT_EQ(second_foo_shared->value(), 2);
        });
  }
  EXPECT_EQ(foo_main.state(), TriStatePtr<FooBase>::State::kSharing);
  notification.Notify();
  auto foo_unique = foo_main.WaitAndMakeUnique();
  foo_unique->mul_value(3);
  EXPECT_EQ(foo_unique->value(), 6);
  EXPECT_EQ(foo_main.state(), TriStatePtr<FooBase>::State::kUnique);
}

TEST_F(TriStatePtrTest, SharedRefCopyAssignDifferentParent) {
  TriStatePtr<FooBase> foo_a(riegeli::Maker<Foo>(10));
  TriStatePtr<FooBase> foo_b(riegeli::Maker<Foo>(20));
  {
    auto ref_a = foo_a.MakeShared();
    auto ref_b = foo_b.MakeShared();
    EXPECT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kSharing);
    EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kSharing);

    ref_a = ref_b;
    EXPECT_EQ(ref_a->value(), 20);
    // Reassigning ref_a must release the last reference to foo_a.
    EXPECT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kNoRef);
    EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kSharing);
    auto unique_a = foo_a.WaitAndMakeUnique();
    EXPECT_EQ(unique_a->value(), 10);
  }
  EXPECT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kNoRef);
  EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kNoRef);
}

TEST_F(TriStatePtrTest, SharedRefCopyAssignSameParentAndSelf) {
  TriStatePtr<FooBase> foo_main(riegeli::Maker<Foo>(7));
  {
    auto ref1 = foo_main.MakeShared();
    auto ref2 = foo_main.MakeShared();
    ref1 = ref2;
    auto& alias = ref1;
    ref1 = alias;
    EXPECT_EQ(ref1->value(), 7);
    EXPECT_EQ(foo_main.state(), TriStatePtr<FooBase>::State::kSharing);
  }
  EXPECT_EQ(foo_main.state(), TriStatePtr<FooBase>::State::kNoRef);
  auto unique = foo_main.WaitAndMakeUnique();
  EXPECT_EQ(unique->value(), 7);
}

TEST_F(TriStatePtrTest, SharedRefMoveConstructAndAssign) {
  TriStatePtr<FooBase> foo_a(riegeli::Maker<Foo>(1));
  TriStatePtr<FooBase> foo_b(riegeli::Maker<Foo>(2));
  {
    auto ref_a = foo_a.MakeShared();
    auto ref_b = foo_b.MakeShared();
    TriStatePtr<FooBase>::SharedRef moved_b(std::move(ref_b));
    EXPECT_EQ(moved_b->value(), 2);

    // Move-assign across different parents: releases foo_a.
    ref_a = std::move(moved_b);
    EXPECT_EQ(ref_a->value(), 2);
    EXPECT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kNoRef);
    EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kSharing);

    // Move-assign between two refs to the same parent.
    auto ref_b2 = foo_b.MakeShared();
    ref_a = std::move(ref_b2);
    auto& alias = ref_a;
    ref_a = std::move(alias);
    EXPECT_EQ(ref_a->value(), 2);
    EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kSharing);
  }
  EXPECT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kNoRef);
  EXPECT_EQ(foo_b.state(), TriStatePtr<FooBase>::State::kNoRef);
}

TEST_F(TriStatePtrTest, SharedRefConcurrentCopyAssignAndMakeShared) {
  constexpr int kIterations = 5000;
  TriStatePtr<FooBase> foo_b(riegeli::Maker<Foo>(2));
  auto ref_b = foo_b.MakeShared();
  for (int i = 0; i < kIterations; ++i) {
    TriStatePtr<FooBase> foo_a(riegeli::Maker<Foo>(1));
    std::optional<TriStatePtr<FooBase>::SharedRef> ref_a(foo_a.MakeShared());
    std::atomic<bool> go = false;
    std::thread reassigner([&] {
      while (!go.load(std::memory_order_acquire)) {
      }
      *ref_a = ref_b;
    });
    go.store(true, std::memory_order_release);
    TriStatePtr<FooBase>::SharedRef second = foo_a.MakeShared();
    reassigner.join();
    ASSERT_EQ(foo_a.state(), TriStatePtr<FooBase>::State::kSharing)
        << "iteration " << i;
  }
}

}  // namespace
}  // namespace array_record
