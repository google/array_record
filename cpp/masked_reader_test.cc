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

#include "cpp/masked_reader.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>

#include "gtest/gtest.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "cpp/tri_state_ptr.h"
#include "riegeli/base/maker.h"
#include "riegeli/base/types.h"
#include "riegeli/bytes/buffer_options.h"
#include "riegeli/bytes/buffered_reader.h"
#include "riegeli/bytes/pullable_reader.h"
#include "riegeli/bytes/reader.h"
#include "riegeli/bytes/string_reader.h"

namespace array_record {
namespace {

using riegeli::StringReader;

TEST(MaskedReaderTest, SanityTest) {
  auto data = std::string("0123456789abcdef");
  auto base_reader = StringReader(data);
  // 56789abc
  auto masked_reader1 = MaskedReader(base_reader.NewReader(5), 8);
  // Matches where we offset the reader.
  EXPECT_EQ(masked_reader1.pos(), 5);
  // Matches offset + mask length
  EXPECT_EQ(masked_reader1.Size(), 8 + 5);
  {
    std::string result;
    masked_reader1.Read(4, result);
    EXPECT_EQ(result, "5678");
    EXPECT_EQ(masked_reader1.pos(), 5 + 4);
    masked_reader1.Read(4, result);
    EXPECT_EQ(result, "9abc");
    EXPECT_EQ(masked_reader1.pos(), 5 + 8);
  }

  auto masked_reader2 = masked_reader1.NewReader(7);
  // Size does not change
  EXPECT_EQ(masked_reader2->Size(), 8 + 5);
  // pos is the new position we set from NewReader
  EXPECT_EQ(masked_reader2->pos(), 7);
  {
    std::string result;
    masked_reader2->Read(4, result);
    EXPECT_EQ(result, "789a");
  }

  // Reaching position that is out of bound does not fail the base reader.
  // It simply returns a nullptr.
  EXPECT_EQ(masked_reader1.NewReader(0), nullptr);
  EXPECT_EQ(masked_reader1.NewReader(20), nullptr);
  EXPECT_TRUE(masked_reader1.ok());

  // Support seek
  masked_reader1.Seek(6);
  {
    std::string result;
    masked_reader1.Read(4, result);
    EXPECT_EQ(result, "6789");
  }

  // Seek beyond buffer is a failure.
  EXPECT_FALSE(masked_reader1.Seek(20));
}

TEST(MaskedReaderTest, SharedRefAndNullptrTest) {
  std::string data = "0123456789abcdef";
  TriStatePtr<riegeli::Reader> main_reader(
      riegeli::Maker<StringReader>(data));
  auto shared_reader = main_reader.MakeShared();
  ASSERT_TRUE(shared_reader->Seek(4));

  MaskedReader masked_reader(shared_reader, 6);
  ASSERT_TRUE(masked_reader.ok());
  EXPECT_EQ(masked_reader.pos(), 4);
  EXPECT_EQ(masked_reader.Size(), 10);
  std::string result;
  EXPECT_TRUE(masked_reader.Read(6, result));
  EXPECT_EQ(result, "456789");

  MaskedReader null_reader(std::unique_ptr<riegeli::Reader>(nullptr), 6);
  EXPECT_FALSE(null_reader.ok());
}

class CountingBufferedReader : public riegeli::BufferedReader {
 public:
  CountingBufferedReader(absl::string_view data, size_t buffer_size,
                         std::atomic<int>* read_calls,
                         std::atomic<size_t>* last_read_size)
      : BufferedReader(
            riegeli::BufferOptions().set_buffer_size(buffer_size)),
        data_(data),
        read_calls_(read_calls),
        last_read_size_(last_read_size) {
    set_exact_size(data_.size());
  }

  bool SupportsRandomAccess() override { return true; }
  bool SupportsNewReader() override { return true; }

 protected:
  bool ReadInternal(size_t min_length, size_t max_length, char* dest) override {
    if (limit_pos() >= data_.size()) return false;
    const size_t avail = data_.size() - static_cast<size_t>(limit_pos());
    const size_t n = std::min(max_length, avail);
    std::memcpy(dest, data_.data() + limit_pos(), n);
    move_limit_pos(n);
    read_calls_->fetch_add(1);
    last_read_size_->store(n);
    return n >= min_length;
  }

  bool SeekBehindBuffer(riegeli::Position new_pos) override {
    set_limit_pos(std::min<riegeli::Position>(new_pos, data_.size()));
    return new_pos <= data_.size();
  }

  std::unique_ptr<riegeli::Reader> NewReaderImpl(
      riegeli::Position initial_pos) override {
    auto r = std::make_unique<CountingBufferedReader>(
        data_, buffer_options().max_buffer_size(), read_calls_,
        last_read_size_);
    r->Seek(initial_pos);
    return r;
  }

 private:
  absl::string_view data_;
  std::atomic<int>* read_calls_;
  std::atomic<size_t>* last_read_size_;
};

class CountingPullableReader : public riegeli::PullableReader {
 public:
  CountingPullableReader(absl::string_view data, size_t buffer_size,
                         std::atomic<int>* pull_calls,
                         std::atomic<int>* direct_cord_reads,
                         std::atomic<size_t>* last_cord_read_size)
      : data_(data),
        buffer_size_(buffer_size),
        pull_calls_(pull_calls),
        direct_cord_reads_(direct_cord_reads),
        last_cord_read_size_(last_cord_read_size) {}

  bool SupportsRandomAccess() override { return true; }
  bool SupportsNewReader() override { return true; }

 protected:
  bool PullBehindScratch(size_t /*recommended_length*/) override {
    if (limit_pos() >= data_.size()) return false;
    const size_t avail = data_.size() - static_cast<size_t>(limit_pos());
    const size_t n = std::min(buffer_size_, avail);
    set_buffer(data_.data() + limit_pos(), n);
    move_limit_pos(n);
    pull_calls_->fetch_add(1);
    return true;
  }

  bool ReadBehindScratch(size_t length, absl::Cord& dest) override {
    const size_t cur = static_cast<size_t>(pos());
    set_buffer();
    set_limit_pos(cur);
    if (cur >= data_.size()) return false;
    const size_t n = std::min(length, data_.size() - cur);
    dest.Append(data_.substr(cur, n));
    move_limit_pos(n);
    direct_cord_reads_->fetch_add(1);
    last_cord_read_size_->store(n);
    return n == length;
  }

  bool SeekBehindScratch(riegeli::Position new_pos) override {
    set_buffer();
    set_limit_pos(std::min<riegeli::Position>(new_pos, data_.size()));
    return new_pos <= data_.size();
  }

  std::optional<riegeli::Position> SizeImpl() override { return data_.size(); }

  std::unique_ptr<riegeli::Reader> NewReaderImpl(
      riegeli::Position initial_pos) override {
    auto r = std::make_unique<CountingPullableReader>(
        data_, buffer_size_, pull_calls_, direct_cord_reads_,
        last_cord_read_size_);
    r->Seek(initial_pos);
    return r;
  }

 private:
  absl::string_view data_;
  size_t buffer_size_;
  std::atomic<int>* pull_calls_;
  std::atomic<int>* direct_cord_reads_;
  std::atomic<size_t>* last_cord_read_size_;
};

TEST(MaskedReaderTest, BufferedReaderLargerThanBufferSizeDirectRead) {
  std::string payload(100000, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>((i * 17 + 3) & 0xff);
  }
  std::atomic<int> read_calls{0};
  std::atomic<size_t> last_read_size{0};
  CountingBufferedReader base_reader(payload, /*buffer_size=*/1024, &read_calls,
                                     &last_read_size);
  constexpr size_t kOffset = 1234;
  constexpr size_t kLength = 80000;
  MaskedReader masked(base_reader.NewReader(kOffset, kLength), kLength);
  ASSERT_TRUE(masked.ok()) << masked.status();
  EXPECT_EQ(read_calls.load(), 1);
  EXPECT_EQ(last_read_size.load(), kLength);

  std::string got;
  ASSERT_TRUE(masked.Read(kLength, got));
  EXPECT_EQ(got, payload.substr(kOffset, kLength));
}

TEST(MaskedReaderTest, PullableReaderLargerThanBufferSizeDirectRead) {
  std::string payload(100000, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>((i * 29 + 5) & 0xff);
  }
  std::atomic<int> pull_calls{0};
  std::atomic<int> direct_cord_reads{0};
  std::atomic<size_t> last_cord_read_size{0};
  CountingPullableReader base_reader(payload, /*buffer_size=*/1024, &pull_calls,
                                     &direct_cord_reads, &last_cord_read_size);
  constexpr size_t kOffset = 1234;
  constexpr size_t kLength = 80000;
  MaskedReader masked(base_reader.NewReader(kOffset, kLength), kLength);
  ASSERT_TRUE(masked.ok()) << masked.status();
  EXPECT_EQ(pull_calls.load(), 0);
  EXPECT_EQ(direct_cord_reads.load(), 1);
  EXPECT_EQ(last_cord_read_size.load(), kLength);

  std::string got;
  ASSERT_TRUE(masked.Read(kLength, got));
  EXPECT_EQ(got, payload.substr(kOffset, kLength));
}

}  // namespace

}  // namespace array_record
