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

#include "cpp/array_record_reader.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "cpp/array_record_writer.h"
#include "cpp/common.h"
#include "cpp/layout.pb.h"
#include "cpp/parallel_for.h"
#include "cpp/test_utils.h"
#include "cpp/thread_pool.h"
#include "riegeli/base/maker.h"
#include "riegeli/base/types.h"
#include "riegeli/bytes/buffer_options.h"
#include "riegeli/bytes/buffered_reader.h"
#include "riegeli/bytes/chain_writer.h"
#include "riegeli/bytes/pullable_reader.h"
#include "riegeli/bytes/reader.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "riegeli/chunk_encoding/chunk.h"
#include "riegeli/chunk_encoding/chunk_decoder.h"
#include "riegeli/chunk_encoding/compressor_options.h"
#include "riegeli/chunk_encoding/constants.h"
#include "riegeli/chunk_encoding/simple_encoder.h"
#include "riegeli/records/chunk_reader.h"
#include "riegeli/records/chunk_writer.h"

constexpr uint32_t kDatasetSize = 3210;

namespace array_record {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

enum class CompressionType { kUncompressed, kBrotli, kZstd, kSnappy };

using IndexStorageOption = ArrayRecordReaderBase::Options::IndexStorageOption;

// Tuple params
//   CompressionType
//   transpose
//   use_thread_pool
//   optimize_for_random_access
//   index_storage_option
class ArrayRecordReaderTest
    : public testing::TestWithParam<
          std::tuple<CompressionType, bool, bool, bool, IndexStorageOption>> {
 public:
  ARThreadPool* get_pool() { return ArrayRecordGlobalPool(); }
  ArrayRecordWriterBase::Options GetWriterOptions() {
    auto options = ArrayRecordWriterBase::Options();
    switch (std::get<0>(GetParam())) {
      case CompressionType::kUncompressed:
        options.set_uncompressed();
        break;
      case CompressionType::kBrotli:
        options.set_brotli();
        break;
      case CompressionType::kZstd:
        options.set_zstd();
        break;
      case CompressionType::kSnappy:
        options.set_snappy();
        break;
    }
    options.set_transpose(transpose());
    return options;
  }

  bool transpose() { return std::get<1>(GetParam()); }
  bool use_thread_pool() { return std::get<2>(GetParam()); }
  bool optimize_for_random_access() { return std::get<3>(GetParam()); }
  IndexStorageOption index_storage_option() { return std::get<4>(GetParam()); }
};

TEST_P(ArrayRecordReaderTest, MoveTest) {
  std::string encoded;
  auto writer_options = GetWriterOptions().set_group_size(2);
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);

  // Empty string should not crash the writer or the reader.
  std::vector<std::string> test_str{"aaa", "", "ccc", "dd", "e"};
  for (const auto& s : test_str) {
    EXPECT_TRUE(writer.WriteRecord(s));
  }
  ASSERT_TRUE(writer.Close());

  auto reader_opt = ArrayRecordReaderBase::Options();
  reader_opt.set_index_storage_option(index_storage_option());
  if (optimize_for_random_access()) {
    reader_opt.set_max_parallelism(0);
    reader_opt.set_readahead_buffer_size(0);
  }

  auto reader_before_move =
      ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded),
                        reader_opt, use_thread_pool() ? get_pool() : nullptr);
  ASSERT_TRUE(reader_before_move.status().ok());

  ASSERT_TRUE(
      reader_before_move
          .ParallelReadRecords([&](uint64_t record_index,
                                   absl::string_view record) -> absl::Status {
            EXPECT_EQ(record, test_str[record_index]);
            return absl::OkStatus();
          })
          .ok());

  EXPECT_EQ(reader_before_move.RecordGroupSize(), 2);

  ArrayRecordReader reader = std::move(reader_before_move);
  // Once a reader is moved, it is closed.
  ASSERT_FALSE(reader_before_move.is_open());  // NOLINT

  auto recorded_writer_options = ArrayRecordWriterBase::Options::FromString(
                                     reader.WriterOptionsString().value())
                                     .value();
  EXPECT_EQ(writer_options.compression_type(),
            recorded_writer_options.compression_type());
  EXPECT_EQ(writer_options.compression_level(),
            recorded_writer_options.compression_level());
  EXPECT_EQ(writer_options.transpose(), recorded_writer_options.transpose());

  std::vector<uint64_t> indices = {1, 2, 4};
  ASSERT_TRUE(reader
                  .ParallelReadRecordsWithIndices(
                      indices,
                      [&](uint64_t indices_idx,
                          absl::string_view record) -> absl::Status {
                        EXPECT_EQ(record, test_str[indices[indices_idx]]);
                        return absl::OkStatus();
                      })
                  .ok());

  absl::string_view record_view;
  for (auto i : IndicesOf(test_str)) {
    EXPECT_TRUE(reader.ReadRecord(&record_view));
    EXPECT_EQ(record_view, test_str[i]);
  }
  // Cannot read once we are at the end of the file.
  EXPECT_FALSE(reader.ReadRecord(&record_view));
  // But the reader should still be healthy.
  EXPECT_TRUE(reader.ok());

  // Seek to a particular record works.
  EXPECT_TRUE(reader.SeekRecord(2));
  EXPECT_TRUE(reader.ReadRecord(&record_view));
  EXPECT_EQ(record_view, test_str[2]);

  // Seek out of bound would not fail.
  EXPECT_TRUE(reader.SeekRecord(10));
  EXPECT_FALSE(reader.ReadRecord(&record_view));
  EXPECT_TRUE(reader.ok());

  EXPECT_EQ(reader.RecordGroupSize(), 2);

  ASSERT_TRUE(reader.Close());
}

TEST_P(ArrayRecordReaderTest, ReadRecordWithIndexTest) {
  std::mt19937 bitgen(42);
  // Mix of empty, small, and multi-block (>64 KiB) records to exercise
  // block-header stripping across all compression and transpose modes.
  std::vector<std::string> records = {
      "",
      "short",
      MTRandomBytes(bitgen, 70000),
      MTRandomBytes(bitgen, 150000),
      "tail",
  };

  for (uint32_t group_size : {1u, 2u}) {
    for (bool pad : {false, true}) {
      std::string encoded;
      auto writer_options = GetWriterOptions()
                                .set_group_size(group_size)
                                .set_pad_to_block_boundary(pad);
      auto writer =
          ArrayRecordWriter(riegeli::Maker<riegeli::StringWriter>(&encoded),
                            writer_options, nullptr);
      for (const std::string& rec : records) {
        ASSERT_TRUE(writer.WriteRecord(rec));
      }
      ASSERT_TRUE(writer.Close());

      auto reader_opt = ArrayRecordReaderBase::Options();
      reader_opt.set_index_storage_option(index_storage_option());
      if (optimize_for_random_access()) {
        reader_opt.set_max_parallelism(0);
        reader_opt.set_readahead_buffer_size(0);
      }
      auto reader = ArrayRecordReader(
          riegeli::Maker<riegeli::StringReader>(encoded), reader_opt,
          use_thread_pool() ? get_pool() : nullptr);
      ASSERT_TRUE(reader.ok()) << reader.status();

      // Sequential position must remain untouched by ReadRecordWithIndex.
      ASSERT_TRUE(reader.SeekRecord(1));
      for (uint64_t idx : {3, 0, 4, 2, 1}) {
        absl::Cord cord_rec;
        ASSERT_TRUE(reader.ReadRecordWithIndex(idx, cord_rec).ok());
        EXPECT_EQ(cord_rec, records[idx]);
        std::string str_rec;
        ASSERT_TRUE(reader.ReadRecordWithIndex(idx, str_rec).ok());
        EXPECT_EQ(str_rec, records[idx]);
      }
      EXPECT_EQ(reader.RecordIndex(), 1);
      absl::string_view seq_view;
      ASSERT_TRUE(reader.ReadRecord(&seq_view));
      EXPECT_EQ(seq_view, records[1]);

      // Out-of-range checks.
      absl::Cord oob_cord;
      EXPECT_EQ(reader.ReadRecordWithIndex(records.size(), oob_cord).code(),
                absl::StatusCode::kOutOfRange);
      std::string oob_str;
      EXPECT_EQ(reader.ReadRecordWithIndex(records.size(), oob_str).code(),
                absl::StatusCode::kOutOfRange);

      // Duplicate indices in ParallelReadRecordsWithIndices (exercises
      // group_size:1 single-chunk fast path with repeated entries).
      std::vector<uint64_t> dup_indices = {2, 2, 0, 3, 2};
      std::vector<std::string> got(dup_indices.size());
      ASSERT_TRUE(reader
                      .ParallelReadRecordsWithIndices(
                          dup_indices,
                          [&](uint64_t indices_idx,
                              absl::string_view data) -> absl::Status {
                            got[indices_idx] = std::string(data);
                            return absl::OkStatus();
                          })
                      .ok());
      for (size_t i = 0; i < dup_indices.size(); ++i) {
        EXPECT_EQ(got[i], records[dup_indices[i]]);
      }

      ASSERT_TRUE(reader.Close());
    }
  }
}

TEST_P(ArrayRecordReaderTest, RandomDatasetTest) {
  std::mt19937 bitgen;
  std::vector<std::string> records(kDatasetSize);
  std::uniform_int_distribution<> dist(0, 123);
  for (auto i : Seq(kDatasetSize)) {
    size_t len = dist(bitgen);
    records[i] = MTRandomBytes(bitgen, len);
  }

  std::string encoded;
  auto writer =
      ArrayRecordWriter(riegeli::Maker<riegeli::StringWriter>(&encoded),
                        GetWriterOptions(), get_pool());
  for (auto i : Seq(kDatasetSize)) {
    EXPECT_TRUE(writer.WriteRecord(records[i]));
  }
  ASSERT_TRUE(writer.Close());

  auto reader_opt = ArrayRecordReaderBase::Options();
  reader_opt.set_index_storage_option(index_storage_option());
  if (optimize_for_random_access()) {
    reader_opt.set_max_parallelism(0);
    reader_opt.set_readahead_buffer_size(0);
  }

  auto reader =
      ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded),
                        reader_opt, use_thread_pool() ? get_pool() : nullptr);
  ASSERT_TRUE(reader.status().ok());
  EXPECT_EQ(reader.NumRecords(), kDatasetSize);
  uint64_t group_size =
      std::min(ArrayRecordWriterBase::Options::kDefaultGroupSize, kDatasetSize);
  EXPECT_EQ(reader.RecordGroupSize(), group_size);

  // vector bool is casted as bit string, which is not thread safe to write.
  std::vector<int> read_all_records(kDatasetSize, 0);
  ASSERT_TRUE(reader
                  .ParallelReadRecords(
                      [&](uint64_t record_index,
                          absl::string_view result_view) -> absl::Status {
                        EXPECT_EQ(result_view, records[record_index]);
                        EXPECT_FALSE(read_all_records[record_index]);
                        read_all_records[record_index] = 1;
                        return absl::OkStatus();
                      })
                  .ok());
  for (auto record_was_read : read_all_records) {
    EXPECT_TRUE(record_was_read);
  }

  std::vector<uint64_t> indices = {0, 3, 5, 7, 101, 2000};
  // vector bool is casted as bit string, which is not thread safe to write.
  std::vector<int> read_indexed_records(indices.size(), 0);
  ASSERT_TRUE(reader
                  .ParallelReadRecordsWithIndices(
                      indices,
                      [&](uint64_t indices_idx,
                          absl::string_view result_view) -> absl::Status {
                        EXPECT_EQ(result_view, records[indices[indices_idx]]);
                        EXPECT_FALSE(read_indexed_records[indices_idx]);
                        read_indexed_records[indices_idx] = 1;
                        return absl::OkStatus();
                      })
                  .ok());
  for (auto record_was_read : read_indexed_records) {
    EXPECT_TRUE(record_was_read);
  }

  uint64_t begin = 10, end = 101;
  // vector bool is casted as bit string, which is not thread safe to write.
  std::vector<int> read_range_records(end - begin, 0);
  ASSERT_TRUE(reader
                  .ParallelReadRecordsInRange(
                      begin, end,
                      [&](uint64_t record_index,
                          absl::string_view result_view) -> absl::Status {
                        EXPECT_EQ(result_view, records[record_index]);
                        EXPECT_FALSE(read_range_records[record_index - begin]);
                        read_range_records[record_index - begin] = 1;
                        return absl::OkStatus();
                      })
                  .ok());
  for (auto record_was_read : read_range_records) {
    EXPECT_TRUE(record_was_read);
  }

  // Test sequential read
  absl::string_view result_view;
  for (auto record_index : Seq(kDatasetSize)) {
    ASSERT_TRUE(reader.ReadRecord(&result_view));
    EXPECT_EQ(result_view, records[record_index]);
  }
  // Reached to the end.
  EXPECT_FALSE(reader.ReadRecord(&result_view));
  EXPECT_TRUE(reader.ok());
  // We can still seek back.
  EXPECT_TRUE(reader.SeekRecord(5));
  EXPECT_TRUE(reader.ReadRecord(&result_view));
  EXPECT_EQ(result_view, records[5]);

  ASSERT_TRUE(reader.Close());
}

INSTANTIATE_TEST_SUITE_P(
    ParamTest, ArrayRecordReaderTest,
    testing::Combine(testing::Values(CompressionType::kUncompressed,
                                     CompressionType::kBrotli,
                                     CompressionType::kZstd,
                                     CompressionType::kSnappy),
                     testing::Bool(), testing::Bool(), testing::Bool(),
                     testing::Values(IndexStorageOption::kInMemory,
                                     IndexStorageOption::kOffloaded)));

TEST(ArrayRecordReaderOptionTest, ParserTest) {
  {
    auto option = ArrayRecordReaderBase::Options::FromString("").value();
    EXPECT_EQ(option.max_parallelism(), std::nullopt);
    EXPECT_EQ(option.readahead_buffer_size(),
              ArrayRecordReaderBase::Options::kDefaultReadaheadBufferSize);
    EXPECT_EQ(option.footer_prefetch_bytes(),
              ArrayRecordReaderBase::Options::kDefaultFooterPrefetchBytes);
    EXPECT_EQ(option.tail_prefetch_bytes(),
              ArrayRecordReaderBase::Options::kDefaultFooterPrefetchBytes);
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("max_parallelism:16")
            .value();
    EXPECT_EQ(option.max_parallelism(), 16);
    EXPECT_EQ(option.readahead_buffer_size(),
              ArrayRecordReaderBase::Options::kDefaultReadaheadBufferSize);
  }
  {
    auto option = ArrayRecordReaderBase::Options::FromString(
                      "max_parallelism:16,readahead_buffer_size:16384")
                      .value();
    EXPECT_EQ(option.max_parallelism(), 16);
    EXPECT_EQ(option.readahead_buffer_size(), 16384);
  }
  {
    auto option = ArrayRecordReaderBase::Options::FromString(
                      "max_parallelism:0,readahead_buffer_size:0")
                      .value();
    EXPECT_EQ(option.max_parallelism(), 0);
    EXPECT_EQ(option.readahead_buffer_size(), 0);
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("footer_prefetch_bytes:512K")
            .value();
    EXPECT_EQ(option.footer_prefetch_bytes(), 512 * 1024);
    EXPECT_EQ(option.tail_prefetch_bytes(), 512 * 1024);
  }
  {
    // The first read covers at least the postscript.
    auto option =
        ArrayRecordReaderBase::Options::FromString("footer_prefetch_bytes:1K")
            .value();
    EXPECT_EQ(option.footer_prefetch_bytes(), 1024);
    EXPECT_EQ(option.tail_prefetch_bytes(), 64 * 1024);
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("footer_prefetch_bytes:0")
            .value();
    EXPECT_EQ(option.footer_prefetch_bytes(), 0);
    EXPECT_EQ(option.tail_prefetch_bytes(), 64 * 1024);
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("footer_prefetch_bytes:auto")
            .value();
    EXPECT_EQ(option.footer_prefetch_bytes(),
              ArrayRecordReaderBase::Options::kDefaultFooterPrefetchBytes);
  }
  {
    auto option = ArrayRecordReaderBase::Options::FromString(
                      "index_storage_option:offloaded")
                      .value();
    EXPECT_EQ(option.index_storage_option(), IndexStorageOption::kOffloaded);
    EXPECT_EQ(option.footer_prefetch_bytes(), 0);
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString(
            "index_storage_option:offloaded,footer_prefetch_bytes:auto")
            .value();
    EXPECT_EQ(option.index_storage_option(), IndexStorageOption::kOffloaded);
    EXPECT_EQ(option.footer_prefetch_bytes(), 0);
  }
  {
    auto option = ArrayRecordReaderBase::Options::FromString(
                      "index_storage_option:offloaded,footer_prefetch_bytes:0")
                      .value();
    EXPECT_EQ(option.index_storage_option(), IndexStorageOption::kOffloaded);
    EXPECT_EQ(option.footer_prefetch_bytes(), 0);
  }
  {
    auto status_or_option = ArrayRecordReaderBase::Options::FromString(
        "index_storage_option:offloaded,footer_prefetch_bytes:512K");
    EXPECT_FALSE(status_or_option.ok());
    EXPECT_EQ(status_or_option.status().code(),
              absl::StatusCode::kInvalidArgument);
  }
  {
    auto option = ArrayRecordReaderBase::Options::FromString("").value();
    EXPECT_TRUE(option.verify_checksum());
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("verify_checksum").value();
    EXPECT_TRUE(option.verify_checksum());
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("verify_checksum:true")
            .value();
    EXPECT_TRUE(option.verify_checksum());
  }
  {
    auto option =
        ArrayRecordReaderBase::Options::FromString("verify_checksum:false")
            .value();
    EXPECT_FALSE(option.verify_checksum());
  }
  {
    auto status_or_option =
        ArrayRecordReaderBase::Options::FromString("verify_checksum:invalid");
    EXPECT_FALSE(status_or_option.ok());
    EXPECT_EQ(status_or_option.status().code(),
              absl::StatusCode::kInvalidArgument);
  }
}

// Rewrites the footer with the given group size in each chunk offset record
// and the given number of chunks in the metadata.
std::string CorruptFooter(
    absl::string_view valid_encoded, std::optional<int> new_group_size,
    std::optional<uint64_t> new_num_chunks = std::nullopt) {
  std::string corrupted_encoded;
  riegeli::StringReader<> string_reader(valid_encoded);
  riegeli::StringWriter<> string_writer(&corrupted_encoded);
  riegeli::DefaultChunkReader<> chunk_reader(&string_reader);
  riegeli::DefaultChunkWriter<> chunk_writer(&string_writer);

  bool past_footer = false;
  riegeli::Chunk chunk;
  while (chunk_reader.ReadChunk(chunk)) {
    if (past_footer) {
      chunk_writer.WriteChunk(chunk);
      continue;
    }

    riegeli::ChunkDecoder decoder;
    if (!decoder.Decode(chunk)) {
      chunk_writer.WriteChunk(chunk);
      continue;
    }

    decoder.SetIndex(0);
    absl::string_view first_record;
    if (!decoder.ReadRecord(first_record)) {
      chunk_writer.WriteChunk(chunk);
      continue;
    }

    RiegeliFooterMetadata metadata;
    if (metadata.ParsePartialFromString(first_record) &&
        metadata.has_array_record_metadata()) {
      riegeli::SimpleEncoder footer_encoder(
          riegeli::CompressorOptions().set_uncompressed());
      if (new_num_chunks.has_value()) {
        metadata.mutable_array_record_metadata()->set_num_chunks(
            *new_num_chunks);
        footer_encoder.AddRecord(metadata.SerializeAsString());
      } else {
        footer_encoder.AddRecord(first_record);
      }

      absl::string_view footer_record;
      while (decoder.ReadRecord(footer_record)) {
        ArrayRecordFooter footer;
        if (new_group_size.has_value() &&
            footer.ParsePartialFromString(footer_record) &&
            footer.has_chunk_offset()) {
          footer.set_num_records(*new_group_size);
          footer_encoder.AddRecord(footer.SerializeAsString());
        } else {
          footer_encoder.AddRecord(footer_record);
        }
      }
      riegeli::Chunk corrupted_chunk;
      riegeli::ChunkType chunk_type;
      uint64_t num_records;
      uint64_t decoded_data_size;
      riegeli::ChainWriter<> chain_writer(&corrupted_chunk.data);
      footer_encoder.EncodeAndClose(chain_writer, chunk_type, num_records,
                                    decoded_data_size);
      chain_writer.Close();
      corrupted_chunk.header = riegeli::ChunkHeader(
          corrupted_chunk.data, chunk_type, num_records, decoded_data_size);
      chunk_writer.WriteChunk(corrupted_chunk);
      past_footer = true;
    } else {
      chunk_writer.WriteChunk(chunk);
    }
  }
  chunk_writer.Close();
  string_writer.Close();

  if (corrupted_encoded.size() < 64 * 1024) {
    corrupted_encoded.resize(64 * 1024, '\0');
  }
  return corrupted_encoded;
}

TEST(ArrayRecordReaderTest, GroupSizeZero) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(10).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord("test"));
  }
  ASSERT_TRUE(writer.Close());

  std::string corrupted = CorruptFooter(encoded, 0);

  auto reader_opt = ArrayRecordReaderBase::Options();
  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(corrupted), reader_opt, nullptr);
  EXPECT_FALSE(reader.status().ok()) << reader.status().message();
  EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument)
      << reader.status().message();
}

TEST(ArrayRecordReaderTest, NonZeroRecordsWithZeroChunksFailsInitialize) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  ASSERT_TRUE(writer.WriteRecord("test"));
  ASSERT_TRUE(writer.Close());

  // Malformed footer declaring num_records=1 but num_chunks=0 (leaving
  // record_group_size=0) must fail during Initialize() instead of dividing by
  // zero on subsequent indexed reads.
  std::string corrupted =
      CorruptFooter(encoded, /*new_group_size=*/0, /*new_num_chunks=*/0);
  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(corrupted),
      ArrayRecordReaderBase::Options(), nullptr);
  EXPECT_FALSE(reader.ok());
  EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument)
      << reader.status().message();
}

TEST(ArrayRecordReaderTest, EmptyFileIndexedReadsReturnOutOfRange) {
  std::string encoded;
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded),
      ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed(),
      nullptr);
  ASSERT_TRUE(writer.Close());

  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(encoded),
      ArrayRecordReaderBase::Options(), nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  EXPECT_EQ(reader.NumRecords(), 0);
  EXPECT_EQ(reader.RecordGroupSize(), 0);

  std::string str_rec;
  EXPECT_EQ(reader.ReadRecordWithIndex(0, str_rec).code(),
            absl::StatusCode::kOutOfRange);
  absl::Cord cord_rec;
  EXPECT_EQ(reader.ReadRecordWithIndex(0, cord_rec).code(),
            absl::StatusCode::kOutOfRange);
  EXPECT_EQ(
      reader
          .ReadRecordWithIndex(0,
                               [](size_t) -> absl::StatusOr<char*> {
                                 return nullptr;
                               })
          .code(),
      absl::StatusCode::kOutOfRange);
  std::vector<uint64_t> indices = {0, 1};
  EXPECT_EQ(
      reader
          .ParallelReadRecordsWithIndices(
              indices,
              [](uint64_t, size_t) -> absl::StatusOr<char*> { return nullptr; })
          .code(),
      absl::StatusCode::kOutOfRange);
  absl::string_view seq_rec;
  EXPECT_FALSE(reader.ReadRecord(&seq_rec));
  EXPECT_TRUE(reader.ok());
  ASSERT_TRUE(reader.Close());
}

TEST(ArrayRecordReaderTest, CraftedMultiRecordChunkHeaderInGroupSizeOneFails) {
  std::string encoded;
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded),
        ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed(),
        nullptr);
    ASSERT_TRUE(writer.WriteRecord("hello"));
    ASSERT_TRUE(writer.Close());
  }
  uint64_t chunk0_offset = 0;
  {
    auto probe = ArrayRecordReader(
        riegeli::Maker<riegeli::StringReader>(encoded),
        ArrayRecordReaderBase::Options().set_readahead_buffer_size(0), nullptr);
    ASSERT_TRUE(probe.ok()) << probe.status();
    chunk0_offset = probe.ChunkStartOffset(0);
    ASSERT_TRUE(probe.Close());
  }
  // Locate data chunk 0's header (skipping a 24-byte block header if aligned to
  // a 64 KiB boundary) and rewrite its `num_records` to a huge untrusted value
  // with a valid header hash.
  constexpr uint64_t kBlockSize = 64 * 1024;
  constexpr uint64_t kBlockHeaderSize = 24;
  const uint64_t header_pos =
      chunk0_offset + (chunk0_offset % kBlockSize == 0 ? kBlockHeaderSize : 0);
  riegeli::ChunkHeader orig_header;
  ASSERT_GE(encoded.size(), header_pos + orig_header.size());
  std::memcpy(orig_header.bytes(), encoded.data() + header_pos,
              orig_header.size());
  ASSERT_EQ(orig_header.computed_header_hash(),
            orig_header.stored_header_hash());
  ASSERT_EQ(orig_header.num_records(), 1u);

  riegeli::Chunk crafted_chunk;
  {
    riegeli::ChainWriter<> chain_writer(&crafted_chunk.data);
    ASSERT_TRUE(chain_writer.Write(
        absl::string_view(encoded.data() + header_pos + orig_header.size(),
                          orig_header.data_size())));
    ASSERT_TRUE(chain_writer.Close());
  }
  riegeli::ChunkHeader crafted_header(
      crafted_chunk.data, orig_header.chunk_type(),
      /*num_records=*/uint64_t{1} << 40, orig_header.decoded_data_size());
  std::memcpy(encoded.data() + header_pos, crafted_header.bytes(),
              crafted_header.size());

  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(encoded),
      ArrayRecordReaderBase::Options().set_readahead_buffer_size(0), nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();

  std::string str_rec;
  absl::Status s1 = reader.ReadRecordWithIndex(0, str_rec);
  EXPECT_EQ(s1.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(s1.message(), HasSubstr("num_records == 1"));

  absl::Cord cord_rec;
  absl::Status s2 = reader.ReadRecordWithIndex(0, cord_rec);
  EXPECT_EQ(s2.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(s2.message(), HasSubstr("num_records == 1"));

  absl::Status s3 = reader.ReadRecordWithIndex(
      0, [](size_t) -> absl::StatusOr<char*> {
        return absl::InternalError("alloc_dest should not be called");
      });
  EXPECT_EQ(s3.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(s3.message(), HasSubstr("num_records == 1"));
  ASSERT_TRUE(reader.Close());
}

TEST(ArrayRecordReaderTest, VerifyChecksumOptionAcrossAllReadMethods) {
  // Use records that span a 64 KiB block boundary as well as small records so
  // both single-block and multi-block chunks are covered.
  const std::string kMarker = "CHECKSUM_PAYLOAD_MARKER_";
  std::vector<std::string> records = {
      kMarker + "0_" + std::string(70000, 'A'),
      kMarker + "1_short",
      kMarker + "2_" + std::string(1000, 'B'),
  };

  for (uint32_t group_size : {1u, 2u}) {
    SCOPED_TRACE(absl::StrCat("group_size=", group_size));
    std::string encoded;
    {
      auto writer = ArrayRecordWriter(
          riegeli::Maker<riegeli::StringWriter>(&encoded),
          ArrayRecordWriterBase::Options()
              .set_group_size(group_size)
              .set_uncompressed(),
          nullptr);
      for (const std::string& rec : records) {
        ASSERT_TRUE(writer.WriteRecord(rec));
      }
      ASSERT_TRUE(writer.Close());
    }

    // Corrupt a payload byte in record 0 without modifying chunk headers.
    std::string corrupted = encoded;
    size_t marker_pos = corrupted.find(kMarker + "0_");
    ASSERT_NE(marker_pos, std::string::npos);
    corrupted[marker_pos] ^= 0x01;
    std::vector<std::string> expected_corrupted = records;
    expected_corrupted[0][0] ^= 0x01;

    // Default (`verify_checksum:true`) must reject corrupted payload across all
    // read methods (and across both BufferedReader/StringReader and
    // PullableReader/Cord paths).
    {
      auto reader = ArrayRecordReader(
          riegeli::Maker<riegeli::StringReader>(corrupted),
          ArrayRecordReaderBase::Options()
              .set_readahead_buffer_size(0)
              .set_max_parallelism(0),
          nullptr);
      ASSERT_TRUE(reader.ok()) << reader.status();
      std::string out;
      EXPECT_EQ(reader.ReadRecordWithIndex(0, out).code(),
                absl::StatusCode::kInvalidArgument);
      absl::Cord cord_out;
      EXPECT_EQ(reader.ReadRecordWithIndex(0, cord_out).code(),
                absl::StatusCode::kInvalidArgument);
      EXPECT_EQ(
          reader
              .ReadRecordWithIndex(0,
                                   [&](size_t sz) -> absl::StatusOr<char*> {
                                     out.resize(sz);
                                     return out.data();
                                   })
              .code(),
          absl::StatusCode::kInvalidArgument);
      std::vector<uint64_t> indices = {0, 1};
      EXPECT_EQ(
          reader
              .ParallelReadRecordsWithIndices(
                  indices, [](uint64_t, absl::string_view) {
                    return absl::OkStatus();
                  })
              .code(),
          absl::StatusCode::kInvalidArgument);
      EXPECT_EQ(
          reader
              .ParallelReadRecordsWithIndices(
                  indices,
                  [&](uint64_t, size_t sz) -> absl::StatusOr<char*> {
                    out.resize(sz);
                    return out.data();
                  })
              .code(),
          absl::StatusCode::kInvalidArgument);
      EXPECT_EQ(reader
                    .ParallelReadRecords([](uint64_t, absl::string_view) {
                      return absl::OkStatus();
                    })
                    .code(),
                absl::StatusCode::kInvalidArgument);
      EXPECT_EQ(
          reader
              .ParallelReadRecordsInRange(
                  0, 2,
                  [](uint64_t, absl::string_view) { return absl::OkStatus(); })
              .code(),
          absl::StatusCode::kInvalidArgument);
      absl::string_view seq_view;
      EXPECT_FALSE(reader.ReadRecord(&seq_view));
      EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument);
    }

    // `verify_checksum:false` skips payload data-hash verification across all
    // read methods, returning the modified payload bytes.
    for (bool parallel_readahead : {false, true}) {
      auto opts = ArrayRecordReaderBase::Options().set_verify_checksum(false);
      if (!parallel_readahead) {
        opts.set_readahead_buffer_size(0).set_max_parallelism(0);
      } else {
        opts.set_readahead_buffer_size(256 * 1024).set_max_parallelism(2);
      }
      auto reader = ArrayRecordReader(
          riegeli::Maker<riegeli::StringReader>(corrupted), opts,
          parallel_readahead ? ArrayRecordGlobalPool() : nullptr);
      ASSERT_TRUE(reader.ok()) << reader.status();

      std::string out;
      ASSERT_TRUE(reader.ReadRecordWithIndex(0, out).ok())
          << reader.ReadRecordWithIndex(0, out);
      EXPECT_EQ(out, expected_corrupted[0]);

      absl::Cord cord_out;
      ASSERT_TRUE(reader.ReadRecordWithIndex(0, cord_out).ok());
      EXPECT_EQ(cord_out, expected_corrupted[0]);

      std::string alloc_out;
      ASSERT_TRUE(reader
                      .ReadRecordWithIndex(
                          0,
                          [&](size_t sz) -> absl::StatusOr<char*> {
                            alloc_out.resize(sz);
                            return alloc_out.data();
                          })
                      .ok());
      EXPECT_EQ(alloc_out, expected_corrupted[0]);

      std::vector<uint64_t> indices = {2, 0, 1};
      std::vector<std::string> cb_got(indices.size());
      ASSERT_TRUE(
          reader
              .ParallelReadRecordsWithIndices(
                  indices,
                  [&](uint64_t pos, absl::string_view data) {
                    cb_got[pos] = std::string(data);
                    return absl::OkStatus();
                  })
              .ok());
      for (size_t i = 0; i < indices.size(); ++i) {
        EXPECT_EQ(cb_got[i], expected_corrupted[indices[i]]);
      }

      std::vector<std::string> direct_got(indices.size());
      ASSERT_TRUE(
          reader
              .ParallelReadRecordsWithIndices(
                  indices,
                  [&](uint64_t pos, size_t sz) -> absl::StatusOr<char*> {
                    direct_got[pos].resize(sz);
                    return direct_got[pos].data();
                  })
              .ok());
      for (size_t i = 0; i < indices.size(); ++i) {
        EXPECT_EQ(direct_got[i], expected_corrupted[indices[i]]);
      }

      std::vector<std::string> all_got(records.size());
      ASSERT_TRUE(
          reader
              .ParallelReadRecords([&](uint64_t idx, absl::string_view data) {
                all_got[idx] = std::string(data);
                return absl::OkStatus();
              })
              .ok());
      EXPECT_EQ(all_got, expected_corrupted);

      std::vector<std::string> range_got(2);
      ASSERT_TRUE(
          reader
              .ParallelReadRecordsInRange(
                  0, 2,
                  [&](uint64_t idx, absl::string_view data) {
                    range_got[idx] = std::string(data);
                    return absl::OkStatus();
                  })
              .ok());
      EXPECT_EQ(range_got[0], expected_corrupted[0]);
      EXPECT_EQ(range_got[1], expected_corrupted[1]);

      for (size_t i = 0; i < records.size(); ++i) {
        absl::string_view seq_view;
        ASSERT_TRUE(reader.ReadRecord(&seq_view)) << reader.status();
        EXPECT_EQ(seq_view, expected_corrupted[i]);
      }
      ASSERT_TRUE(reader.Close());
    }
  }
}

TEST(ArrayRecordReaderTest, OutOfBoundsChunkIdx) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(10).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord("test"));
  }
  ASSERT_TRUE(writer.Close());

  // Valid file has 1 chunk. group_size in footer is 5.
  // We corrupt it to group_size = 1.
  // The metadata says num_records = 5, num_chunks = 1.
  // Reader will think record_group_size = 1.
  // So chunk_idx = record_idx / 1.
  // If we read index 4: chunk_idx = 4.
  // But the file has only num_chunks = 1 chunk.
  // 4 >= 1, triggering OutOfRangeError!
  std::string corrupted = CorruptFooter(encoded, 1);

  auto reader_opt = ArrayRecordReaderBase::Options();
  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(corrupted), reader_opt, nullptr);
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();

  std::vector<uint64_t> indices = {4};
  auto status = reader.ParallelReadRecordsWithIndices(
      indices, [&](uint64_t, absl::string_view) -> absl::Status {
        return absl::OkStatus();
      });

  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kOutOfRange);
}

// Rewrites the postscript in the last block of `valid_encoded`. Keeps the
// original footer offset if `new_footer_offset` is not set.
std::string RewritePostscript(absl::string_view valid_encoded,
                              std::optional<uint64_t> new_footer_offset) {
  constexpr uint64_t kBlockSize = 64 * 1024;
  const uint64_t postscript_offset = valid_encoded.size() - kBlockSize;
  riegeli::StringReader<> string_reader(valid_encoded);
  riegeli::DefaultChunkReader<> chunk_reader(&string_reader);
  riegeli::Chunk chunk;
  riegeli::ChunkDecoder decoder;
  RiegeliPostscript postscript;
  if (!chunk_reader.Seek(postscript_offset) || !chunk_reader.ReadChunk(chunk) ||
      !decoder.Decode(chunk) || !decoder.ReadRecord(postscript)) {
    ADD_FAILURE() << "Failed to read the postscript";
    return "";
  }
  if (new_footer_offset.has_value()) {
    postscript.set_footer_offset(*new_footer_offset);
  }

  riegeli::SimpleEncoder encoder(
      riegeli::CompressorOptions().set_uncompressed());
  encoder.AddRecord(postscript.SerializeAsString());
  riegeli::Chunk new_chunk;
  riegeli::ChunkType chunk_type;
  uint64_t num_records;
  uint64_t decoded_data_size;
  riegeli::ChainWriter<> chain_writer(&new_chunk.data);
  encoder.EncodeAndClose(chain_writer, chunk_type, num_records,
                         decoded_data_size);
  chain_writer.Close();
  new_chunk.header = riegeli::ChunkHeader(new_chunk.data, chunk_type,
                                          num_records, decoded_data_size);

  std::string rewritten(valid_encoded.substr(0, postscript_offset));
  riegeli::StringWriter<> string_writer(
      &rewritten, riegeli::StringWriterBase::Options().set_append(true));
  riegeli::DefaultChunkWriter<> chunk_writer(&string_writer);
  EXPECT_TRUE(chunk_writer.WriteChunk(new_chunk));
  EXPECT_TRUE(chunk_writer.WritePadding(kBlockSize));
  EXPECT_TRUE(chunk_writer.Close());
  EXPECT_TRUE(string_writer.Close());
  EXPECT_EQ(rewritten.size(), valid_encoded.size());
  return rewritten;
}

TEST(ArrayRecordReaderTest, FooterOffsetMustPrecedePostscript) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord(absl::StrCat("record_", i)));
  }
  ASSERT_TRUE(writer.Close());
  const uint64_t postscript_offset = encoded.size() - 64 * 1024;

  // Rewriting the postscript without changes keeps the file readable.
  {
    std::string rewritten = RewritePostscript(encoded, std::nullopt);
    auto reader =
        ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(rewritten),
                          ArrayRecordReaderBase::Options(), nullptr);
    ASSERT_TRUE(reader.ok()) << reader.status();
    EXPECT_EQ(reader.NumRecords(), 5);
    absl::string_view record;
    ASSERT_TRUE(reader.ReadRecord(&record));
    EXPECT_EQ(record, "record_0");
  }

  for (uint64_t footer_offset : {postscript_offset, postscript_offset + 1,
                                 static_cast<uint64_t>(encoded.size()) + 1}) {
    SCOPED_TRACE(absl::StrCat("footer_offset=", footer_offset));
    std::string corrupted = RewritePostscript(encoded, footer_offset);
    auto reader =
        ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(corrupted),
                          ArrayRecordReaderBase::Options(), nullptr);
    EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(reader.status().message(), HasSubstr("Invalid postscript"));
  }
}

TEST(ArrayRecordReaderTest, RecordsPastTheLastChunkAreOutOfRange) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(10).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord("test"));
  }
  ASSERT_TRUE(writer.Close());
  // 5 records in 1 chunk, but with a group size of 1 records 1 to 4 are past
  // the last chunk.
  std::string corrupted = CorruptFooter(encoded, 1);

  for (const IndexStorageOption index_storage_option :
       {IndexStorageOption::kInMemory, IndexStorageOption::kOffloaded}) {
    for (ARThreadPool* pool :
         {static_cast<ARThreadPool*>(nullptr), ArrayRecordGlobalPool()}) {
      // Record 1 is in the chunk after the last one, and record 4 further on.
      for (const uint64_t record_idx : {uint64_t{1}, uint64_t{4}}) {
        SCOPED_TRACE(absl::StrCat(
            "index_storage_option: ", static_cast<int>(index_storage_option),
            ", pool: ", pool != nullptr, ", record_idx: ", record_idx));
        auto reader = ArrayRecordReader(
            riegeli::Maker<riegeli::StringReader>(corrupted),
            ArrayRecordReaderBase::Options().set_index_storage_option(
                index_storage_option),
            pool);
        ASSERT_TRUE(reader.status().ok()) << reader.status().message();
        EXPECT_EQ(
            reader
                .ParallelReadRecordsInRange(0, 5,
                                            [](uint64_t, absl::string_view) {
                                              return absl::OkStatus();
                                            })
                .code(),
            absl::StatusCode::kOutOfRange);
        ASSERT_TRUE(reader.SeekRecord(record_idx));
        absl::string_view record;
        EXPECT_FALSE(reader.ReadRecord(&record));
        EXPECT_EQ(reader.status().code(), absl::StatusCode::kOutOfRange);
      }
    }
  }
}

TEST(ArrayRecordReaderTest, MissingChunkOffsetsFailInitialize) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord("test"));
  }
  ASSERT_TRUE(writer.Close());
  // The footer has offsets of 3 chunks, but the metadata says 4.
  std::string corrupted =
      CorruptFooter(encoded, std::nullopt, /*new_num_chunks=*/4);

  for (const IndexStorageOption index_storage_option :
       {IndexStorageOption::kInMemory, IndexStorageOption::kOffloaded}) {
    SCOPED_TRACE(absl::StrCat("index_storage_option: ",
                              static_cast<int>(index_storage_option)));
    auto reader = ArrayRecordReader(
        riegeli::Maker<riegeli::StringReader>(corrupted),
        ArrayRecordReaderBase::Options().set_index_storage_option(
            index_storage_option),
        nullptr);
    EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument)
        << reader.status().message();
  }
}

TEST(ArrayRecordReaderTest, ReadRecordsWithUnsortedAndDuplicateIndices) {
  constexpr uint64_t kGroupSize = 3;
  // Chunks hold records 0-2, 3-5, 6-8, 9-11, 12-14 and 15.
  constexpr int kNumRecords = 16;
  std::string encoded;
  auto writer_options = ArrayRecordWriterBase::Options()
                            .set_group_size(kGroupSize)
                            .set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  std::vector<std::string> records;
  for (int i = 0; i < kNumRecords; ++i) {
    records.push_back(absl::StrCat("record-", i));
    ASSERT_TRUE(writer.WriteRecord(records.back()));
  }
  ASSERT_TRUE(writer.Close());

  // Unsorted, with duplicates, and several records from the same chunk.
  // Chunks 0 and 2 are skipped, so a position among the requested chunks
  // differs from the chunk index.
  const std::vector<uint64_t> indices = {13, 3, 15, 5, 13, 4, 3, 10};
  for (ARThreadPool* pool :
       {static_cast<ARThreadPool*>(nullptr), ArrayRecordGlobalPool()}) {
    // 0: every chunk is read on its own. 1 MiB: all chunks share one buffer.
    for (uint64_t readahead_buffer_size : {uint64_t{0}, uint64_t{1} << 20}) {
      SCOPED_TRACE(absl::StrCat("pool: ", pool != nullptr,
                                ", readahead: ", readahead_buffer_size));
      auto reader_options =
          ArrayRecordReaderBase::Options()
              .set_readahead_buffer_size(readahead_buffer_size)
              .set_max_parallelism(0);
      auto reader = ArrayRecordReader(
          riegeli::Maker<riegeli::StringReader>(encoded), reader_options, pool);
      ASSERT_TRUE(reader.status().ok()) << reader.status().message();

      // A chunk is decoded by a single thread, so per-chunk state needs no
      // lock.
      std::vector<std::vector<uint64_t>> calls_per_chunk(6);
      std::vector<int> num_calls(indices.size(), 0);
      ASSERT_TRUE(reader
                      .ParallelReadRecordsWithIndices(
                          indices,
                          [&](uint64_t indices_idx,
                              absl::string_view record) -> absl::Status {
                            EXPECT_EQ(record, records[indices[indices_idx]]);
                            ++num_calls[indices_idx];
                            calls_per_chunk[indices[indices_idx] / kGroupSize]
                                .push_back(indices_idx);
                            return absl::OkStatus();
                          })
                      .ok());
      EXPECT_THAT(num_calls, Each(Eq(1)));
      // Records of one chunk are delivered in the order they were requested.
      EXPECT_THAT(calls_per_chunk[0], IsEmpty());
      EXPECT_THAT(calls_per_chunk[1], ElementsAre(1, 3, 5, 6));
      EXPECT_THAT(calls_per_chunk[2], IsEmpty());
      EXPECT_THAT(calls_per_chunk[3], ElementsAre(7));
      EXPECT_THAT(calls_per_chunk[4], ElementsAre(0, 4));
      EXPECT_THAT(calls_per_chunk[5], ElementsAre(2));
    }
  }
}

TEST(ArrayRecordReaderTest, ReadRecordsWithEmptyIndices) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(writer.WriteRecord(absl::StrCat("record-", i)));
  }
  ASSERT_TRUE(writer.Close());

  auto reader =
      ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded),
                        ArrayRecordReaderBase::Options(), nullptr);
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();

  const std::vector<uint64_t> no_indices;
  int num_calls = 0;
  EXPECT_TRUE(reader
                  .ParallelReadRecordsWithIndices(
                      no_indices,
                      [&](uint64_t, absl::string_view) -> absl::Status {
                        ++num_calls;
                        return absl::OkStatus();
                      })
                  .ok());
  EXPECT_EQ(num_calls, 0);
}

// Simulates a Reader (such as riegeli::GcsReader opened with ReadLast) that
// starts at `max(0, size - tail_prefetch_size)` with an initially empty buffer
// that is populated on Pull().
class TailPrefetchTestReader : public riegeli::Reader {
 public:
  TailPrefetchTestReader(absl::string_view data, size_t tail_prefetch_size,
                         int* pull_count, int* new_reader_count,
                         int* seek_count = nullptr, int* sync_count = nullptr)
      : data_(data),
        initial_pos_(data.size() > tail_prefetch_size
                         ? data.size() - tail_prefetch_size
                         : 0),
        pull_count_(pull_count),
        new_reader_count_(new_reader_count),
        seek_count_(seek_count),
        sync_count_(sync_count) {
    set_limit_pos(initial_pos_);
  }

  bool SupportsRandomAccess() override { return true; }
  bool SupportsNewReader() override { return true; }

 protected:
  void Done() override {
    // Ensure available() == 0 on Close() so BufferedReader::Done() does not
    // issue a spurious SeekBehindBuffer() RPC.
    EXPECT_EQ(available(), 0);
    riegeli::Reader::Done();
  }

  bool PullSlow(size_t min_length, size_t recommended_length) override {
    if (pull_count_ != nullptr) {
      ++(*pull_count_);
    }
    const size_t remaining = data_.size() - limit_pos();
    if (min_length > remaining) {
      return false;
    }
    set_buffer(data_.data() + limit_pos(), remaining);
    set_limit_pos(data_.size());
    return true;
  }

  bool SeekSlow(riegeli::Position new_pos) override {
    if (seek_count_ != nullptr) {
      ++(*seek_count_);
    }
    if (new_pos > data_.size()) {
      return false;
    }
    set_buffer();
    set_limit_pos(new_pos);
    return true;
  }

  std::optional<riegeli::Position> SizeImpl() override { return data_.size(); }

  // Drops the buffer, like `riegeli::FileReader` releasing its buffer.
  bool SyncImpl(riegeli::SyncType sync_type) override {
    if (sync_count_ != nullptr) {
      ++(*sync_count_);
    }
    const riegeli::Position current_pos = pos();
    set_buffer();
    set_limit_pos(current_pos);
    return true;
  }

  std::unique_ptr<riegeli::Reader> NewReaderImpl(
      riegeli::Position initial_pos) override {
    if (new_reader_count_ != nullptr) {
      ++(*new_reader_count_);
    }
    auto reader = std::make_unique<riegeli::StringReader<>>(data_);
    reader->Seek(initial_pos);
    return reader;
  }

 private:
  absl::string_view data_;
  size_t initial_pos_;
  int* pull_count_;
  int* new_reader_count_;
  int* seek_count_;
  int* sync_count_;
};

TEST(ArrayRecordReaderTest,
     FooterPrefetchReadsPostscriptAndFooterFromMaskedReader) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  std::vector<std::string> test_str{std::string(1 << 20, 'a'), "bbb", "ccc",
                                    "ddd", "eee"};
  for (const auto& s : test_str) {
    EXPECT_TRUE(writer.WriteRecord(s));
  }
  ASSERT_TRUE(writer.Close());
  ASSERT_GT(encoded.size(), 1 << 20);

  int pull_count = 0;
  int new_reader_count = 0;
  int seek_count = 0;
  constexpr size_t kTailPrefetch = 1 << 20;  // 1 MiB
  auto reader = ArrayRecordReader(
      riegeli::Maker<TailPrefetchTestReader>(
          encoded, kTailPrefetch, &pull_count, &new_reader_count, &seek_count),
      ArrayRecordReaderBase::Options(), nullptr);
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  // Both postscript and footer should be read directly from the MaskedReader
  // constructed over the main reader without any SeekSlow() or NewReader()
  // calls on the backing reader during Initialize().
  EXPECT_EQ(seek_count, 0);
  EXPECT_EQ(pull_count, 1);
  EXPECT_EQ(new_reader_count, 0);
  EXPECT_EQ(reader.NumRecords(), test_str.size());
  ASSERT_TRUE(reader.Close());
}

TEST(ArrayRecordReaderTest,
     FooterPrefetchSeeksAndReadsWithoutNewReaderWhenStartingAtZero) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  std::vector<std::string> test_str{std::string(1 << 20, 'a'), "bbb"};
  for (const auto& s : test_str) {
    EXPECT_TRUE(writer.WriteRecord(s));
  }
  ASSERT_TRUE(writer.Close());
  ASSERT_GT(encoded.size(), 1 << 20);

  int pull_count = 0;
  int new_reader_count = 0;
  int seek_count = 0;
  // Start at offset 0 on an input larger than footer_prefetch_bytes (1 MiB).
  auto reader = ArrayRecordReader(
      riegeli::Maker<TailPrefetchTestReader>(
          encoded, encoded.size(), &pull_count, &new_reader_count, &seek_count),
      ArrayRecordReaderBase::Options(), nullptr);
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  // Initialize() seeks the main reader to prefetch_offset and reads both
  // postscript and footer from the MaskedReader without any NewReader() calls.
  EXPECT_EQ(seek_count, 1);
  EXPECT_EQ(pull_count, 1);
  EXPECT_EQ(new_reader_count, 0);
  EXPECT_EQ(reader.NumRecords(), test_str.size());
  ASSERT_TRUE(reader.Close());
}

TEST(ArrayRecordReaderTest,
     FooterPrefetchFallsBackToNewReaderWhenFooterExceedsPrefetch) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  std::vector<std::string> test_str{"aaa", "bbb", "ccc", "ddd", "eee"};
  for (const auto& s : test_str) {
    EXPECT_TRUE(writer.WriteRecord(s));
  }
  ASSERT_TRUE(writer.Close());

  int pull_count = 0;
  int new_reader_count = 0;
  // Only prefetch the 64 KiB postscript block so footer_offset <
  // prefetch_offset.
  constexpr size_t kPostscriptOnlyPrefetch = 1 << 16;  // 64 KiB
  // A smaller footer prefetch still reads the whole postscript first.
  for (const uint64_t footer_prefetch_bytes :
       {uint64_t{1} << 10, uint64_t{kPostscriptOnlyPrefetch}}) {
    SCOPED_TRACE(absl::StrCat("footer_prefetch_bytes=", footer_prefetch_bytes));
    pull_count = 0;
    new_reader_count = 0;
    auto reader_options =
        ArrayRecordReaderBase::Options().set_footer_prefetch_bytes(
            footer_prefetch_bytes);
    auto reader = ArrayRecordReader(
        riegeli::Maker<TailPrefetchTestReader>(encoded, kPostscriptOnlyPrefetch,
                                               &pull_count, &new_reader_count),
        reader_options, nullptr);
    ASSERT_TRUE(reader.status().ok()) << reader.status().message();
    // Postscript is read from prefetched_reader (1 Pull on main reader), while
    // footer falls back to NewReader(footer_offset) (1 NewReader call).
    EXPECT_EQ(pull_count, 1);
    EXPECT_EQ(new_reader_count, 1);
    EXPECT_EQ(reader.NumRecords(), test_str.size());
    ASSERT_TRUE(reader.Close());
  }
}

TEST(ArrayRecordReaderTest, InitializeReleasesTheMainReaderBuffer) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(writer.WriteRecord(absl::StrCat("record_", i)));
  }
  ASSERT_TRUE(writer.Close());

  for (const IndexStorageOption index_storage_option :
       {IndexStorageOption::kInMemory, IndexStorageOption::kOffloaded}) {
    SCOPED_TRACE(absl::StrCat("index_storage_option=",
                              static_cast<int>(index_storage_option)));
    const auto reader_options =
        ArrayRecordReaderBase::Options().set_index_storage_option(
            index_storage_option);
    int pull_count = 0;
    int new_reader_count = 0;
    int sync_count = 0;
    auto reader = ArrayRecordReader(
        riegeli::Maker<TailPrefetchTestReader>(
            encoded, reader_options.tail_prefetch_bytes(), &pull_count,
            &new_reader_count, /*seek_count=*/nullptr, &sync_count),
        reader_options, nullptr);
    ASSERT_TRUE(reader.status().ok()) << reader.status();
    // The prefetched bytes are copied, so the main reader drops its buffer.
    EXPECT_EQ(sync_count, 1);
    absl::string_view record;
    ASSERT_TRUE(reader.ReadRecord(&record)) << reader.status();
    EXPECT_EQ(record, "record_0");
    ASSERT_TRUE(reader.Close());
  }
}

TEST(ArrayRecordReaderTest, OffloadedIndexWithPositiveFooterPrefetchFails) {
  std::string encoded;
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(2).set_uncompressed();
  auto writer = ArrayRecordWriter(
      riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options, nullptr);
  std::vector<std::string> test_str{"aaa", "bbb", "ccc", "ddd", "eee"};
  for (const auto& s : test_str) {
    EXPECT_TRUE(writer.WriteRecord(s));
  }
  ASSERT_TRUE(writer.Close());

  auto reader_options =
      ArrayRecordReaderBase::Options()
          .set_index_storage_option(IndexStorageOption::kOffloaded)
          .set_footer_prefetch_bytes(512 * 1024);
  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(encoded), reader_options, nullptr);
  EXPECT_FALSE(reader.status().ok());
  EXPECT_EQ(reader.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(ArrayRecordReaderTest, FooterPrefetchFailsOnCorruptedChunk) {
  std::string corrupted(1 << 16, 'x');
  int pull_count = 0;
  int new_reader_count = 0;
  constexpr size_t kTailPrefetch = 1 << 20;
  auto reader = ArrayRecordReader(
      riegeli::Maker<TailPrefetchTestReader>(corrupted, kTailPrefetch,
                                             &pull_count, &new_reader_count),
      ArrayRecordReaderBase::Options(), nullptr);
  EXPECT_FALSE(reader.status().ok());
  EXPECT_EQ(pull_count, 1);
  EXPECT_EQ(new_reader_count, 0);
}

TEST(ArrayRecordReaderTest, FooterEndsAtExactBlockBoundaryWithoutPadding) {
  constexpr size_t kBlockSize = 1 << 16;        // 64 KiB
  constexpr size_t kProbeRecordSize = 1 << 15;  // 32 KiB
  auto writer_options =
      ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed();

  std::string probe_encoded;
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&probe_encoded), writer_options,
        nullptr);
    ASSERT_TRUE(writer.WriteRecord(std::string(kProbeRecordSize, 'a')));
    ASSERT_TRUE(writer.Close());
  }

  // Locate the end of the footer chunk (chunk 2: after signature and 1 data
  // chunk) in the probe file to compute the exact record size that makes the
  // footer chunk end on the 64 KiB block boundary without trailing padding.
  riegeli::StringReader<> probe_string_reader(probe_encoded);
  riegeli::DefaultChunkReader<> probe_chunk_reader(&probe_string_reader);
  riegeli::Chunk chunk;
  ASSERT_TRUE(probe_chunk_reader.ReadChunk(chunk));  // Signature chunk
  ASSERT_TRUE(probe_chunk_reader.ReadChunk(chunk));  // Data chunk
  ASSERT_TRUE(probe_chunk_reader.ReadChunk(chunk));  // Footer chunk
  const size_t probe_footer_end = probe_chunk_reader.pos();
  ASSERT_LT(probe_footer_end, kBlockSize);

  const size_t target_record_size =
      kProbeRecordSize + (kBlockSize - probe_footer_end);
  const std::string expected_record(target_record_size, 'b');

  std::string encoded;
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded), writer_options,
        nullptr);
    ASSERT_TRUE(writer.WriteRecord(expected_record));
    ASSERT_TRUE(writer.Close());
  }
  ASSERT_EQ(encoded.size(), 2 * kBlockSize);

  // Verify the footer chunk ends directly at the postscript boundary
  // (encoded.size() - kBlockSize) with zero padding chunks in between.
  riegeli::StringReader<> verify_string_reader(encoded);
  riegeli::DefaultChunkReader<> verify_chunk_reader(&verify_string_reader);
  ASSERT_TRUE(verify_chunk_reader.ReadChunk(chunk));  // Signature chunk
  ASSERT_TRUE(verify_chunk_reader.ReadChunk(chunk));  // Data chunk
  ASSERT_TRUE(verify_chunk_reader.ReadChunk(chunk));  // Footer chunk
  ASSERT_EQ(verify_chunk_reader.pos(), encoded.size() - kBlockSize);

  // 1. Read with footer prefetch enabled (prefetched_reader branch).
  {
    int pull_count = 0;
    int new_reader_count = 0;
    constexpr size_t kTailPrefetch = 1 << 20;
    auto reader = ArrayRecordReader(
        riegeli::Maker<TailPrefetchTestReader>(encoded, kTailPrefetch,
                                               &pull_count, &new_reader_count),
        ArrayRecordReaderBase::Options(), nullptr);
    ASSERT_TRUE(reader.status().ok()) << reader.status().message();
    EXPECT_EQ(pull_count, 1);
    EXPECT_EQ(new_reader_count, 0);
    EXPECT_EQ(reader.NumRecords(), 1);
    absl::string_view record_view;
    ASSERT_TRUE(reader.ReadRecord(&record_view));
    EXPECT_EQ(record_view, expected_record);
    ASSERT_TRUE(reader.Close());
  }

  // 2. Read with footer prefetch disabled (*reader branch).
  {
    auto reader_options =
        ArrayRecordReaderBase::Options().set_footer_prefetch_bytes(0);
    auto reader = ArrayRecordReader(
        riegeli::Maker<riegeli::StringReader>(encoded), reader_options,
        nullptr);
    ASSERT_TRUE(reader.status().ok()) << reader.status().message();
    EXPECT_EQ(reader.NumRecords(), 1);
    absl::string_view record_view;
    ASSERT_TRUE(reader.ReadRecord(&record_view));
    EXPECT_EQ(record_view, expected_record);
    ASSERT_TRUE(reader.Close());
  }
}

// Records the ranges hinted to `NewReader()`, possibly from multiple threads.
class HintLog {
 public:
  using Hint = std::pair<riegeli::Position, size_t>;

  void Record(riegeli::Position pos, size_t length) {
    absl::MutexLock lock(mutex_);
    hints_.emplace_back(pos, length);
  }

  // Returns the ranges recorded since the previous call.
  std::vector<Hint> Take() {
    absl::MutexLock lock(mutex_);
    return std::exchange(hints_, {});
  }

 private:
  absl::Mutex mutex_;
  std::vector<Hint> hints_ ABSL_GUARDED_BY(mutex_);
};

// Reads from a string, and records the ranges hinted to `NewReader()`.
class LengthHintRecordingReader : public riegeli::Reader {
 public:
  LengthHintRecordingReader(absl::string_view data, HintLog* log,
                            riegeli::Position initial_pos = 0)
      : data_(data), log_(log) {
    set_limit_pos(initial_pos);
  }

  bool SupportsRandomAccess() override { return true; }
  bool SupportsNewReader() override { return true; }

 protected:
  bool PullSlow(size_t min_length, size_t recommended_length) override {
    if (limit_pos() == data_.size()) return false;
    set_buffer(data_.data() + pos(), data_.size() - pos());
    set_limit_pos(data_.size());
    return available() >= min_length;
  }

  bool SeekSlow(riegeli::Position new_pos) override {
    set_buffer();
    set_limit_pos(std::min<riegeli::Position>(new_pos, data_.size()));
    return new_pos <= data_.size();
  }

  std::optional<riegeli::Position> SizeImpl() override { return data_.size(); }

  std::unique_ptr<riegeli::Reader> NewReaderImpl(
      riegeli::Position initial_pos) override {
    ADD_FAILURE() << "NewReader(" << initial_pos << ") without a length hint";
    return std::make_unique<LengthHintRecordingReader>(
        data_, log_, std::min<riegeli::Position>(initial_pos, data_.size()));
  }

  std::unique_ptr<riegeli::Reader> NewReaderWithLengthHintImpl(
      riegeli::Position initial_pos, riegeli::Position length_hint) override {
    log_->Record(initial_pos, length_hint);
    // Reading past the hinted range fails, so that a hint which is too short
    // is detected.
    const riegeli::Position start =
        std::min<riegeli::Position>(initial_pos, data_.size());
    const size_t end =
        start + std::min<riegeli::Position>(length_hint, data_.size() - start);
    return std::make_unique<LengthHintRecordingReader>(data_.substr(0, end),
                                                       log_, start);
  }

 private:
  absl::string_view data_;
  HintLog* log_;
};

class ChunkLengthDeclarationTest : public testing::Test {
 protected:
  using Hint = HintLog::Hint;

  void SetUp() override {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded_),
        ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed(),
        nullptr);
    for (int i = 0; i < kNumRecords; ++i) {
      ASSERT_TRUE(writer.WriteRecord(Record(i)));
    }
    ASSERT_TRUE(writer.Close());

    // With a group size of 1, each record is in its own chunk.
    auto reference =
        ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded_),
                          ArrayRecordReaderBase::Options(), nullptr);
    ASSERT_TRUE(reference.ok()) << reference.status();
    for (int i = 0; i < kNumRecords; ++i) {
      chunks_.emplace_back(
          reference.ChunkStartOffset(i),
          reference.ChunkEndOffset(i) - reference.ChunkStartOffset(i));
    }
    footer_offset_ = reference.ChunkEndOffset(kNumRecords - 1);
    ASSERT_TRUE(reference.Close()) << reference.status();

    riegeli::StringReader<> src(encoded_);
    ASSERT_TRUE(src.Seek(footer_offset_)) << src.status();
    riegeli::DefaultChunkReader<> footer_reader(&src);
    riegeli::Chunk footer;
    ASSERT_TRUE(footer_reader.ReadChunk(footer)) << footer_reader.status();
    footer_chunk_ = Hint(footer_offset_, footer_reader.pos() - footer_offset_);
  }

  static std::string Record(uint64_t i) {
    return std::string(1000, static_cast<char>('a' + i % 26));
  }

  // Each chunk group consists of a single chunk.
  static ArrayRecordReaderBase::Options ReaderOptions() {
    return ArrayRecordReaderBase::Options().set_readahead_buffer_size(1);
  }

  auto OpenReader(const ArrayRecordReaderBase::Options& options,
                  ARThreadPool* pool) {
    return ArrayRecordReader(
        riegeli::Maker<LengthHintRecordingReader>(encoded_, &log_), options,
        pool);
  }

  // The range between the footer and the postscript.
  Hint FooterBlocks() const {
    return Hint(footer_offset_, encoded_.size() - kBlockSize - footer_offset_);
  }

  static constexpr int kNumRecords = 10;
  static constexpr size_t kBlockSize = size_t{1} << 16;
  std::string encoded_;
  std::vector<Hint> chunks_;
  riegeli::Position footer_offset_ = 0;
  Hint footer_chunk_;
  HintLog log_;
};

TEST_F(ChunkLengthDeclarationTest, InitializeWithoutFooterPrefetch) {
  auto reader = OpenReader(ReaderOptions().set_footer_prefetch_bytes(0),
                           /*pool=*/nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  // The postscript comes from the first read, and the footer from one more.
  EXPECT_THAT(log_.Take(), testing::ElementsAre(FooterBlocks()));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, InitializeWithFooterPrefetch) {
  // The prefetched tail is read with a single read call, and the postscript
  // and footer are then read from memory.
  auto reader = OpenReader(ReaderOptions(), /*pool=*/nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  EXPECT_THAT(log_.Take(), testing::IsEmpty());
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ParallelReadRecords) {
  auto reader = OpenReader(ReaderOptions(), ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  EXPECT_TRUE(
      reader
          .ParallelReadRecords([&](uint64_t index, absl::string_view record) {
            EXPECT_EQ(record, Record(index));
            return absl::OkStatus();
          })
          .ok());
  EXPECT_THAT(log_.Take(), testing::UnorderedElementsAreArray(chunks_));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ParallelReadRecordsInRange) {
  auto reader = OpenReader(ReaderOptions(), ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  EXPECT_TRUE(reader
                  .ParallelReadRecordsInRange(
                      2, 5,
                      [&](uint64_t index, absl::string_view record) {
                        EXPECT_EQ(record, Record(index));
                        return absl::OkStatus();
                      })
                  .ok());
  EXPECT_THAT(log_.Take(), testing::UnorderedElementsAre(chunks_[2], chunks_[3],
                                                         chunks_[4]));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ParallelReadRecordsWithIndices) {
  auto reader = OpenReader(ReaderOptions(), ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  const std::vector<uint64_t> indices = {7, 1};
  EXPECT_TRUE(reader
                  .ParallelReadRecordsWithIndices(
                      indices,
                      [&](uint64_t indices_index, absl::string_view record) {
                        EXPECT_EQ(record, Record(indices[indices_index]));
                        return absl::OkStatus();
                      })
                  .ok());
  EXPECT_THAT(log_.Take(),
              testing::UnorderedElementsAre(chunks_[1], chunks_[7]));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ReadRecordWithReadahead) {
  auto reader = OpenReader(ReaderOptions(), ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  for (int i = 0; i < kNumRecords; ++i) {
    absl::string_view record;
    ASSERT_TRUE(reader.ReadRecord(&record)) << reader.status();
    EXPECT_EQ(record, Record(i));
  }
  EXPECT_THAT(log_.Take(), testing::UnorderedElementsAreArray(chunks_));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ReadRecordWithoutReadahead) {
  auto reader = OpenReader(ReaderOptions(), /*pool=*/nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  ASSERT_TRUE(reader.SeekRecord(5));
  absl::string_view record;
  ASSERT_TRUE(reader.ReadRecord(&record)) << reader.status();
  EXPECT_EQ(record, Record(5));
  EXPECT_THAT(log_.Take(), testing::ElementsAre(chunks_[5]));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, OffloadedIndexDeclaresFooterChunk) {
  // The footer chunk is followed by padding to the postscript.
  ASSERT_LT(footer_chunk_.first + footer_chunk_.second,
            encoded_.size() - kBlockSize);
  auto reader =
      OpenReader(ReaderOptions()
                     .set_index_storage_option(IndexStorageOption::kOffloaded)
                     .set_footer_prefetch_bytes(0),
                 /*pool=*/nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  // The postscript comes from the first read.
  const std::vector<Hint> initialize_hints = log_.Take();
  ASSERT_GE(initialize_hints.size(), 1u);
  EXPECT_EQ(initialize_hints[0], FooterBlocks());
  for (size_t i = 1; i < initialize_hints.size(); ++i) {
    EXPECT_EQ(initialize_hints[i], footer_chunk_) << "at hint " << i;
  }

  ASSERT_TRUE(reader.SeekRecord(5));
  absl::string_view record;
  ASSERT_TRUE(reader.ReadRecord(&record)) << reader.status();
  EXPECT_EQ(record, Record(5));
  // Looking up the start and the end of the chunk reads the footer twice.
  EXPECT_THAT(log_.Take(),
              testing::ElementsAre(footer_chunk_, footer_chunk_, chunks_[5]));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest,
       InitializeWhenFooterIsNotPrefetchedDeclaresFooterBlocks) {
  // Only the postscript block is prefetched, and the footer is read from the
  // source.
  auto reader =
      OpenReader(ReaderOptions().set_footer_prefetch_bytes(kBlockSize),
                 /*pool=*/nullptr);
  ASSERT_TRUE(reader.ok()) << reader.status();
  EXPECT_THAT(log_.Take(), testing::ElementsAre(FooterBlocks()));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST_F(ChunkLengthDeclarationTest, ChunkGroupsDeclareCombinedRanges) {
  const size_t three_chunks_length =
      chunks_[2].first + chunks_[2].second - chunks_[0].first;
  auto group = [&](size_t first, size_t last) {
    return Hint(
        chunks_[first].first,
        chunks_[last].first + chunks_[last].second - chunks_[first].first);
  };
  auto reader =
      OpenReader(ReaderOptions().set_readahead_buffer_size(three_chunks_length),
                 ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();
  log_.Take();
  EXPECT_TRUE(
      reader
          .ParallelReadRecords([&](uint64_t index, absl::string_view record) {
            EXPECT_EQ(record, Record(index));
            return absl::OkStatus();
          })
          .ok());
  EXPECT_THAT(log_.Take(),
              testing::UnorderedElementsAre(group(0, 2), group(3, 5),
                                            group(6, 8), group(9, 9)));
  EXPECT_TRUE(reader.Close()) << reader.status();
}

TEST(ChunkLengthDeclarationLargeTest,
     ParallelReadRecordsWithIndicesGroupsNearbyChunks) {
  // Each record is in its own chunk of about 75 KiB, so chunk 30 starts about
  // 2.2 MiB into the file.
  constexpr int kNumRecords = 40;
  auto record = [](uint64_t i) {
    return std::string(75 << 10, static_cast<char>('a' + i % 26));
  };
  std::string encoded;
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded),
        ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed(),
        nullptr);
    for (int i = 0; i < kNumRecords; ++i) {
      ASSERT_TRUE(writer.WriteRecord(record(i)));
    }
    ASSERT_TRUE(writer.Close());
  }
  using Hint = HintLog::Hint;
  std::vector<Hint> chunks;
  {
    auto reference =
        ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded),
                          ArrayRecordReaderBase::Options(), nullptr);
    ASSERT_TRUE(reference.ok()) << reference.status();
    for (int i = 0; i < kNumRecords; ++i) {
      chunks.emplace_back(
          reference.ChunkStartOffset(i),
          reference.ChunkEndOffset(i) - reference.ChunkStartOffset(i));
    }
    ASSERT_TRUE(reference.Close()) << reference.status();
  }
  // The range from the start of chunk `first` to the end of chunk `last`.
  auto span = [&](size_t first, size_t last) {
    return Hint(chunks[first].first,
                chunks[last].first + chunks[last].second - chunks[first].first);
  };
  // The unrequested bytes between chunks `first` and `last`.
  auto gap = [&](size_t first, size_t last) {
    return chunks[last].first - (chunks[first].first + chunks[first].second);
  };
  // Reads `indices` and returns the ranges read for them.
  auto reads = [&](const std::vector<uint64_t>& indices,
                   uint64_t readahead_buffer_size, ARThreadPool* pool) {
    HintLog log;
    auto reader = ArrayRecordReader(
        riegeli::Maker<LengthHintRecordingReader>(encoded, &log),
        ArrayRecordReaderBase::Options().set_readahead_buffer_size(
            readahead_buffer_size),
        pool);
    EXPECT_TRUE(reader.ok()) << reader.status();
    log.Take();
    EXPECT_TRUE(reader
                    .ParallelReadRecordsWithIndices(
                        indices,
                        [&](uint64_t indices_index, absl::string_view data) {
                          EXPECT_EQ(data, record(indices[indices_index]));
                          return absl::OkStatus();
                        })
                    .ok());
    std::vector<Hint> hints = log.Take();
    EXPECT_TRUE(reader.Close()) << reader.status();
    return hints;
  };

  const uint64_t two_chunks =
      std::max(span(30, 31).second, span(31, 32).second);
  constexpr uint64_t kOneMiB = uint64_t{1} << 20;
  ASSERT_LE(gap(0, 10), kOneMiB);
  ASSERT_GT(gap(0, 20), kOneMiB);
  for (ARThreadPool* pool :
       {static_cast<ARThreadPool*>(nullptr), ArrayRecordGlobalPool()}) {
    SCOPED_TRACE(absl::StrCat("pool: ", pool != nullptr));
    // Without readahead, each chunk is read on its own.
    EXPECT_THAT(reads({31, 30}, 0, pool),
                testing::UnorderedElementsAre(chunks[30], chunks[31]));
    // A buffer spans at most the readahead, like the chunk groups built in
    // Initialize(), anywhere in the file.
    EXPECT_THAT(reads({31, 30}, span(30, 31).second, pool),
                testing::ElementsAre(span(30, 31)));
    EXPECT_THAT(reads({31, 30}, span(30, 31).second - 1, pool),
                testing::UnorderedElementsAre(chunks[30], chunks[31]));
    // The span is measured from the start of the open buffer.
    EXPECT_THAT(reads({30, 31, 32}, two_chunks, pool),
                testing::UnorderedElementsAre(span(30, 31), chunks[32]));
    EXPECT_THAT(reads({5, 30, 31}, kOneMiB, pool),
                testing::UnorderedElementsAre(chunks[5], span(30, 31)));
    // Requested chunks share a read only if at most 1 MiB of unrequested
    // chunks separate them, even if a larger readahead would fit both.
    EXPECT_THAT(reads({10, 0}, 4 * kOneMiB, pool),
                testing::ElementsAre(span(0, 10)));
    EXPECT_THAT(reads({20, 0}, 4 * kOneMiB, pool),
                testing::UnorderedElementsAre(chunks[0], chunks[20]));
  }
}

TEST(ChunkLengthDeclarationLargeTest, ChunksSpanningBlockBoundaries) {
  std::string encoded;
  const std::string large_record(100000, 'x');
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded),
        ArrayRecordWriterBase::Options().set_group_size(1).set_uncompressed(),
        nullptr);
    for (int i = 0; i < 3; ++i) ASSERT_TRUE(writer.WriteRecord(large_record));
    ASSERT_TRUE(writer.Close());
  }
  // Each record is in its own chunk, which is longer than a block and thus
  // includes block headers.
  using Hint = HintLog::Hint;
  std::vector<Hint> chunks;
  Hint footer_chunk;
  {
    auto reference =
        ArrayRecordReader(riegeli::Maker<riegeli::StringReader>(encoded),
                          ArrayRecordReaderBase::Options(), nullptr);
    ASSERT_TRUE(reference.ok()) << reference.status();
    for (int i = 0; i < 3; ++i) {
      chunks.emplace_back(
          reference.ChunkStartOffset(i),
          reference.ChunkEndOffset(i) - reference.ChunkStartOffset(i));
      EXPECT_GT(chunks.back().second, size_t{1} << 16);
    }
    const riegeli::Position footer_offset = reference.ChunkEndOffset(2);
    ASSERT_TRUE(reference.Close()) << reference.status();

    riegeli::StringReader<> src(encoded);
    ASSERT_TRUE(src.Seek(footer_offset)) << src.status();
    riegeli::DefaultChunkReader<> footer_reader(&src);
    riegeli::Chunk footer;
    ASSERT_TRUE(footer_reader.ReadChunk(footer)) << footer_reader.status();
    footer_chunk = Hint(footer_offset, footer_reader.pos() - footer_offset);
  }
  for (const IndexStorageOption index_storage_option :
       {IndexStorageOption::kInMemory, IndexStorageOption::kOffloaded}) {
    HintLog log;
    auto reader = ArrayRecordReader(
        riegeli::Maker<LengthHintRecordingReader>(encoded, &log),
        ArrayRecordReaderBase::Options()
            .set_readahead_buffer_size(1)
            .set_index_storage_option(index_storage_option)
            .set_footer_prefetch_bytes(0),
        /*pool=*/nullptr);
    ASSERT_TRUE(reader.ok()) << reader.status();
    log.Take();
    for (uint64_t i : {1, 0, 2}) {
      ASSERT_TRUE(reader.SeekRecord(i));
      absl::string_view record;
      ASSERT_TRUE(reader.ReadRecord(&record)) << reader.status();
      EXPECT_EQ(record, large_record);
    }
    if (index_storage_option == IndexStorageOption::kInMemory) {
      EXPECT_THAT(log.Take(),
                  testing::ElementsAre(chunks[1], chunks[0], chunks[2]));
    } else {
      // Looking up the start and the end of a chunk reads the footer twice,
      // except that the end of the last chunk is the footer offset.
      EXPECT_THAT(log.Take(),
                  testing::ElementsAre(footer_chunk, footer_chunk, chunks[1],
                                       footer_chunk, footer_chunk, chunks[0],
                                       footer_chunk, chunks[2]));
    }
    EXPECT_TRUE(reader.Close()) << reader.status();
  }
}

TEST(ArrayRecordReaderTest, ReadRecordWithIndexConcurrent) {
  std::mt19937 bitgen(7);
  constexpr size_t kNumRecords = 32;
  std::vector<std::string> records(kNumRecords);
  for (size_t i = 0; i < kNumRecords; ++i) {
    records[i] = MTRandomBytes(bitgen, (i % 4 == 0) ? 100000 : 512);
  }
  std::string encoded;
  {
    auto writer = ArrayRecordWriter(
        riegeli::Maker<riegeli::StringWriter>(&encoded),
        ArrayRecordWriterBase::Options().set_group_size(1).set_zstd(),
        ArrayRecordGlobalPool());
    for (const std::string& rec : records) {
      ASSERT_TRUE(writer.WriteRecord(rec));
    }
    ASSERT_TRUE(writer.Close());
  }
  auto reader = ArrayRecordReader(
      riegeli::Maker<riegeli::StringReader>(encoded),
      ArrayRecordReaderBase::Options().set_readahead_buffer_size(0),
      ArrayRecordGlobalPool());
  ASSERT_TRUE(reader.ok()) << reader.status();

  ParallelFor<1>(Seq(kNumRecords * 4), ArrayRecordGlobalPool(), [&](size_t i) {
    const uint64_t idx = i % kNumRecords;
    absl::Cord cord_rec;
    ASSERT_TRUE(reader.ReadRecordWithIndex(idx, cord_rec).ok());
    EXPECT_EQ(cord_rec, records[idx]);
  });
  EXPECT_TRUE(reader.Close()) << reader.status();
}

// Simulates a `BufferedReader` backing reader (such as `GcsReader` or
// `FdReader`) with a small internal buffer to verify direct reads.
class DirectReadCountingBufferedReader : public riegeli::BufferedReader {
 public:
  DirectReadCountingBufferedReader(absl::string_view data, size_t buffer_size,
                                   std::atomic<int>* read_calls,
                                   std::atomic<size_t>* last_read_size,
                                   std::atomic<uint64_t>* last_length_hint)
      : BufferedReader(
            riegeli::BufferOptions().set_buffer_size(buffer_size)),
        data_(data),
        read_calls_(read_calls),
        last_read_size_(last_read_size),
        last_length_hint_(last_length_hint) {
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
    return NewReaderWithLengthHintImpl(initial_pos, 0);
  }

  std::unique_ptr<riegeli::Reader> NewReaderWithLengthHintImpl(
      riegeli::Position initial_pos, riegeli::Position length_hint) override {
    last_length_hint_->store(length_hint);
    auto r = std::make_unique<DirectReadCountingBufferedReader>(
        data_, buffer_options().max_buffer_size(), read_calls_,
        last_read_size_, last_length_hint_);
    r->Seek(initial_pos);
    return r;
  }

 private:
  absl::string_view data_;
  std::atomic<int>* read_calls_;
  std::atomic<size_t>* last_read_size_;
  std::atomic<uint64_t>* last_length_hint_;
};

// Simulates a `PullableReader` backing reader (such as `FileReaderBase` or a
// custom Cord-backed cloud reader) with a small internal buffer to verify
// `Read(length, absl::Cord&)` direct reads instead of `PullBehindScratch`
// loops.
class DirectReadCountingPullableReader : public riegeli::PullableReader {
 public:
  DirectReadCountingPullableReader(absl::string_view data, size_t buffer_size,
                                   std::atomic<int>* pull_calls,
                                   std::atomic<int>* direct_cord_reads,
                                   std::atomic<size_t>* last_cord_read_size,
                                   std::atomic<uint64_t>* last_length_hint)
      : data_(data),
        buffer_size_(buffer_size),
        pull_calls_(pull_calls),
        direct_cord_reads_(direct_cord_reads),
        last_cord_read_size_(last_cord_read_size),
        last_length_hint_(last_length_hint) {}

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
    return NewReaderWithLengthHintImpl(initial_pos, 0);
  }

  std::unique_ptr<riegeli::Reader> NewReaderWithLengthHintImpl(
      riegeli::Position initial_pos, riegeli::Position length_hint) override {
    last_length_hint_->store(length_hint);
    auto r = std::make_unique<DirectReadCountingPullableReader>(
        data_, buffer_size_, pull_calls_, direct_cord_reads_,
        last_cord_read_size_, last_length_hint_);
    r->Seek(initial_pos);
    return r;
  }

 private:
  absl::string_view data_;
  size_t buffer_size_;
  std::atomic<int>* pull_calls_;
  std::atomic<int>* direct_cord_reads_;
  std::atomic<size_t>* last_cord_read_size_;
  std::atomic<uint64_t>* last_length_hint_;
};

TEST(ArrayRecordReaderTest,
     ReadRecordWithIndexDirectReadForBufferedAndPullableReaders) {
  std::mt19937 bitgen(777);
  std::vector<std::string> records = {
      "small-record",
      MTRandomBytes(bitgen, 150000),
      MTRandomBytes(bitgen, 200000),
  };
  for (const std::string& opts :
       {"group_size:1,uncompressed", "group_size:1,zstd:3"}) {
    std::string encoded;
    auto writer_opts = ArrayRecordWriterBase::Options::FromString(opts);
    ASSERT_TRUE(writer_opts.ok()) << writer_opts.status();
    {
      auto writer = ArrayRecordWriter(
          riegeli::Maker<riegeli::StringWriter>(&encoded), *writer_opts,
          nullptr);
      for (const std::string& rec : records) {
        ASSERT_TRUE(writer.WriteRecord(rec));
      }
      ASSERT_TRUE(writer.Close()) << writer.status();
    }

    // 1. BufferedReader (e.g. GcsReader / FdReader) with 1 KiB buffer size.
    {
      std::atomic<int> read_calls{0};
      std::atomic<size_t> last_read_size{0};
      std::atomic<uint64_t> last_length_hint{0};
      auto reader = ArrayRecordReader(
          riegeli::Maker<DirectReadCountingBufferedReader>(
              encoded, /*buffer_size=*/1024, &read_calls, &last_read_size,
              &last_length_hint),
          ArrayRecordReaderBase::Options().set_readahead_buffer_size(0),
          nullptr);
      ASSERT_TRUE(reader.ok()) << reader.status();

      for (uint64_t idx : {1u, 2u}) {
        const uint64_t expected_chunk_len =
            reader.ChunkEndOffset(idx) - reader.ChunkStartOffset(idx);
        ASSERT_GT(expected_chunk_len, 1024u);

        read_calls.store(0);
        last_read_size.store(0);
        last_length_hint.store(0);
        std::string got;
        ASSERT_TRUE(reader.ReadRecordWithIndex(idx, got).ok());
        EXPECT_EQ(got, records[idx]);
        EXPECT_EQ(read_calls.load(), 1);
        EXPECT_EQ(last_read_size.load(), expected_chunk_len);
        EXPECT_EQ(last_length_hint.load(), expected_chunk_len);

        read_calls.store(0);
        last_read_size.store(0);
        last_length_hint.store(0);
        std::string direct_got;
        ASSERT_TRUE(
            reader
                .ReadRecordWithIndex(idx,
                                     [&](size_t size) -> absl::StatusOr<char*> {
                                       direct_got.resize(size);
                                       return direct_got.data();
                                     })
                .ok());
        EXPECT_EQ(direct_got, records[idx]);
        EXPECT_EQ(read_calls.load(), 1);
        EXPECT_EQ(last_read_size.load(), expected_chunk_len);
        EXPECT_EQ(last_length_hint.load(), expected_chunk_len);
      }
      EXPECT_TRUE(reader.Close()) << reader.status();
    }

    // 2. PullableReader (e.g. FileReaderBase / custom Cord-backed reader) with
    // 1 KiB buffer size.
    {
      std::atomic<int> pull_calls{0};
      std::atomic<int> direct_cord_reads{0};
      std::atomic<size_t> last_cord_read_size{0};
      std::atomic<uint64_t> last_length_hint{0};
      auto reader = ArrayRecordReader(
          riegeli::Maker<DirectReadCountingPullableReader>(
              encoded, /*buffer_size=*/1024, &pull_calls, &direct_cord_reads,
              &last_cord_read_size, &last_length_hint),
          ArrayRecordReaderBase::Options().set_readahead_buffer_size(0),
          nullptr);
      ASSERT_TRUE(reader.ok()) << reader.status();

      for (uint64_t idx : {1u, 2u}) {
        const uint64_t expected_chunk_len =
            reader.ChunkEndOffset(idx) - reader.ChunkStartOffset(idx);
        ASSERT_GT(expected_chunk_len, 1024u);

        pull_calls.store(0);
        direct_cord_reads.store(0);
        last_cord_read_size.store(0);
        last_length_hint.store(0);
        std::string direct_got;
        ASSERT_TRUE(
            reader
                .ReadRecordWithIndex(idx,
                                     [&](size_t size) -> absl::StatusOr<char*> {
                                       direct_got.resize(size);
                                       return direct_got.data();
                                     })
                .ok());
        EXPECT_EQ(direct_got, records[idx]);
        EXPECT_EQ(pull_calls.load(), 0);
        EXPECT_EQ(direct_cord_reads.load(), 1);
        EXPECT_EQ(last_cord_read_size.load(), expected_chunk_len);
        EXPECT_EQ(last_length_hint.load(), expected_chunk_len);
      }
      EXPECT_TRUE(reader.Close()) << reader.status();
    }
  }
}

}  // namespace
}  // namespace array_record
