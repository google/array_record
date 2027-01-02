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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>  // NOLINT(build/c++11)
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "cpp/common.h"
#include "cpp/layout.pb.h"
#include "cpp/masked_reader.h"
#include "cpp/parallel_for.h"
#include "cpp/thread_pool.h"
#include "cpp/tri_state_ptr.h"
#include "google/protobuf/message_lite.h"
#include "riegeli/base/object.h"
#include "riegeli/base/options_parser.h"
#include "riegeli/base/status.h"
#include "riegeli/base/types.h"
#include "riegeli/bytes/cord_reader.h"
#include "riegeli/bytes/pullable_reader.h"
#include "riegeli/bytes/reader.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/chunk_encoding/chunk.h"
#include "riegeli/chunk_encoding/chunk_decoder.h"
#include "riegeli/chunk_encoding/constants.h"
#include "riegeli/chunk_encoding/hash.h"
#include "riegeli/chunk_encoding/simple_decoder.h"
#include "riegeli/records/chunk_reader.h"

namespace array_record {

// The 64KB block holding the postscript at the end of the file.
constexpr size_t kRiegeliBlockSize =
    ArrayRecordReaderBase::Options::kPostscriptBytes;

// Riegeli block header size (24 bytes at every 64 KiB block boundary).
constexpr uint64_t kBlockHeaderSize = 24;
constexpr uint64_t kUsableBlockSize = kRiegeliBlockSize - kBlockHeaderSize;

// How many bytes remain until the end of the 64 KiB Riegeli block
// (0 at a block boundary).
inline uint64_t RemainingInBlock(uint64_t pos) {
  return (-pos) % kRiegeliBlockSize;
}

// Removes Riegeli block headers that interrupt a chunk read starting at
// `position` in the file.
absl::Cord RemoveBlockHeaders(const absl::Cord& chunk, uint64_t position) {
  uint64_t bytes_in_block = RemainingInBlock(position);
  if (bytes_in_block >= chunk.size()) {
    return chunk;
  }
  absl::Cord result;
  uint64_t pos = 0;
  if (bytes_in_block == 0) {
    pos = kBlockHeaderSize;
    bytes_in_block = kUsableBlockSize;
  }
  while (pos < chunk.size()) {
    const uint64_t remaining = chunk.size() - pos;
    if (remaining <= bytes_in_block) {
      result.Append(chunk.Subcord(pos, remaining));
      break;
    }
    result.Append(chunk.Subcord(pos, bytes_in_block));
    pos += bytes_in_block + kBlockHeaderSize;
    bytes_in_block = kUsableBlockSize;
  }
  return result;
}

// In-place variant of `RemoveBlockHeaders` for contiguous buffers.
void RemoveBlockHeadersInPlace(std::string& chunk, uint64_t position) {
  uint64_t bytes_in_block = RemainingInBlock(position);
  if (bytes_in_block >= chunk.size()) {
    return;
  }
  size_t read_pos = 0;
  size_t write_pos = 0;
  if (bytes_in_block == 0) {
    read_pos = kBlockHeaderSize;
    bytes_in_block = kUsableBlockSize;
  }
  while (read_pos < chunk.size()) {
    const size_t remaining = chunk.size() - read_pos;
    if (remaining <= bytes_in_block) {
      if (write_pos != read_pos) {
        std::memmove(chunk.data() + write_pos, chunk.data() + read_pos,
                     remaining);
      }
      write_pos += remaining;
      break;
    }
    if (write_pos != read_pos) {
      std::memmove(chunk.data() + write_pos, chunk.data() + read_pos,
                   bytes_in_block);
    }
    write_pos += bytes_in_block;
    read_pos += bytes_in_block + kBlockHeaderSize;
    bytes_in_block = kUsableBlockSize;
  }
  chunk.resize(write_pos);
}

// Decodes a single-record chunk (`group_size:1`) from `data_reader`, which
// must contain exactly `header.data_size()` bytes of chunk payload.
template <typename OutputT>
absl::Status DecodeSingleRecordFromChunk(const riegeli::ChunkHeader& header,
                                         riegeli::Reader& data_reader,
                                         OutputT& record) {
  if (ABSL_PREDICT_FALSE(header.num_records() != 1)) {
    return InvalidArgumentError(
        "Expected single-record chunk (num_records == 1) but got %d records.",
        header.num_records());
  }
  if (ABSL_PREDICT_TRUE(header.chunk_type() == riegeli::ChunkType::kSimple)) {
    riegeli::SimpleDecoder decoder;
    std::vector<size_t> limits;
    if (ABSL_PREDICT_FALSE(!decoder.Decode(&data_reader, header.num_records(),
                                           header.decoded_data_size(),
                                           limits))) {
      return decoder.status();
    }
    if (ABSL_PREDICT_FALSE(limits.size() != 1)) {
      return InternalError("Expected single record but got %d limits.",
                           limits.size());
    }
    if (ABSL_PREDICT_FALSE(
            !decoder.reader().Read(header.decoded_data_size(), record))) {
      return decoder.reader().StatusOrAnnotate(
          absl::InvalidArgumentError("Reading record value failed"));
    }
    if (ABSL_PREDICT_FALSE(!decoder.VerifyEndAndClose())) {
      return decoder.status();
    }
    if (ABSL_PREDICT_FALSE(!data_reader.VerifyEndAndClose())) {
      return data_reader.status();
    }
    return absl::OkStatus();
  }
  // Fallback for non-simple chunks (e.g. ChunkType::kTransposed).
  riegeli::Chunk chunk;
  chunk.header = header;
  if (ABSL_PREDICT_FALSE(!data_reader.Read(header.data_size(), chunk.data))) {
    return data_reader.StatusOrAnnotate(
        absl::InvalidArgumentError("Reading chunk data failed"));
  }
  riegeli::ChunkDecoder decoder;
  if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
    return decoder.status();
  }
  if (ABSL_PREDICT_FALSE(decoder.num_records() != 1)) {
    return InternalError("Expected single record but got %d records.",
                         decoder.num_records());
  }
  if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
    return decoder.status();
  }
  if (ABSL_PREDICT_FALSE(!decoder.Close())) {
    return decoder.status();
  }
  return absl::OkStatus();
}

// Decodes a single-record chunk (`num_records == 1`) directly into a
// caller-allocated destination buffer. For `ChunkType::kSimple`, reads directly
// into `*dest` so `BufferedReader`/`ZstdReader` can decompress in-place with
// `ZSTD_d_stableOutBuffer` and zero intermediate copies.
absl::Status DecodeSingleRecordFromChunk(
    const riegeli::ChunkHeader& header, riegeli::Reader& data_reader,
    absl::FunctionRef<absl::StatusOr<char*>(size_t)> alloc_dest) {
  if (ABSL_PREDICT_FALSE(header.num_records() != 1)) {
    return InvalidArgumentError(
        "Expected single-record chunk (num_records == 1) but got %d records.",
        header.num_records());
  }
  if (ABSL_PREDICT_TRUE(header.chunk_type() == riegeli::ChunkType::kSimple)) {
    riegeli::SimpleDecoder decoder;
    std::vector<size_t> limits;
    if (ABSL_PREDICT_FALSE(!decoder.Decode(&data_reader, header.num_records(),
                                           header.decoded_data_size(),
                                           limits))) {
      return decoder.status();
    }
    if (ABSL_PREDICT_FALSE(limits.size() != 1)) {
      return InternalError("Expected single record but got %d limits.",
                           limits.size());
    }
    const size_t decoded_size = static_cast<size_t>(header.decoded_data_size());
    absl::StatusOr<char*> dest = alloc_dest(decoded_size);
    if (ABSL_PREDICT_FALSE(!dest.ok())) {
      return dest.status();
    }
    if (decoded_size > 0 &&
        ABSL_PREDICT_FALSE(!decoder.reader().Read(decoded_size, *dest))) {
      return decoder.reader().StatusOrAnnotate(
          absl::InvalidArgumentError("Reading record value failed"));
    }
    if (ABSL_PREDICT_FALSE(!decoder.VerifyEndAndClose())) {
      return decoder.status();
    }
    if (ABSL_PREDICT_FALSE(!data_reader.VerifyEndAndClose())) {
      return data_reader.status();
    }
    return absl::OkStatus();
  }
  // Fallback for non-simple chunks (e.g. ChunkType::kTransposed).
  riegeli::Chunk chunk;
  chunk.header = header;
  if (ABSL_PREDICT_FALSE(!data_reader.Read(header.data_size(), chunk.data))) {
    return data_reader.StatusOrAnnotate(
        absl::InvalidArgumentError("Reading chunk data failed"));
  }
  riegeli::ChunkDecoder decoder;
  if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
    return decoder.status();
  }
  if (ABSL_PREDICT_FALSE(decoder.num_records() != 1)) {
    return InternalError("Expected single record but got %d records.",
                         decoder.num_records());
  }
  absl::string_view record_view;
  if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record_view))) {
    return decoder.status();
  }
  absl::StatusOr<char*> dest = alloc_dest(record_view.size());
  if (ABSL_PREDICT_FALSE(!dest.ok())) {
    return dest.status();
  }
  if (!record_view.empty()) {
    std::memcpy(*dest, record_view.data(), record_view.size());
  }
  if (ABSL_PREDICT_FALSE(!decoder.Close())) {
    return decoder.status();
  }
  return absl::OkStatus();
}

// Strips Riegeli block headers from `raw_chunk` (read starting at `position`),
// validates the chunk header (and payload data hash when `verify_checksum` is
// true), and decodes the single record into `record`.
template <typename OutputT>
absl::Status DecodeRawCordChunk(const absl::Cord& raw_chunk, uint64_t position,
                                bool verify_checksum, OutputT&& record) {
  absl::Cord chunk = RemoveBlockHeaders(raw_chunk, position);
  riegeli::ChunkHeader chunk_header;
  if (ABSL_PREDICT_FALSE(chunk.size() < chunk_header.size())) {
    return InvalidArgumentError(
        "Truncated chunk header at offset %d: got %d bytes", position,
        chunk.size());
  }
  size_t header_copied = 0;
  for (absl::string_view fragment : chunk.Chunks()) {
    const size_t n =
        std::min(fragment.size(), chunk_header.size() - header_copied);
    std::memcpy(chunk_header.bytes() + header_copied, fragment.data(), n);
    header_copied += n;
    if (header_copied == chunk_header.size()) break;
  }
  if (ABSL_PREDICT_FALSE(chunk_header.computed_header_hash() !=
                         chunk_header.stored_header_hash())) {
    return InvalidArgumentError(
        "Corrupted Riegeli/records file: chunk header hash mismatch at "
        "offset %d",
        position);
  }
  const uint64_t available_data = chunk.size() - chunk_header.size();
  if (ABSL_PREDICT_FALSE(chunk_header.data_size() > available_data)) {
    return InvalidArgumentError(
        "Data size in chunk was %d bytes but expected %d", available_data,
        chunk_header.data_size());
  }
  absl::Cord chunk_data =
      chunk.Subcord(chunk_header.size(), chunk_header.data_size());
  if (verify_checksum) {
    const uint64_t computed_data_hash =
        riegeli::chunk_encoding_internal::Hash(chunk_data.Flatten());
    if (ABSL_PREDICT_FALSE(computed_data_hash != chunk_header.data_hash())) {
      return InvalidArgumentError(
          "Corrupted Riegeli/records file: chunk data hash mismatch at "
          "offset %d",
          position);
    }
  }
  riegeli::CordReader<> cord_reader(&chunk_data);
  return DecodeSingleRecordFromChunk(chunk_header, cord_reader,
                                     std::forward<OutputT>(record));
}

// Fast path for reading a single `group_size:1` chunk directly from
// `backing_reader`, avoiding `DefaultChunkReader` and `ChunkDecoder` overhead.
// Takes `backing_reader` by value and releases the `TriStatePtr::SharedRef` as
// soon as the raw chunk bytes are read, before decoding or invoking any
// caller-supplied buffer allocator (preventing lock-order inversions when
// callers acquire external locks such as the Python GIL during allocation).
// Uses each backing reader's direct-read path (`Read(num_bytes, absl::Cord&)`
// for `PullableReader`, `Read(num_bytes, std::string&)` for `BufferedReader`
// such as `GcsReader`/`FdReader`) so large reads bypass small internal buffers.
template <typename OutputT>
absl::Status ReadSingleRecordChunk(
    TriStatePtr<riegeli::Reader>::SharedRef backing_reader, uint64_t position,
    uint64_t num_bytes, bool verify_checksum, OutputT&& record) {
  if (ABSL_PREDICT_FALSE(!backing_reader->ok())) {
    return backing_reader->status().ok()
               ? absl::FailedPreconditionError("ArrayRecordReader is closed")
               : backing_reader->status();
  }
  if (ABSL_PREDICT_FALSE(num_bytes < riegeli::ChunkHeader::size())) {
    return InvalidArgumentError(
        "Truncated chunk at offset %d: length %d is smaller than chunk header",
        position, num_bytes);
  }
  if (ABSL_PREDICT_FALSE(RemainingInBlock(position) >= kUsableBlockSize)) {
    return InvalidArgumentError("Invalid chunk boundary: %d", position);
  }

  std::unique_ptr<riegeli::Reader> sub_reader =
      backing_reader->NewReader(position, num_bytes);
  if (ABSL_PREDICT_FALSE(sub_reader == nullptr)) {
    return backing_reader->ok()
               ? InvalidArgumentError("Could not create reader at offset %d",
                                      position)
               : backing_reader->status();
  }
  if (dynamic_cast<riegeli::PullableReader*>(sub_reader.get()) != nullptr) {
    // `PullableReader` subclasses override `ReadBehindScratch(length, Cord&)`
    // for direct reads without looping in `buffer_size` chunks.
    absl::Cord raw_chunk;
    const bool read_ok = sub_reader->Read(num_bytes, raw_chunk);
    absl::Status sub_status;
    if (ABSL_PREDICT_FALSE(!read_ok)) {
      if (!sub_reader->ok() && absl::IsOutOfRange(sub_reader->status())) {
        sub_status = InvalidArgumentError(
            "Truncated file: incomplete chunk at offset %d (read %d bytes, "
            "expected %d): %s",
            position, raw_chunk.size(), num_bytes,
            sub_reader->status().message());
      } else {
        sub_status = sub_reader->StatusOrAnnotate(InvalidArgumentError(
            "Truncated file: incomplete chunk at offset %d (read %d bytes, "
            "expected %d)",
            position, raw_chunk.size(), num_bytes));
      }
    }
    sub_reader.reset();
    // Release `SharedRef` before decoding/allocating output buffers.
    backing_reader = TriStatePtr<riegeli::Reader>::SharedRef(nullptr);
    if (ABSL_PREDICT_FALSE(!read_ok)) {
      return sub_status;
    }
    return DecodeRawCordChunk(raw_chunk, position, verify_checksum,
                              std::forward<OutputT>(record));
  }
  // `BufferedReader` subclasses (e.g. `GcsReader`, `FdReader`) and
  // `riegeli::tensorflow::FileReaderBase` issue a single direct read on
  // `Read(num_bytes, std::string&)` / `Read(num_bytes, char*)` when
  // `num_bytes >= buffer_size`.
  std::string raw_chunk;
  const bool read_ok = sub_reader->Read(num_bytes, raw_chunk);
  absl::Status sub_status;
  if (ABSL_PREDICT_FALSE(!read_ok)) {
    if (!sub_reader->ok() && absl::IsOutOfRange(sub_reader->status())) {
      sub_status = InvalidArgumentError(
          "Truncated file: incomplete chunk at offset %d (read %d bytes, "
          "expected %d): %s",
          position, raw_chunk.size(), num_bytes,
          sub_reader->status().message());
    } else {
      sub_status = sub_reader->StatusOrAnnotate(InvalidArgumentError(
          "Truncated file: incomplete chunk at offset %d (read %d bytes, "
          "expected %d)",
          position, raw_chunk.size(), num_bytes));
    }
  }
  sub_reader.reset();
  // Release `SharedRef` before decoding/allocating output buffers.
  backing_reader = TriStatePtr<riegeli::Reader>::SharedRef(nullptr);
  if (ABSL_PREDICT_FALSE(!read_ok)) {
    return sub_status;
  }
  RemoveBlockHeadersInPlace(raw_chunk, position);
  riegeli::ChunkHeader chunk_header;
  if (ABSL_PREDICT_FALSE(raw_chunk.size() < chunk_header.size())) {
    return InvalidArgumentError(
        "Truncated chunk header at offset %d: got %d bytes", position,
        raw_chunk.size());
  }
  std::memcpy(chunk_header.bytes(), raw_chunk.data(), chunk_header.size());
  if (ABSL_PREDICT_FALSE(chunk_header.computed_header_hash() !=
                         chunk_header.stored_header_hash())) {
    return InvalidArgumentError(
        "Corrupted Riegeli/records file: chunk header hash mismatch at "
        "offset %d",
        position);
  }
  const uint64_t available_data = raw_chunk.size() - chunk_header.size();
  if (ABSL_PREDICT_FALSE(chunk_header.data_size() > available_data)) {
    return InvalidArgumentError(
        "Data size in chunk was %d bytes but expected %d", available_data,
        chunk_header.data_size());
  }
  absl::string_view chunk_data(raw_chunk.data() + chunk_header.size(),
                               chunk_header.data_size());
  if (verify_checksum) {
    const uint64_t computed_data_hash =
        riegeli::chunk_encoding_internal::Hash(chunk_data);
    if (ABSL_PREDICT_FALSE(computed_data_hash != chunk_header.data_hash())) {
      return InvalidArgumentError(
          "Corrupted Riegeli/records file: chunk data hash mismatch at "
          "offset %d",
          position);
    }
  }
  riegeli::StringReader<> string_reader(chunk_data);
  return DecodeSingleRecordFromChunk(chunk_header, string_reader,
                                     std::forward<OutputT>(record));
}

// This number should rarely change unless there's a new great layout design
// that wasn't backward compatible and justifies its performance and reliability
// worth us to implement.
constexpr uint32_t kArrayRecordV1 = 1;

// Magic number for ArrayRecord
constexpr uint64_t kMagic = 0x71930e704fdae05eULL;

// ParallelReadRecordsWithIndices() reads two requested chunks with one
// NewReader() only if at most this many bytes of unrequested chunks separate
// them, so that sparse indices do not read the unrequested chunks in between.
constexpr uint64_t kMaxUnrequestedBytesInBuffer = uint64_t{1} << 20;

using riegeli::Annotate;
using riegeli::Chunk;
using riegeli::ChunkDecoder;
using riegeli::ChunkReader;
using riegeli::OptionsParser;
using riegeli::Reader;
using riegeli::ValueParser;

template <class T>
T CeilOfRatio(T x, T d) {
  return (x + d - 1) / d;
}

// Abstract class for different index storage options.
class ChunkOffset {
 public:
  virtual ~ChunkOffset() {}
  virtual uint64_t operator[](size_t idx) const = 0;
  virtual uint64_t size() const = 0;
  bool empty() const { return size() == 0; }
};

class ArrayChunkOffset : public ChunkOffset {
 public:
  static absl::StatusOr<std::unique_ptr<ChunkOffset>> Build(
      ChunkDecoder& footer_decoder, uint64_t num_chunks) {
    std::vector<uint64_t> chunk_offsets;
    chunk_offsets.reserve(num_chunks);
    footer_decoder.SetIndex(1);
    ArrayRecordFooter footer;
    for (size_t i = 0; i < num_chunks; ++i) {
      if (!footer_decoder.ReadRecord(footer)) {
        return Annotate(footer_decoder.status(),
                        absl::StrCat("Failed to read at footer record: ", i,
                                     ". Total num chunkls: ", num_chunks));
      }
      if (!footer.has_chunk_offset()) {
        return InvalidArgumentError("Invalid footer at index: %d", i);
      }
      chunk_offsets.push_back(footer.chunk_offset());
    }
    return std::unique_ptr<ChunkOffset>(
        new ArrayChunkOffset(std::move(chunk_offsets)));
  };

  uint64_t operator[](size_t idx) const override { return chunk_offsets_[idx]; }

  uint64_t size() const override { return chunk_offsets_.size(); }

 private:
  ArrayChunkOffset(std::vector<uint64_t> chunk_offsets)
      : chunk_offsets_(std::move(chunk_offsets)) {}

  std::vector<uint64_t> chunk_offsets_;
};

class OffloadedChunkOffset : public ChunkOffset {
 public:
  // `footer_chunk_length` is the distance from `footer_offset` to the end of
  // the footer chunk, as reported by `riegeli::DefaultChunkReader::pos()`.
  OffloadedChunkOffset(ArrayRecordReaderBase* base_reader,
                       uint64_t footer_offset, uint64_t footer_chunk_length,
                       uint64_t num_chunks)
      : base_reader_(base_reader),
        footer_offset_(footer_offset),
        footer_chunk_length_(footer_chunk_length),
        num_chunks_(num_chunks) {}

  uint64_t operator[](size_t idx) const override {
    auto backing_reader = base_reader_->get_backing_reader();
    // `riegeli::DefaultChunkReader` reads up to the end of the footer chunk.
    auto reader =
        backing_reader->NewReader(footer_offset_, footer_chunk_length_);
    auto chunk_reader = riegeli::DefaultChunkReader<>(reader.get());
    Chunk chunk;
    ChunkDecoder footer_decoder;
    chunk_reader.ReadChunk(chunk);
    footer_decoder.Decode(chunk);
    // First item is the footer_metadata, so we want to skip.
    footer_decoder.SetIndex(idx + 1);
    ArrayRecordFooter footer;
    footer_decoder.ReadRecord(footer);
    return footer.chunk_offset();
  }

  uint64_t size() const override { return num_chunks_; }

  void update_base_reader(ArrayRecordReaderBase* base_reader) {
    base_reader_ = base_reader;
  }

 private:
  ArrayRecordReaderBase* base_reader_;
  uint64_t footer_offset_;
  uint64_t footer_chunk_length_;
  uint64_t num_chunks_;
};

absl::StatusOr<ArrayRecordReaderBase::Options>
ArrayRecordReaderBase::Options::FromString(absl::string_view text) {
  ArrayRecordReaderBase::Options options;
  OptionsParser options_parser;
  // Parallelism
  int32_t max_parallelism = -1;
  options_parser.AddOption(
      "max_parallelism",
      ValueParser::Or(ValueParser::Enum({{"auto", std::nullopt}},
                                        &options.max_parallelism_),
                      ValueParser::Int(0, INT32_MAX, &max_parallelism)));
  // ReadaheadBuffer
  options_parser.AddOption(
      "readahead_buffer_size",
      ValueParser::Or(ValueParser::Enum({{"auto", kDefaultReadaheadBufferSize}},
                                        &options.readahead_buffer_size_),
                      ValueParser::Bytes(/*min_value=*/0,
                                         /*max_value=*/1024 * 1024 * 1024,
                                         &options.readahead_buffer_size_)));
  // Index storage option
  options_parser.AddOption(
      "index_storage_option",
      ValueParser::Enum({{"", IndexStorageOption::kInMemory},
                         {"in_memory", IndexStorageOption::kInMemory},
                         {"offloaded", IndexStorageOption::kOffloaded}},
                        &options.index_storage_option_));
  // Footer prefetch bytes
  uint64_t footer_prefetch_bytes = UINT64_MAX;
  options_parser.AddOption(
      "footer_prefetch_bytes",
      ValueParser::Or(
          ValueParser::Enum({{"auto", std::nullopt}},
                            &options.footer_prefetch_bytes_),
          ValueParser::Bytes(/*min_value=*/0,
                             /*max_value=*/1024 * 1024 * 1024,
                             &footer_prefetch_bytes)));
  // Chunk data checksum verification
  options_parser.AddOption(
      "verify_checksum",
      ValueParser::Enum({{"", true}, {"true", true}, {"false", false}},
                        &options.verify_checksum_));
  if (!options_parser.FromString(text)) {
    return options_parser.status();
  }
  if (footer_prefetch_bytes != UINT64_MAX) {
    options.set_footer_prefetch_bytes(footer_prefetch_bytes);
  }
  if (options.index_storage_option() == IndexStorageOption::kOffloaded &&
      options.footer_prefetch_bytes() > 0) {
    return InvalidArgumentError(
        "footer_prefetch_bytes > 0 is only supported with "
        "index_storage_option:in_memory.");
  }
  if (max_parallelism >= 0) {
    options.set_max_parallelism(max_parallelism);
  }
  return options;
}

template <typename T>
using IndexedPair = std::pair<uint64_t, T>;

struct ArrayRecordReaderBase::ArrayRecordReaderState {
  ArrayRecordReaderState(const Options options, ARThreadPool* pool)
      : options(options), pool(pool) {}
  Options options;
  ARThreadPool* pool;
  uint64_t num_records = 0;
  uint64_t record_group_size = 0;
  uint64_t chunk_group_size = 0;
  uint64_t footer_offset = 0;
  std::unique_ptr<ChunkOffset> chunk_offsets;

  // Objects for managing sequential reads
  uint64_t record_idx = 0;
  uint64_t buffer_idx = UINT64_MAX;
  std::vector<ChunkDecoder> current_decoders;
  std::queue<IndexedPair<std::future<std::vector<ChunkDecoder>>>>
      future_decoders;

  // Writer options for debugging purposes.
  std::optional<std::string> writer_options = std::nullopt;

  uint64_t ChunkEndOffset(uint64_t chunk_idx) const {
    if (chunk_idx == chunk_offsets->size() - 1) {
      return footer_offset;
    }
    return (*chunk_offsets)[chunk_idx + 1];
  }
};

ArrayRecordReaderBase::ArrayRecordReaderBase(Options options,
                                             ARThreadPool* pool)
    : state_(std::make_unique<ArrayRecordReaderState>(options, pool)) {}

ArrayRecordReaderBase::~ArrayRecordReaderBase() = default;

ArrayRecordReaderBase::ArrayRecordReaderBase(
    ArrayRecordReaderBase&& other) noexcept
    : riegeli::Object(std::move(other)), state_(std::move(other.state_)) {
  if (state_->options.index_storage_option() ==
      Options::IndexStorageOption::kOffloaded) {
    OffloadedChunkOffset* chunk_offsets_impl =
        dynamic_cast<OffloadedChunkOffset*>(state_->chunk_offsets.get());
    chunk_offsets_impl->update_base_reader(this);
  }
  other.Reset(riegeli::kClosed);  // NOLINT(bugprone-use-after-move)
}

ArrayRecordReaderBase& ArrayRecordReaderBase::operator=(
    ArrayRecordReaderBase&& other) noexcept {
  // Move base
  riegeli::Object::operator=(static_cast<riegeli::Object&&>(other));
  // Move self
  state_ = std::move(other.state_);

  if (state_->options.index_storage_option() ==
      Options::IndexStorageOption::kOffloaded) {
    OffloadedChunkOffset* chunk_offsets_impl =
        dynamic_cast<OffloadedChunkOffset*>(state_->chunk_offsets.get());
    chunk_offsets_impl->update_base_reader(this);
  }
  // Close
  other.Reset(riegeli::kClosed);
  return *this;
}

// Reads a chunk from `src` starting at `src.pos()`.
//
// When `verify_checksum` is true, delegates to `riegeli::DefaultChunkReader`
// (verifying block headers, chunk header hash, and chunk payload data hash).
// When `verify_checksum` is false, skips block headers, validates the chunk
// header hash, and reads the chunk payload into `chunk.data` without computing
// `chunk.header.data_hash()`.
//
// If `chunk_length` is not `nullptr`, `verify_checksum` must be true and
// `*chunk_length` is set to the distance from the starting position to the end
// of the chunk read.
absl::Status ReadChunkFromReader(Reader& src, Chunk& chunk,
                                 bool verify_checksum,
                                 uint64_t* chunk_length = nullptr) {
  const uint64_t start_pos = src.pos();
  if (verify_checksum) {
    riegeli::DefaultChunkReader<> chunk_reader(&src);
    if (ABSL_PREDICT_FALSE(!chunk_reader.ReadChunk(chunk))) {
      return chunk_reader.status();
    }
    if (chunk_length != nullptr) *chunk_length = chunk_reader.pos() - start_pos;
    if (ABSL_PREDICT_FALSE(!chunk_reader.Close())) {
      return chunk_reader.status();
    }
    return absl::OkStatus();
  }
  if (ABSL_PREDICT_FALSE(!src.ok()) && src.available() == 0) {
    return src.status();
  }
  if (ABSL_PREDICT_FALSE(RemainingInBlock(start_pos) >= kUsableBlockSize)) {
    return InvalidArgumentError("Invalid chunk boundary: %d", start_pos);
  }
  size_t header_read = 0;
  while (header_read < chunk.header.size()) {
    if (src.pos() % kRiegeliBlockSize == 0) {
      if (ABSL_PREDICT_FALSE(!src.Skip(kBlockHeaderSize))) {
        return src.StatusOrAnnotate(InvalidArgumentError(
            "Truncated Riegeli/records file at offset %d", start_pos));
      }
    }
    const size_t to_read = std::min<size_t>(
        chunk.header.size() - header_read,
        static_cast<size_t>(RemainingInBlock(src.pos())));
    if (ABSL_PREDICT_FALSE(
            !src.Read(to_read, chunk.header.bytes() + header_read))) {
      return src.StatusOrAnnotate(InvalidArgumentError(
          "Truncated Riegeli/records file at offset %d", start_pos));
    }
    header_read += to_read;
  }
  if (ABSL_PREDICT_FALSE(chunk.header.computed_header_hash() !=
                         chunk.header.stored_header_hash())) {
    return InvalidArgumentError(
        "Corrupted Riegeli/records file: chunk header hash mismatch at "
        "offset %d",
        start_pos);
  }
  chunk.data.Clear();
  while (chunk.data.size() < chunk.header.data_size()) {
    if (src.pos() % kRiegeliBlockSize == 0) {
      if (ABSL_PREDICT_FALSE(!src.Skip(kBlockHeaderSize))) {
        return src.StatusOrAnnotate(InvalidArgumentError(
            "Truncated Riegeli/records file at offset %d", start_pos));
      }
    }
    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(
        chunk.header.data_size() - chunk.data.size(),
        RemainingInBlock(src.pos())));
    if (ABSL_PREDICT_FALSE(!src.ReadAndAppend(to_read, chunk.data))) {
      return src.StatusOrAnnotate(InvalidArgumentError(
          "Truncated Riegeli/records file at offset %d", start_pos));
    }
  }
  if (chunk_length != nullptr) {
    *chunk_length = src.pos() - start_pos;
  }
  return absl::OkStatus();
}

// After the first access to the underlying `riegeli::Reader`, the lazily
// evaluated variables for random access are all initialized. Therefore it's
// safe to access the reader from multiple threads later on, even though the
// methods wasn't const.
//
// If `chunk_length` is not `nullptr`, it is set to the distance from `pos` to
// the end of the chunk read.
ChunkDecoder ReadChunk(Reader& reader, size_t pos, size_t len,
                       uint64_t* chunk_length = nullptr,
                       bool verify_checksum = true) {
  ChunkDecoder decoder;
  if (!reader.ok()) {
    decoder.Fail(reader.status());
    return decoder;
  }
  MaskedReader masked_reader(reader.NewReader(pos, len), len);
  if (!masked_reader.ok()) {
    decoder.Fail(masked_reader.status());
    return decoder;
  }
  Chunk chunk;
  absl::Status read_status =
      ReadChunkFromReader(masked_reader, chunk, verify_checksum, chunk_length);
  if (ABSL_PREDICT_FALSE(!read_status.ok())) {
    decoder.Fail(std::move(read_status));
    return decoder;
  }
  decoder.Decode(chunk);
  return decoder;
}

void ArrayRecordReaderBase::Initialize() {
  if (!ok()) {
    return;
  }
  if (state_->options.index_storage_option() ==
          Options::IndexStorageOption::kOffloaded &&
      state_->options.footer_prefetch_bytes() > 0) {
    Fail(InvalidArgumentError(
        "footer_prefetch_bytes > 0 is only supported with "
        "index_storage_option:in_memory."));
    return;
  }
  auto reader = get_backing_reader();
  if (!reader->ok()) {
    Fail(reader->status());
    return;
  }
  if (!reader->SupportsNewReader()) {
    Fail(InvalidArgumentError(
        "ArrayRecordReader only work on inputs with random access support."));
    return;
  }

  uint32_t max_parallelism = 1;
  if (state_->pool) {
    max_parallelism = state_->pool->NumThreads();
    if (state_->options.max_parallelism().has_value()) {
      max_parallelism = std::min<uint32_t>(
          max_parallelism, state_->options.max_parallelism().value());
    }
  }
  state_->options.set_max_parallelism(max_parallelism);

  AR_ENDO_TASK("Reading ArrayRecord footer");
  RiegeliFooterMetadata footer_metadata;
  ChunkDecoder footer_decoder;
  uint64_t footer_chunk_length = 0;
  {
    AR_ENDO_SCOPE("Reading postscript and footer chunk");
    if (!reader->SupportsRandomAccess()) {
      Fail(InvalidArgumentError(
          "ArrayRecordReader only work on inputs with random access support."));
      return;
    }
    auto maybe_size = reader->Size();
    if (!maybe_size.has_value()) {
      Fail(InvalidArgumentError("Could not obtain the size of the input"));
      return;
    }
    auto size = maybe_size.value();
    if (size < kRiegeliBlockSize) {
      Fail(
          InvalidArgumentError("ArrayRecord file should be at least 64KB big"));
      return;
    }
    // The postscript is always read, so the first read covers at least the
    // postscript even without a footer prefetch.
    const uint64_t prefetch_length =
        std::min<uint64_t>(size, state_->options.tail_prefetch_bytes());
    const uint64_t prefetch_offset = size - prefetch_length;
    if (!reader->Seek(prefetch_offset)) {
      Fail(Annotate(reader->status(),
                    "Failed to seek to footer prefetch offset"));
      return;
    }
    MaskedReader prefetched_reader(reader, prefetch_length);
    // `prefetched_reader` holds a copy of the prefetched bytes. Release the
    // main reader's buffer, which some readers (e.g. `riegeli::FileReader`)
    // keep until `Close()`.
    if (prefetched_reader.ok() &&
        !reader->Sync(riegeli::SyncType::kFromObject)) {
      Fail(Annotate(reader->status(),
                    "Failed to release the footer prefetch buffer"));
      return;
    }
    const uint64_t postscript_offset = size - kRiegeliBlockSize;
    RiegeliPostscript postscript;
    auto postscript_decoder =
        ReadChunk(prefetched_reader, postscript_offset, kRiegeliBlockSize);
    if (!postscript_decoder.ReadRecord(postscript)) {
      Fail(Annotate(postscript_decoder.status(),
                    "Failed to read RiegeliPostscript"));
      return;
    }
    if (!postscript.has_footer_offset()) {
      Fail(InvalidArgumentError("Invalid postscript %s",
                                postscript.DebugString()));
      return;
    }
    if (!postscript.has_magic() || postscript.magic() != kMagic) {
      Fail(InvalidArgumentError("Invalid postscript %s",
                                postscript.DebugString()));
      return;
    }
    auto footer_offset = postscript.footer_offset();
    if (footer_offset >= postscript_offset) {
      Fail(InvalidArgumentError("Invalid postscript %s",
                                postscript.DebugString()));
      return;
    }
    state_->footer_offset = footer_offset;
    footer_decoder = ReadChunk(
        footer_offset >= prefetch_offset ? prefetched_reader : *reader,
        footer_offset, size - kRiegeliBlockSize - footer_offset,
        &footer_chunk_length);

    if (!footer_decoder.ReadRecord(footer_metadata)) {
      Fail(Annotate(footer_decoder.status(),
                    "Failed to read RiegeliFooterMetadata"));
      return;
    }
    if (!footer_metadata.has_array_record_metadata()) {
      Fail(InvalidArgumentError(
          "Could not parse footer as ArrayRecord file. Footer metadata: %s",
          footer_metadata.DebugString()));
      return;
    }
    if (footer_metadata.array_record_metadata().version() != kArrayRecordV1) {
      Fail(InvalidArgumentError(
          "Unrecognized version number. Footer metadata: %s",
          footer_metadata.DebugString()));
      return;
    }
    state_->num_records = footer_metadata.array_record_metadata().num_records();
    if (footer_metadata.array_record_metadata().has_writer_options()) {
      state_->writer_options =
          footer_metadata.array_record_metadata().writer_options();
    }
  }
  {
    AR_ENDO_SCOPE("Reading footer body");

    // Reads the group size from the first footer. This should match the
    // group_size in writer options but writer_options is not always available.
    if (footer_decoder.num_records() > 1) {
      ArrayRecordFooter footer;
      footer_decoder.SetIndex(1);
      if (!footer_decoder.ReadRecord(footer)) {
        Fail(Annotate(footer_decoder.status(),
                      "Failed to read ArrayRecordFooter"));
        return;
      }
      state_->record_group_size = footer.num_records();
      // Reset the index
      footer_decoder.SetIndex(1);
    }

    auto num_chunks = footer_metadata.array_record_metadata().num_chunks();
    // The first record of the footer is the metadata, and each following one
    // holds the offset of a chunk.
    if (footer_decoder.num_records() - 1 < num_chunks) {
      Fail(InvalidArgumentError(
          "The footer has %d chunk offsets, but the metadata says %d chunks",
          footer_decoder.num_records() - 1, num_chunks));
      return;
    }
    switch (state_->options.index_storage_option()) {
      case Options::IndexStorageOption::kInMemory: {
        auto status_or_offsets =
            ArrayChunkOffset::Build(footer_decoder, num_chunks);
        if (!status_or_offsets.ok()) {
          Fail(status_or_offsets.status());
          return;
        }
        state_->chunk_offsets = *std::move(status_or_offsets);
      } break;
      case Options::IndexStorageOption::kOffloaded:
        state_->chunk_offsets = std::make_unique<OffloadedChunkOffset>(
            this, state_->footer_offset, footer_chunk_length, num_chunks);
        break;
    }

    if (state_->chunk_offsets->empty()) {
      if (state_->num_records > 0) {
        Fail(InvalidArgumentError(
            "Invalid footer: num_records is %d but num_chunks is 0",
            state_->num_records));
        return;
      }
    } else {
      if (state_->record_group_size <= 0) {
        Fail(InvalidArgumentError("record_group_size cannot be zero"));
        return;
      }
      // Finds minimal chunk_group_size that is larger equals to the readahead
      // buffer. A chunk_group corresponds to a PRead call. Smaller
      // chunk_group_size is better for random access, the converse is better
      // for sequential reads.
      uint64_t chunk_start_offset = (*state_->chunk_offsets)[0];
      for (auto i : Seq(state_->chunk_offsets->size())) {
        uint64_t buf_size = state_->ChunkEndOffset(i) - chunk_start_offset;
        if (buf_size >= state_->options.readahead_buffer_size()) {
          state_->chunk_group_size = i + 1;
          break;
        }
      }
      if (!state_->chunk_group_size) {
        state_->chunk_group_size = state_->chunk_offsets->size();
      }
    }
  }
}

uint64_t ArrayRecordReaderBase::ChunkStartOffset(uint64_t chunk_idx) const {
  return (*state_->chunk_offsets)[chunk_idx];
}

uint64_t ArrayRecordReaderBase::ChunkEndOffset(uint64_t chunk_idx) const {
  return state_->ChunkEndOffset(chunk_idx);
}

absl::Status ArrayRecordReaderBase::ParallelReadRecords(
    absl::FunctionRef<absl::Status(uint64_t, absl::string_view)> callback)
    const {
  if (!ok()) {
    return status();
  }
  if (state_->chunk_offsets->empty()) {
    return absl::OkStatus();
  }
  uint64_t num_chunk_groups = CeilOfRatio<uint64_t>(
      state_->chunk_offsets->size(), state_->chunk_group_size);
  auto reader = get_backing_reader();
  auto status = ParallelForWithStatus<1>(
      Seq(num_chunk_groups), state_->pool, [&](size_t buf_idx) -> absl::Status {
        uint64_t chunk_idx_start = buf_idx * state_->chunk_group_size;
        // inclusive index, not the conventional exclusive index.
        uint64_t last_chunk_idx =
            std::min<uint64_t>((buf_idx + 1) * state_->chunk_group_size - 1,
                               state_->chunk_offsets->size() - 1);
        uint64_t buf_len = state_->ChunkEndOffset(last_chunk_idx) -
                           (*state_->chunk_offsets)[chunk_idx_start];
        AR_ENDO_JOB(
            "ArrayRecordReaderBase::ParallelReadRecords",
            absl::StrCat("buffer_idx: ", buf_idx, " buffer_len: ", buf_len));

        MaskedReader masked_reader(riegeli::kClosed);
        {
          AR_ENDO_SCOPE("MaskedReader");
          masked_reader = MaskedReader(
              reader->NewReader((*state_->chunk_offsets)[chunk_idx_start],
                                buf_len),
              buf_len);
        }
        for (uint64_t chunk_idx = chunk_idx_start; chunk_idx <= last_chunk_idx;
             ++chunk_idx) {
          AR_ENDO_SCOPE("ChunkReader+ChunkDecoder");
          masked_reader.Seek((*state_->chunk_offsets)[chunk_idx]);
          Chunk chunk;
          absl::Status chunk_status = ReadChunkFromReader(
              masked_reader, chunk, state_->options.verify_checksum());
          if (ABSL_PREDICT_FALSE(!chunk_status.ok())) {
            return chunk_status;
          }
          ChunkDecoder decoder;
          if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
            return decoder.status();
          }
          uint64_t record_index_base = chunk_idx * state_->record_group_size;
          for (auto inner_record_idx : Seq(decoder.num_records())) {
            absl::string_view record;
            if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
              return decoder.status();
            }
            auto s = callback(record_index_base + inner_record_idx, record);
            if (ABSL_PREDICT_FALSE(!s.ok())) {
              return s;
            }
          }
          if (ABSL_PREDICT_FALSE(!decoder.Close())) {
            return decoder.status();
          }
        }
        return absl::OkStatus();
      });
  return status;
}

absl::Status ArrayRecordReaderBase::ParallelReadRecordsInRange(
    uint64_t begin, uint64_t end,
    absl::FunctionRef<absl::Status(uint64_t, absl::string_view)> callback)
    const {
  if (!ok()) {
    return status();
  }
  if (state_->chunk_offsets->empty()) {
    return absl::OkStatus();
  }
  if (end > NumRecords() || begin >= end) {
    return InvalidArgumentError("Invalid range [%d, %d). Total records: %d",
                                begin, end, NumRecords());
  }
  if (end == begin + 1) {
    std::string record;
    absl::Status read_status = ReadRecordWithIndex(begin, record);
    if (ABSL_PREDICT_FALSE(!read_status.ok())) {
      return read_status;
    }
    return callback(begin, record);
  }
  if (ABSL_PREDICT_FALSE(state_->record_group_size == 0)) {
    return InvalidArgumentError("record_group_size cannot be zero");
  }
  uint64_t chunk_idx_begin = begin / state_->record_group_size;
  uint64_t chunk_idx_end =
      CeilOfRatio<uint64_t>(end, state_->record_group_size);
  // A corrupted footer can declare more records than its chunks hold.
  if (chunk_idx_end > state_->chunk_offsets->size()) {
    return OutOfRangeError("chunk_idx %d out of bound %d", chunk_idx_end - 1,
                           state_->chunk_offsets->size());
  }
  uint64_t num_chunks = chunk_idx_end - chunk_idx_begin;
  uint64_t num_chunk_groups =
      CeilOfRatio<uint64_t>(num_chunks, state_->chunk_group_size);

  auto reader = get_backing_reader();
  auto status = ParallelForWithStatus<1>(
      Seq(num_chunk_groups), state_->pool, [&](size_t buf_idx) -> absl::Status {
        uint64_t chunk_idx_start =
            chunk_idx_begin + buf_idx * state_->chunk_group_size;
        // inclusive index, not the conventional exclusive index.
        uint64_t last_chunk_idx = std::min<uint64_t>(
            chunk_idx_begin + (buf_idx + 1) * state_->chunk_group_size - 1,
            chunk_idx_end - 1);
        uint64_t buf_len = state_->ChunkEndOffset(last_chunk_idx) -
                           (*state_->chunk_offsets)[chunk_idx_start];
        AR_ENDO_JOB(
            "ArrayRecordReaderBase::ParallelReadRecordsWithRange",
            absl::StrCat("buffer_idx: ", buf_idx, " buffer_len: ", buf_len));

        MaskedReader masked_reader(riegeli::kClosed);
        {
          AR_ENDO_SCOPE("MaskedReader");
          masked_reader = MaskedReader(
              reader->NewReader((*state_->chunk_offsets)[chunk_idx_start],
                                buf_len),
              buf_len);
        }
        for (uint64_t chunk_idx = chunk_idx_start; chunk_idx <= last_chunk_idx;
             ++chunk_idx) {
          AR_ENDO_SCOPE("ChunkReader+ChunkDecoder");
          masked_reader.Seek((*state_->chunk_offsets)[chunk_idx]);
          Chunk chunk;
          absl::Status chunk_status = ReadChunkFromReader(
              masked_reader, chunk, state_->options.verify_checksum());
          if (ABSL_PREDICT_FALSE(!chunk_status.ok())) {
            return chunk_status;
          }
          ChunkDecoder decoder;
          if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
            return decoder.status();
          }
          uint64_t record_index_base = chunk_idx * state_->record_group_size;
          uint64_t inner_record_idx_start = 0;
          if (record_index_base < begin) {
            decoder.SetIndex(begin - record_index_base);
            inner_record_idx_start = begin - record_index_base;
          }
          for (auto inner_record_idx :
               Seq(inner_record_idx_start, decoder.num_records())) {
            uint64_t record_idx = record_index_base + inner_record_idx;
            if (ABSL_PREDICT_FALSE(record_idx >= end)) {
              break;
            }
            absl::string_view record;
            if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
              return decoder.status();
            }
            auto s = callback(record_idx, record);
            if (ABSL_PREDICT_FALSE(!s.ok())) {
              return s;
            }
          }
          if (ABSL_PREDICT_FALSE(!decoder.Close())) {
            return decoder.status();
          }
        }
        return absl::OkStatus();
      });
  return status;
}

absl::Status ArrayRecordReaderBase::ParallelReadRecordsWithIndices(
    absl::Span<const uint64_t> indices,
    absl::FunctionRef<absl::Status(uint64_t, absl::string_view)> callback)
    const {
  if (!ok()) {
    return status();
  }
  if (state_->chunk_offsets->empty()) {
    return absl::OkStatus();
  }
  if (indices.size() == 1) {
    std::string record;
    absl::Status read_status = ReadRecordWithIndex(indices[0], record);
    if (ABSL_PREDICT_FALSE(!read_status.ok())) {
      return read_status;
    }
    return callback(0, record);
  }

  struct IndexEntry {
    // Index of the chunk holding the record.
    uint64_t chunk_idx;
    // Index of a record within a chunk.
    // Invariant: inner_record_index < group_size_ == num records per chunk.
    uint64_t inner_record_index;
    // Index to an entry in indices.
    uint64_t indices_index;
  };

  if (ABSL_PREDICT_FALSE(state_->record_group_size == 0)) {
    return InvalidArgumentError("record_group_size cannot be zero");
  }
  // Group the requested records by chunk without allocating per-chunk state
  // for every chunk of the file: the cost is O(k log k) in the number of
  // requested records, not O(number of chunks in the file).
  std::vector<IndexEntry> entries;
  entries.reserve(indices.size());
  const uint64_t num_chunks = state_->chunk_offsets->size();
  for (auto [indices_idx, record_idx] : Enumerate(indices)) {
    if (record_idx >= state_->num_records) {
      return OutOfRangeError("index %d out of bound %d", record_idx,
                             state_->num_records);
    }
    uint64_t chunk_idx = record_idx / state_->record_group_size;
    if (chunk_idx >= num_chunks) {
      return OutOfRangeError("chunk_idx out of bounds");
    }
    uint64_t local_idx = record_idx - chunk_idx * state_->record_group_size;
    entries.push_back({chunk_idx, local_idx, indices_idx});
  }
  if (entries.empty()) {
    return absl::OkStatus();
  }
  // Stable, so that records of one chunk keep their order in `indices`.
  std::stable_sort(entries.begin(), entries.end(),
                   [](const IndexEntry& a, const IndexEntry& b) {
                     return a.chunk_idx < b.chunk_idx;
                   });
  // A run of entries which belong to one chunk.
  struct ChunkVarLenRef {
    // Index of the chunk the entries belong to.
    uint64_t chunk_idx;
    // Index in `entries` of the first entry of the chunk.
    size_t chunk_begin_eidx;
  };
  // Requested chunks in increasing order. The entries of
  // `chunk_refs[k].chunk_idx` are `entries[chunk_refs[k].chunk_begin_eidx,
  // chunk_refs[k + 1].chunk_begin_eidx)`. The last element is a sentinel which
  // ends the entries of the last requested chunk.
  std::vector<ChunkVarLenRef> chunk_refs;
  chunk_refs.reserve(entries.size() + 1);
  for (size_t e = 0; e < entries.size(); ++e) {
    if (chunk_refs.empty() ||
        chunk_refs.back().chunk_idx != entries[e].chunk_idx) {
      chunk_refs.push_back({entries[e].chunk_idx, e});
    }
  }
  const size_t num_requested_chunks = chunk_refs.size();
  chunk_refs.push_back({std::numeric_limits<uint64_t>::max(), entries.size()});

  // A run of requested chunks which are read with one NewReader().
  struct BufVarLenRef {
    // Index in `chunk_refs` of the first chunk of the buffer.
    size_t buf_begin_cidx;
  };
  // Requested chunks are grouped into buffers which are read with one
  // NewReader(). Buffer `b` holds `chunk_refs[buf_refs[b].buf_begin_cidx,
  // buf_refs[b + 1].buf_begin_cidx)`. The last element is a sentinel which
  // ends the last buffer. A chunk joins the open buffer if the buffer then
  // spans at most `readahead_buffer_size` bytes, as the chunk groups built in
  // Initialize() do, and if at most kMaxUnrequestedBytesInBuffer bytes
  // separate it from the previous requested chunk.
  std::vector<BufVarLenRef> buf_refs;
  buf_refs.reserve(num_requested_chunks + 1);
  buf_refs.push_back({0});
  // Offset of the open buffer.
  uint64_t buf_start_offset = (*state_->chunk_offsets)[chunk_refs[0].chunk_idx];
  // End offset of the last chunk in the open buffer.
  uint64_t buf_end_offset = state_->ChunkEndOffset(chunk_refs[0].chunk_idx);
  for (size_t k = 1; k < num_requested_chunks; ++k) {
    const uint64_t i = chunk_refs[k].chunk_idx;
    const uint64_t chunk_start = (*state_->chunk_offsets)[i];
    const uint64_t chunk_end = state_->ChunkEndOffset(i);
    if (chunk_end - buf_start_offset >
            state_->options.readahead_buffer_size() ||
        chunk_start - buf_end_offset > kMaxUnrequestedBytesInBuffer) {
      buf_refs.push_back({k});
      buf_start_offset = chunk_start;
    }
    buf_end_offset = chunk_end;
  }
  const size_t num_buffers = buf_refs.size();
  buf_refs.push_back({num_requested_chunks});

  auto reader = get_backing_reader();
  auto status = ParallelForWithStatus<1>(
      Seq(num_buffers), state_->pool, [&](size_t buf_idx) -> absl::Status {
        const size_t buf_begin = buf_refs[buf_idx].buf_begin_cidx;
        const size_t buf_end = buf_refs[buf_idx + 1].buf_begin_cidx;
        const uint64_t first_chunk = chunk_refs[buf_begin].chunk_idx;
        const uint64_t last_chunk = chunk_refs[buf_end - 1].chunk_idx;
        if (buf_end - buf_begin == 1 && state_->record_group_size == 1) {
          const uint64_t chunk_start = (*state_->chunk_offsets)[first_chunk];
          const uint64_t chunk_end = state_->ChunkEndOffset(first_chunk);
          if (ABSL_PREDICT_FALSE(chunk_end <= chunk_start)) {
            return InvalidArgumentError(
                "Invalid chunk range [%d, %d) for chunk %d", chunk_start,
                chunk_end, first_chunk);
          }
          std::string record;
          absl::Status read_status = ReadSingleRecordChunk(
              reader, chunk_start, chunk_end - chunk_start,
              state_->options.verify_checksum(), record);
          if (ABSL_PREDICT_FALSE(!read_status.ok())) {
            return read_status;
          }
          for (size_t e = chunk_refs[buf_begin].chunk_begin_eidx;
               e < chunk_refs[buf_begin + 1].chunk_begin_eidx; ++e) {
            absl::Status s = callback(entries[e].indices_index, record);
            if (ABSL_PREDICT_FALSE(!s.ok())) {
              return s;
            }
          }
          return absl::OkStatus();
        }
        uint64_t buf_len = state_->ChunkEndOffset(last_chunk) -
                           (*state_->chunk_offsets)[first_chunk];
        AR_ENDO_JOB(
            "ArrayRecordReaderBase::ParallelReadRecordsWithIndices",
            absl::StrCat("buffer_idx: ", buf_idx, " buffer_len: ", buf_len));
        MaskedReader masked_reader(riegeli::kClosed);
        {
          AR_ENDO_SCOPE("MaskedReader");
          masked_reader = MaskedReader(
              reader->NewReader((*state_->chunk_offsets)[first_chunk], buf_len),
              buf_len);
        }
        for (size_t k = buf_begin; k < buf_end; ++k) {
          const uint64_t chunk_idx = chunk_refs[k].chunk_idx;
          AR_ENDO_SCOPE("ChunkReader+ChunkDecoder");
          masked_reader.Seek((*state_->chunk_offsets)[chunk_idx]);
          Chunk chunk;
          absl::Status chunk_status = ReadChunkFromReader(
              masked_reader, chunk, state_->options.verify_checksum());
          if (ABSL_PREDICT_FALSE(!chunk_status.ok())) {
            return chunk_status;
          }
          ChunkDecoder decoder;
          if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
            return decoder.status();
          }

          for (size_t e = chunk_refs[k].chunk_begin_eidx;
               e < chunk_refs[k + 1].chunk_begin_eidx; ++e) {
            const IndexEntry& entry = entries[e];
            decoder.SetIndex(entry.inner_record_index);
            absl::string_view record;
            if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
              return decoder.status();
            }
            auto s = callback(entry.indices_index, record);
            if (ABSL_PREDICT_FALSE(!s.ok())) {
              return s;
            }
          }
          if (ABSL_PREDICT_FALSE(!decoder.Close())) {
            return decoder.status();
          }
        }
        return absl::OkStatus();
      });
  return status;
}

absl::Status ArrayRecordReaderBase::ParallelReadRecordsWithIndices(
    absl::Span<const uint64_t> indices,
    absl::FunctionRef<absl::StatusOr<char*>(uint64_t, size_t)> alloc_dest)
    const {
  if (ABSL_PREDICT_FALSE(!ok())) {
    return status();
  }
  if (indices.empty()) {
    return absl::OkStatus();
  }
  if (indices.size() == 1) {
    return ReadRecordWithIndex(indices[0],
                               [&](size_t size) -> absl::StatusOr<char*> {
                                 return alloc_dest(0, size);
                               });
  }

  struct IndexEntry {
    uint64_t chunk_idx;
    uint64_t inner_record_index;
    uint64_t indices_index;
  };
  std::vector<IndexEntry> entries;
  entries.reserve(indices.size());
  const uint64_t num_chunks = state_->chunk_offsets->size();
  for (auto [indices_idx, record_idx] : Enumerate(indices)) {
    if (ABSL_PREDICT_FALSE(record_idx >= state_->num_records)) {
      return OutOfRangeError("index %d out of bound %d", record_idx,
                             state_->num_records);
    }
    if (ABSL_PREDICT_FALSE(state_->record_group_size == 0)) {
      return InvalidArgumentError("record_group_size cannot be zero");
    }
    const uint64_t chunk_idx = record_idx / state_->record_group_size;
    if (ABSL_PREDICT_FALSE(chunk_idx >= num_chunks)) {
      return OutOfRangeError("chunk_idx out of bounds");
    }
    const uint64_t local_idx =
        record_idx - chunk_idx * state_->record_group_size;
    entries.push_back({chunk_idx, local_idx, indices_idx});
  }
  std::stable_sort(entries.begin(), entries.end(),
                   [](const IndexEntry& a, const IndexEntry& b) {
                     return a.chunk_idx < b.chunk_idx;
                   });
  struct ChunkVarLenRef {
    uint64_t chunk_idx;
    size_t chunk_begin_eidx;
  };
  std::vector<ChunkVarLenRef> chunk_refs;
  chunk_refs.reserve(entries.size() + 1);
  for (size_t e = 0; e < entries.size(); ++e) {
    if (chunk_refs.empty() ||
        chunk_refs.back().chunk_idx != entries[e].chunk_idx) {
      chunk_refs.push_back({entries[e].chunk_idx, e});
    }
  }
  const size_t num_requested_chunks = chunk_refs.size();
  chunk_refs.push_back({std::numeric_limits<uint64_t>::max(), entries.size()});

  struct BufVarLenRef {
    size_t buf_begin_cidx;
  };
  std::vector<BufVarLenRef> buf_refs;
  buf_refs.reserve(num_requested_chunks + 1);
  buf_refs.push_back({0});
  uint64_t buf_start_offset = (*state_->chunk_offsets)[chunk_refs[0].chunk_idx];
  uint64_t buf_end_offset = state_->ChunkEndOffset(chunk_refs[0].chunk_idx);
  for (size_t k = 1; k < num_requested_chunks; ++k) {
    const uint64_t i = chunk_refs[k].chunk_idx;
    const uint64_t chunk_start = (*state_->chunk_offsets)[i];
    const uint64_t chunk_end = state_->ChunkEndOffset(i);
    if (chunk_end - buf_start_offset >
            state_->options.readahead_buffer_size() ||
        chunk_start - buf_end_offset > kMaxUnrequestedBytesInBuffer) {
      buf_refs.push_back({k});
      buf_start_offset = chunk_start;
    }
    buf_end_offset = chunk_end;
  }
  const size_t num_buffers = buf_refs.size();
  buf_refs.push_back({num_requested_chunks});

  return ParallelForWithStatus<1>(
      Seq(num_buffers), state_->pool, [&](size_t buf_idx) -> absl::Status {
        const size_t buf_begin = buf_refs[buf_idx].buf_begin_cidx;
        const size_t buf_end = buf_refs[buf_idx + 1].buf_begin_cidx;
        const uint64_t first_chunk = chunk_refs[buf_begin].chunk_idx;
        const uint64_t last_chunk = chunk_refs[buf_end - 1].chunk_idx;
        if (buf_end - buf_begin == 1 && state_->record_group_size == 1) {
          const uint64_t chunk_start = (*state_->chunk_offsets)[first_chunk];
          const uint64_t chunk_end = state_->ChunkEndOffset(first_chunk);
          if (ABSL_PREDICT_FALSE(chunk_end <= chunk_start)) {
            return InvalidArgumentError(
                "Invalid chunk range [%d, %d) for chunk %d", chunk_start,
                chunk_end, first_chunk);
          }
          const size_t first_e = chunk_refs[buf_begin].chunk_begin_eidx;
          const size_t end_e = chunk_refs[buf_begin + 1].chunk_begin_eidx;
          char* first_dest = nullptr;
          size_t first_size = 0;
          absl::Status read_status = ReadSingleRecordChunk(
              get_backing_reader(), chunk_start, chunk_end - chunk_start,
              state_->options.verify_checksum(),
              absl::FunctionRef<absl::StatusOr<char*>(size_t)>(
                  [&](size_t size) -> absl::StatusOr<char*> {
                    absl::StatusOr<char*> dest =
                        alloc_dest(entries[first_e].indices_index, size);
                    if (dest.ok()) {
                      first_dest = *dest;
                      first_size = size;
                    }
                    return dest;
                  }));
          if (ABSL_PREDICT_FALSE(!read_status.ok())) {
            return read_status;
          }
          for (size_t e = first_e + 1; e < end_e; ++e) {
            absl::StatusOr<char*> dup_dest =
                alloc_dest(entries[e].indices_index, first_size);
            if (ABSL_PREDICT_FALSE(!dup_dest.ok())) {
              return dup_dest.status();
            }
            if (first_size > 0) {
              std::memcpy(*dup_dest, first_dest, first_size);
            }
          }
          return absl::OkStatus();
        }
        uint64_t buf_len = state_->ChunkEndOffset(last_chunk) -
                           (*state_->chunk_offsets)[first_chunk];
        AR_ENDO_JOB(
            "ArrayRecordReaderBase::ParallelReadRecordsWithIndices",
            absl::StrCat("buffer_idx: ", buf_idx, " buffer_len: ", buf_len));
        MaskedReader masked_reader(riegeli::kClosed);
        {
          AR_ENDO_SCOPE("MaskedReader");
          // Hold `SharedRef` only while reading the buffer into `MaskedReader`,
          // releasing it before decoding or invoking `alloc_dest`.
          auto reader = get_backing_reader();
          if (ABSL_PREDICT_FALSE(!reader->ok())) {
            return reader->status().ok() ? absl::FailedPreconditionError(
                                               "ArrayRecordReader is closed")
                                         : reader->status();
          }
          masked_reader = MaskedReader(
              reader->NewReader((*state_->chunk_offsets)[first_chunk], buf_len),
              buf_len);
        }
        for (size_t k = buf_begin; k < buf_end; ++k) {
          const uint64_t chunk_idx = chunk_refs[k].chunk_idx;
          AR_ENDO_SCOPE("ChunkReader+ChunkDecoder");
          masked_reader.Seek((*state_->chunk_offsets)[chunk_idx]);
          Chunk chunk;
          absl::Status chunk_status = ReadChunkFromReader(
              masked_reader, chunk, state_->options.verify_checksum());
          if (ABSL_PREDICT_FALSE(!chunk_status.ok())) {
            return chunk_status;
          }
          ChunkDecoder decoder;
          if (ABSL_PREDICT_FALSE(!decoder.Decode(chunk))) {
            return decoder.status();
          }
          for (size_t e = chunk_refs[k].chunk_begin_eidx;
               e < chunk_refs[k + 1].chunk_begin_eidx; ++e) {
            const IndexEntry& entry = entries[e];
            decoder.SetIndex(entry.inner_record_index);
            absl::string_view record;
            if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
              return decoder.status();
            }
            absl::StatusOr<char*> dest =
                alloc_dest(entry.indices_index, record.size());
            if (ABSL_PREDICT_FALSE(!dest.ok())) {
              return dest.status();
            }
            if (!record.empty()) {
              std::memcpy(*dest, record.data(), record.size());
            }
          }
          if (ABSL_PREDICT_FALSE(!decoder.Close())) {
            return decoder.status();
          }
        }
        return absl::OkStatus();
      });
}

namespace {

absl::Status ReadRecordFromDecoder(ChunkDecoder& decoder, absl::Cord& record) {
  if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
    return decoder.status();
  }
  return absl::OkStatus();
}

absl::Status ReadRecordFromDecoder(ChunkDecoder& decoder, std::string& record) {
  if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record))) {
    return decoder.status();
  }
  return absl::OkStatus();
}

absl::Status ReadRecordFromDecoder(
    ChunkDecoder& decoder,
    absl::FunctionRef<absl::StatusOr<char*>(size_t)> alloc_dest) {
  absl::string_view record_view;
  if (ABSL_PREDICT_FALSE(!decoder.ReadRecord(record_view))) {
    return decoder.status();
  }
  absl::StatusOr<char*> dest = alloc_dest(record_view.size());
  if (ABSL_PREDICT_FALSE(!dest.ok())) {
    return dest.status();
  }
  if (!record_view.empty()) {
    std::memcpy(*dest, record_view.data(), record_view.size());
  }
  return absl::OkStatus();
}

template <typename OutputT>
absl::Status ReadRecordWithIndexImpl(
    const ArrayRecordReaderBase& self,
    TriStatePtr<riegeli::Reader>::SharedRef backing_reader,
    uint64_t num_records, uint64_t record_group_size, uint64_t num_chunks,
    bool verify_checksum, uint64_t record_index, OutputT&& record) {
  if (ABSL_PREDICT_FALSE(record_index >= num_records)) {
    return OutOfRangeError("index %d out of bound %d", record_index,
                           num_records);
  }
  if (ABSL_PREDICT_FALSE(record_group_size == 0)) {
    return InvalidArgumentError("record_group_size cannot be zero");
  }
  const uint64_t chunk_idx = record_index / record_group_size;
  if (ABSL_PREDICT_FALSE(chunk_idx >= num_chunks)) {
    return OutOfRangeError("chunk_idx %d out of bound %d", chunk_idx,
                           num_chunks);
  }
  const uint64_t chunk_start = self.ChunkStartOffset(chunk_idx);
  const uint64_t chunk_end = self.ChunkEndOffset(chunk_idx);
  if (ABSL_PREDICT_FALSE(chunk_end <= chunk_start)) {
    return InvalidArgumentError("Invalid chunk range [%d, %d) for chunk %d",
                                chunk_start, chunk_end, chunk_idx);
  }
  if (ABSL_PREDICT_TRUE(record_group_size == 1)) {
    return ReadSingleRecordChunk(std::move(backing_reader), chunk_start,
                                 chunk_end - chunk_start, verify_checksum,
                                 std::forward<OutputT>(record));
  }
  if (ABSL_PREDICT_FALSE(!backing_reader->ok())) {
    return backing_reader->status().ok()
               ? absl::FailedPreconditionError("ArrayRecordReader is closed")
               : backing_reader->status();
  }
  ChunkDecoder decoder =
      ReadChunk(*backing_reader, chunk_start, chunk_end - chunk_start,
                /*chunk_length=*/nullptr, verify_checksum);
  // Release `SharedRef` before decoding/allocating output buffers.
  backing_reader = TriStatePtr<riegeli::Reader>::SharedRef(nullptr);
  if (ABSL_PREDICT_FALSE(!decoder.ok())) {
    return decoder.status();
  }
  const uint64_t local_idx = record_index - chunk_idx * record_group_size;
  if (ABSL_PREDICT_FALSE(local_idx >= decoder.num_records())) {
    return OutOfRangeError("local index %d out of bound %d", local_idx,
                           decoder.num_records());
  }
  decoder.SetIndex(local_idx);
  absl::Status read_status =
      ReadRecordFromDecoder(decoder, std::forward<OutputT>(record));
  if (ABSL_PREDICT_FALSE(!read_status.ok())) {
    return read_status;
  }
  if (ABSL_PREDICT_FALSE(!decoder.Close())) {
    return decoder.status();
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ArrayRecordReaderBase::ReadRecordWithIndex(
    uint64_t record_index, absl::Cord& record) const {
  if (ABSL_PREDICT_FALSE(!ok())) {
    return status();
  }
  return ReadRecordWithIndexImpl(*this, get_backing_reader(),
                                 state_->num_records, state_->record_group_size,
                                 state_->chunk_offsets->size(),
                                 state_->options.verify_checksum(),
                                 record_index, record);
}

absl::Status ArrayRecordReaderBase::ReadRecordWithIndex(
    uint64_t record_index, std::string& record) const {
  if (ABSL_PREDICT_FALSE(!ok())) {
    return status();
  }
  return ReadRecordWithIndexImpl(*this, get_backing_reader(),
                                 state_->num_records, state_->record_group_size,
                                 state_->chunk_offsets->size(),
                                 state_->options.verify_checksum(),
                                 record_index, record);
}

absl::Status ArrayRecordReaderBase::ReadRecordWithIndex(
    uint64_t record_index,
    absl::FunctionRef<absl::StatusOr<char*>(size_t)> alloc_dest) const {
  if (ABSL_PREDICT_FALSE(!ok())) {
    return status();
  }
  return ReadRecordWithIndexImpl(*this, get_backing_reader(),
                                 state_->num_records, state_->record_group_size,
                                 state_->chunk_offsets->size(),
                                 state_->options.verify_checksum(),
                                 record_index, alloc_dest);
}

uint64_t ArrayRecordReaderBase::NumRecords() const {
  if (!ok()) {
    return 0;
  }
  return state_->num_records;
}

uint64_t ArrayRecordReaderBase::RecordGroupSize() const {
  if (!ok()) {
    return 0;
  }
  return state_->record_group_size;
}

uint64_t ArrayRecordReaderBase::RecordIndex() const {
  if (!ok()) {
    return 0;
  }
  return state_->record_idx;
}

bool ArrayRecordReaderBase::SeekRecord(uint64_t record_index) {
  if (!ok()) {
    return false;
  }
  state_->record_idx = std::min<uint64_t>(record_index, state_->num_records);
  return true;
}

bool ArrayRecordReaderBase::ReadRecord(google::protobuf::MessageLite* record) {
  absl::string_view result_view;
  if (!ReadRecord(&result_view)) {
    return false;
  }
  return record->ParsePartialFromString(result_view.data());
}

bool ArrayRecordReaderBase::ReadRecord(absl::string_view* record) {
  if (!ok() || state_->record_idx == state_->num_records) {
    return false;
  }
  if (ABSL_PREDICT_FALSE(state_->record_group_size == 0)) {
    Fail(InvalidArgumentError("record_group_size cannot be zero"));
    return false;
  }
  uint64_t chunk_idx = state_->record_idx / state_->record_group_size;
  // A corrupted footer can declare more records than its chunks hold.
  if (chunk_idx >= state_->chunk_offsets->size()) {
    Fail(OutOfRangeError("chunk_idx %d out of bound %d", chunk_idx,
                         state_->chunk_offsets->size()));
    return false;
  }
  uint64_t buffer_idx = chunk_idx / state_->chunk_group_size;
  uint64_t local_chunk_idx = chunk_idx - buffer_idx * state_->chunk_group_size;
  uint64_t local_record_idx =
      state_->record_idx - chunk_idx * state_->record_group_size;

  if (buffer_idx != state_->buffer_idx) {
    if (!ReadAheadFromBuffer(buffer_idx)) {
      return false;
    }
  }
  auto& decoder = state_->current_decoders[local_chunk_idx];
  if (!decoder.ok()) {
    Fail(decoder.status());
    return false;
  }
  if (decoder.index() != local_record_idx) {
    decoder.SetIndex(local_record_idx);
  }
  if (!decoder.ReadRecord(*record)) {
    Fail(decoder.status());
    return false;
  }
  state_->record_idx++;

  return true;
}

bool ArrayRecordReaderBase::ReadAheadFromBuffer(uint64_t buffer_idx) {
  uint64_t max_parallelism = state_->options.max_parallelism().value();
  if (!state_->pool || max_parallelism == 0) {
    std::vector<ChunkDecoder> decoders;
    decoders.reserve(state_->chunk_group_size);
    uint64_t chunk_start = buffer_idx * state_->chunk_group_size;
    uint64_t chunk_end =
        std::min<uint64_t>(state_->chunk_offsets->size(),
                           (buffer_idx + 1) * state_->chunk_group_size);
    auto reader = get_backing_reader();
    for (uint64_t chunk_idx = chunk_start; chunk_idx < chunk_end; ++chunk_idx) {
      uint64_t chunk_offset = (*state_->chunk_offsets)[chunk_idx];
      uint64_t chunk_end_offset = state_->ChunkEndOffset(chunk_idx);
      decoders.push_back(ReadChunk(*reader, chunk_offset,
                                   chunk_end_offset - chunk_offset,
                                   /*chunk_length=*/nullptr,
                                   state_->options.verify_checksum()));
    }
    state_->buffer_idx = buffer_idx;
    state_->current_decoders = std::move(decoders);
    return true;
  }
  // Move forward until we reach the future for buffer_idx.
  while (!state_->future_decoders.empty() &&
         buffer_idx != state_->future_decoders.front().first) {
    state_->future_decoders.pop();
  }

  // Used for running one extra task in this thread.
  // Avoid naming this `current_task`, which collides with the macOS SDK's
  // `#define current_task() mach_task_self()` macro in <mach/mach_init.h>.
  std::function<void()> current_buffer_task = []{};

  while (state_->future_decoders.size() < max_parallelism) {
    uint64_t buffer_to_add = buffer_idx + state_->future_decoders.size();
    if (buffer_to_add * state_->chunk_group_size >=
        state_->chunk_offsets->size()) {
      break;
    }
    // Although our internal ThreadPool takes absl::AnyInvocable which is
    // movable, OSS ThreadPool only takes std::function which requires all the
    // captures to be copyable. Therefore we must wrap the promise in a
    // shared_ptr to copy it over to the scheduled task.
    auto decoder_promise =
        std::make_shared<std::promise<std::vector<ChunkDecoder>>>();
    state_->future_decoders.push(
        {buffer_to_add, decoder_promise->get_future()});
    auto reader = get_backing_reader();
    std::vector<uint64_t> chunk_offsets;
    chunk_offsets.reserve(state_->chunk_group_size);
    uint64_t chunk_start = buffer_to_add * state_->chunk_group_size;
    uint64_t chunk_end =
        std::min<uint64_t>(state_->chunk_offsets->size(),
                           (buffer_to_add + 1) * state_->chunk_group_size);
    for (uint64_t chunk_idx = chunk_start; chunk_idx < chunk_end; ++chunk_idx) {
      chunk_offsets.push_back((*state_->chunk_offsets)[chunk_idx]);
    }
    uint64_t buffer_len =
        state_->ChunkEndOffset(chunk_end - 1) - chunk_offsets[0];

    const bool verify_checksum = state_->options.verify_checksum();
    auto task = [reader, decoder_promise, chunk_offsets, buffer_to_add,
                 buffer_len, verify_checksum]() mutable {
      AR_ENDO_JOB("ArrayRecordReaderBase::ReadAheadFromBuffer",
                  absl::StrCat("buffer_idx: ", buffer_to_add,
                               " buffer_len: ", buffer_len));
      std::vector<ChunkDecoder> decoders(chunk_offsets.size());
      if (!reader->ok()) {
        for (auto& decoder : decoders) {
          decoder.Fail(reader->status());
        }
        decoder_promise->set_value(std::move(decoders));
        return;
      }
      MaskedReader masked_reader(riegeli::kClosed);
      {
        AR_ENDO_SCOPE("MaskedReader");
        masked_reader = MaskedReader(
            reader->NewReader(chunk_offsets.front(), buffer_len), buffer_len);
      }
      if (!masked_reader.ok()) {
        for (auto& decoder : decoders) {
          decoder.Fail(masked_reader.status());
        }
        decoder_promise->set_value(std::move(decoders));
        return;
      }
      {
        AR_ENDO_SCOPE("ChunkReader+ChunkDecoder");
        for (auto local_chunk_idx : IndicesOf(chunk_offsets)) {
          masked_reader.Seek(chunk_offsets[local_chunk_idx]);
          Chunk chunk;
          absl::Status chunk_status =
              ReadChunkFromReader(masked_reader, chunk, verify_checksum);
          if (!chunk_status.ok()) {
            decoders[local_chunk_idx].Fail(std::move(chunk_status));
            continue;
          }
          decoders[local_chunk_idx].Decode(chunk);
        }
      }
      decoder_promise->set_value(std::move(decoders));
    };
    if (buffer_to_add == buffer_idx) {
      current_buffer_task = task;
    } else {
      state_->pool->Schedule(task);
    }
  }
  current_buffer_task();
  if (state_->future_decoders.front().first != buffer_idx) {
    Fail(InternalError(
        "state_->future_decoders.front().first %d should match buffer_idx %d",
        state_->future_decoders.front().first, buffer_idx));
    return false;
  }
  {
    AR_ENDO_JOB("ArrayRecordReaderBase::ReadAheadFromBuffer GetFuture",
                absl::StrCat("buffer_idx: ", buffer_idx));
    state_->buffer_idx = buffer_idx;
    state_->current_decoders = state_->future_decoders.front().second.get();
    state_->future_decoders.pop();
  }

  return true;
}

std::optional<std::string> ArrayRecordReaderBase::WriterOptionsString() const {
  return state_->writer_options;
}

}  // namespace array_record
