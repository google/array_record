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

#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "cpp/array_record_reader.h"
#include "cpp/array_record_writer.h"
#include "cpp/thread_pool.h"
#include "python/gcs_client.h"
#include "google/cloud/options.h"
#include "google/cloud/storage/client.h"
#include "google/cloud/storage/download_options.h"
#include "google/cloud/storage/grpc_plugin.h"
#include "pybind11/gil.h"
#include "pybind11/pybind11.h"
#include "pybind11/pytypes.h"
#include "pybind11/stl.h"
#include "riegeli/base/initializer.h"
#include "riegeli/base/maker.h"
#include "riegeli/bytes/fd_reader.h"
#include "riegeli/bytes/fd_writer.h"
#include "riegeli/gcs/gcs_object.h"
#include "riegeli/gcs/gcs_reader.h"

namespace py = pybind11;

namespace {

// Returns true if `ARRAY_RECORD_GCS_TRANSPORT` selects gRPC. The value is
// case-insensitive. Unset, empty or `http` selects HTTP. Throws
// `std::invalid_argument` (`ValueError` in Python) for any other value.
//
// With `grpc`, an HTTP emulator (CLOUD_STORAGE_EMULATOR_ENDPOINT or
// CLOUD_STORAGE_TESTBENCH_ENDPOINT) still selects HTTP, unless
// CLOUD_STORAGE_EXPERIMENTAL_GRPC_TESTBENCH_ENDPOINT is also set and not
// empty. Only that variable changes the gRPC endpoint, so otherwise the reads
// would go to production GCS instead of the emulator.
bool UseGrpcTransport() {
  const char* transport = std::getenv("ARRAY_RECORD_GCS_TRANSPORT");
  if (transport == nullptr) return false;
  const std::string value = absl::AsciiStrToLower(transport);
  if (value.empty() || value == "http") return false;
  if (value == "grpc") {
    const bool http_emulator =
        std::getenv("CLOUD_STORAGE_EMULATOR_ENDPOINT") != nullptr ||
        std::getenv("CLOUD_STORAGE_TESTBENCH_ENDPOINT") != nullptr;
    // google-cloud-cpp ignores an empty gRPC testbench endpoint.
    const char* grpc_testbench =
        std::getenv("CLOUD_STORAGE_EXPERIMENTAL_GRPC_TESTBENCH_ENDPOINT");
    return !http_emulator ||
           (grpc_testbench != nullptr && grpc_testbench[0] != '\0');
  }
  throw std::invalid_argument(absl::StrFormat(
      "Invalid ARRAY_RECORD_GCS_TRANSPORT value \"%s\". Expected \"http\" or "
      "\"grpc\".",
      transport));
}

// The process-wide gRPC client, and the process that created it.
struct SharedGrpcClient {
  pid_t pid;
  google::cloud::storage::Client client;
};

// Throws because the gRPC client created in process `client_pid` is used in a
// child of it created by fork().
[[noreturn]] void ThrowGrpcClientUsedAfterFork(pid_t client_pid) {
  throw std::runtime_error(absl::StrFormat(
      "ArrayRecordReader can't use gs:// paths with "
      "ARRAY_RECORD_GCS_TRANSPORT=grpc in a process created by fork() after "
      "the gRPC client was created (in process %d). Start workers with the "
      "\"spawn\" or \"forkserver\" method, or use the HTTP transport.",
      client_pid));
}

// Returns the gRPC client that all readers share when
// ARRAY_RECORD_GCS_TRANSPORT=grpc.
//
// HTTP is the default, with a new client per reader (see `MakeGcsClient()`).
// The shared gRPC client cuts connections, file descriptors and memory, and in
// our Grain benchmarks it also shortened the time to first batch and raised
// throughput. A client per reader would duplicate each channel's local
// subchannel pool (GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL), its background threads
// and its metadata zone lookup.
//
// The client keeps google-cloud-cpp's default channel count: 1 on DirectPath,
// max(4, hardware threads) elsewhere. It turns off gRPC metrics export. Without
// that, every process opens its own monitoring.googleapis.com connection, and
// the export fails without extra IAM permissions.
//
// Limitations:
// - Reads go over DirectPath only from a Compute Engine VM with an attached
//   service account, in the bucket's region (or one of its regions), with
//   egress to the DirectPath IP ranges. Otherwise they go over CloudPath.
// - The client is created on first use and reused for the life of the
//   process. gRPC doesn't work in a child created by fork() after that, so
//   using a gs:// reader in such a child throws `std::runtime_error`, whether
//   the reader was opened before or after the fork. Start workers with the
//   "spawn" or "forkserver" method instead.
const SharedGrpcClient& GetSharedGrpcClient() {
  // Never destroyed, because readers can outlive static destruction.
  static const SharedGrpcClient* const kGrpcClient = new SharedGrpcClient{
      getpid(),
      google::cloud::storage::MakeGrpcClient(
          google::cloud::Options{}
              .set<
                  google::cloud::storage_experimental::EnableGrpcMetricsOption>(
                  false))};
  if (kGrpcClient->pid != getpid()) {
    ThrowGrpcClientUsedAfterFork(kGrpcClient->pid);
  }
  return *kGrpcClient;
}

// An `ArrayRecordReader` for a `gs://` path. Remembers the process that
// created the shared gRPC client it uses, if any, so that using it in a forked
// child throws instead of stopping responding.
class GcsArrayRecordReader
    : public array_record::ArrayRecordReader<riegeli::GcsReader> {
 public:
  GcsArrayRecordReader(std::optional<pid_t> grpc_client_pid,
                       riegeli::Initializer<riegeli::GcsReader> src,
                       Options options, array_record::ARThreadPool* pool)
      : ArrayRecordReader(std::move(src), std::move(options), pool),
        grpc_client_pid_(grpc_client_pid) {
    // `ArrayRecordReader` reads through the main reader only while it opens,
    // and then reads through `NewReader()`. The main reader's gRPC stream
    // would stay open until `close()`, because it stops reading before the
    // stream's status. Off DirectPath, all streams can share one channel,
    // which allows 100 concurrent streams, so readers would stop responding
    // once about 100 are open. Close the stream now. Check the main reader
    // rather than `ok()`, so that a reader that failed to open (for example on
    // a corrupt object) doesn't keep its stream either.
    if (grpc_client_pid_.has_value()) {
      array_record::TriStatePtr<riegeli::Reader>::SharedRef backing =
          get_backing_reader();
      if (backing->ok()) {
        static_cast<riegeli::GcsReader&>(*backing).src().Close();
      }
    }
  }

  // Throws `std::runtime_error` if the reader uses the shared gRPC client and
  // this process was created by fork() after the client was created.
  void CheckUsableInThisProcess() const {
    if (grpc_client_pid_.has_value() && *grpc_client_pid_ != getpid()) {
      ThrowGrpcClientUsedAfterFork(*grpc_client_pid_);
    }
  }

 private:
  std::optional<pid_t> grpc_client_pid_;
};

// Throws `std::runtime_error` if `reader` can't do IO in this process. See
// `GcsArrayRecordReader::CheckUsableInThisProcess()`.
void CheckUsableInThisProcess(
    const array_record::ArrayRecordReaderBase& reader) {
  const auto* gcs_reader = dynamic_cast<const GcsArrayRecordReader*>(&reader);
  if (gcs_reader != nullptr) gcs_reader->CheckUsableInThisProcess();
}

// Synchronizes concurrent Python reads and `close()` around an
// `ArrayRecordReaderBase`. Because `riegeli::Object`'s status state is
// non-atomic, `Close()` must not overlap with any thread reading `ok()`,
// `status()`, `NumRecords()`, etc., while `Close()` must still release the GIL
// while waiting for in-flight reads to finish (since those reads briefly
// re-acquire the GIL to allocate `PyBytes`).
class PyArrayRecordReader {
 public:
  explicit PyArrayRecordReader(
      std::unique_ptr<array_record::ArrayRecordReaderBase> reader)
      : reader_(std::move(reader)) {}

  PyArrayRecordReader(const PyArrayRecordReader&) = delete;
  PyArrayRecordReader& operator=(const PyArrayRecordReader&) = delete;

  class OpGuard {
   public:
    OpGuard(PyArrayRecordReader* parent, bool active)
        : parent_(parent), active_(active) {}
    OpGuard(const OpGuard&) = delete;
    OpGuard& operator=(const OpGuard&) = delete;
    OpGuard(OpGuard&& other) noexcept
        : parent_(other.parent_), active_(other.active_) {
      other.active_ = false;
    }
    ~OpGuard() {
      if (active_) {
        absl::MutexLock lock(&parent_->mu_);
        --parent_->active_ops_;
      }
    }

    bool active() const { return active_; }

   private:
    PyArrayRecordReader* parent_;
    bool active_;
  };

  OpGuard TryBeginOp() {
    absl::MutexLock lock(&mu_);
    if (closing_) {
      return OpGuard(this, false);
    }
    ++active_ops_;
    return OpGuard(this, true);
  }

  array_record::ArrayRecordReaderBase& reader() { return *reader_; }
  const array_record::ArrayRecordReaderBase& reader() const { return *reader_; }

  void CheckUsableInThisProcess() const { ::CheckUsableInThisProcess(*reader_); }

  void Close() {
    absl::Status close_status;
    {
      py::gil_scoped_release scoped_release;
      bool do_close = false;
      {
        absl::MutexLock lock(&mu_);
        if (!closing_) {
          closing_ = true;
          do_close = true;
          mu_.Await(absl::Condition(
              +[](int32_t* n) { return *n == 0; }, &active_ops_));
        } else {
          mu_.Await(absl::Condition(&closed_));
          close_status = close_status_;
        }
      }
      if (do_close) {
        const bool ok = reader_->Close();
        close_status = ok ? absl::OkStatus() : reader_->status();
        absl::MutexLock lock(&mu_);
        close_status_ = close_status;
        closed_ = true;
      }
    }
    if (!close_status.ok()) {
      throw std::runtime_error(std::string(close_status.message()));
    }
  }

 private:
  std::unique_ptr<array_record::ArrayRecordReaderBase> reader_;
  mutable absl::Mutex mu_;
  bool closing_ ABSL_GUARDED_BY(mu_) = false;
  bool closed_ ABSL_GUARDED_BY(mu_) = false;
  int32_t active_ops_ ABSL_GUARDED_BY(mu_) = 0;
  absl::Status close_status_ ABSL_GUARDED_BY(mu_);
};

// Allocates a `PyBytesObject` of `size` bytes while briefly acquiring the GIL,
// returning its writable data pointer for off-GIL decompression/copy.
absl::StatusOr<char*> AllocPyBytesBuffer(PyObject*& py_obj, size_t size) {
  py::gil_scoped_acquire acquire;
  if (size > static_cast<size_t>(std::numeric_limits<Py_ssize_t>::max())) {
    return absl::ResourceExhaustedError("Record too large for Python bytes");
  }
  py_obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size));
  if (py_obj == nullptr) {
    PyErr_Clear();
    return absl::ResourceExhaustedError("Failed to allocate Python bytes");
  }
  return PyBytes_AS_STRING(py_obj);
}

// Reads a single record at `index` directly into a newly allocated `py::bytes`
// object, keeping the GIL released throughout I/O and decompression.
py::bytes ReadRecordToPyBytes(PyArrayRecordReader& self, uint64_t index,
                              bool out_of_range_as_index_err) {
  PyObject* py_obj = nullptr;
  absl::Status status;
  {
    py::gil_scoped_release scoped_release;
    auto guard = self.TryBeginOp();
    if (!guard.active()) {
      status = absl::FailedPreconditionError("Object closed");
    } else {
      status = self.reader().ReadRecordWithIndex(
          index, [&](size_t size) -> absl::StatusOr<char*> {
            return AllocPyBytesBuffer(py_obj, size);
          });
    }
  }
  if (!status.ok()) {
    Py_XDECREF(py_obj);
    if (out_of_range_as_index_err && absl::IsOutOfRange(status)) {
      throw std::out_of_range(std::string(status.message()));
    }
    throw std::runtime_error(std::string(status.message()));
  }
  if (py_obj == nullptr) {
    py_obj = PyBytes_FromStringAndSize("", 0);
    if (py_obj == nullptr) {
      throw py::error_already_set();
    }
  }
  return py::reinterpret_steal<py::bytes>(py_obj);
}

}  // namespace

PYBIND11_MODULE(array_record_module, m) {
  using array_record::ArrayRecordReaderBase;
  using array_record::ArrayRecordWriterBase;

  py::class_<ArrayRecordWriterBase>(m, "ArrayRecordWriter")
      .def(py::init([](const std::string& path, const std::string& options,
                       const py::kwargs& kwargs) -> ArrayRecordWriterBase* {
             auto status_or_option =
                 ArrayRecordWriterBase::Options::FromString(options);
             if (!status_or_option.ok()) {
               throw py::value_error(
                   std::string(status_or_option.status().message()));
             }
             riegeli::FdWriterBase::Options file_writer_options;
             file_writer_options.set_buffer_size(size_t{16} << 20);
             // Release the GIL because IO is time consuming.
             py::gil_scoped_release scoped_release;
             return new array_record::ArrayRecordWriter(
                 riegeli::Maker<riegeli::FdWriter>(
                     path, std::move(file_writer_options)),
                 status_or_option.value());
           }),
           py::arg("path"), py::arg("options") = "")
      .def("ok", &ArrayRecordWriterBase::ok)
      .def("close",
           [](ArrayRecordWriterBase& writer) {
             if (!writer.Close()) {
               throw std::runtime_error(std::string(writer.status().message()));
             }
           })
      .def("is_open", &ArrayRecordWriterBase::is_open)
      // We accept only py::bytes (and not unicode strings) since we expect
      // most users to store binary data (e.g. serialized protocol buffers).
      // We cannot know if a users wants to write+read unicode and forcing users
      // to encode() their unicode strings avoids accidental conversions.
      .def("write", [](ArrayRecordWriterBase& writer, py::bytes record) {
        if (!writer.WriteRecord(record)) {
          throw std::runtime_error(std::string(writer.status().message()));
        }
      });
  py::class_<PyArrayRecordReader>(m, "ArrayRecordReader")
      .def(py::init([](const std::string& path, const std::string& options,
                       const py::kwargs& kwargs) -> PyArrayRecordReader* {
             auto status_or_option =
                 ArrayRecordReaderBase::Options::FromString(options);
             if (!status_or_option.ok()) {
               throw py::value_error(
                   std::string(status_or_option.status().message()));
             }
             riegeli::FdReaderBase::Options file_reader_options;
             riegeli::GcsReader::Options gcs_reader_options;
             if (kwargs.contains("file_reader_buffer_size")) {
               auto file_reader_buffer_size =
                   kwargs["file_reader_buffer_size"].cast<int64_t>();
               file_reader_options.set_buffer_size(file_reader_buffer_size);
               gcs_reader_options.set_buffer_size(file_reader_buffer_size);
             }
             // Release the GIL because IO is time consuming.
             py::gil_scoped_release scoped_release;
             std::unique_ptr<ArrayRecordReaderBase> base_reader;
             if (absl::StartsWith(path, "gs://")) {
               const SharedGrpcClient* grpc_client =
                   UseGrpcTransport() ? &GetSharedGrpcClient() : nullptr;
               // The first request also gets the object size. It reads at
               // least the postscript, which Initialize() reads from it.
               base_reader = std::make_unique<GcsArrayRecordReader>(
                   grpc_client == nullptr
                       ? std::nullopt
                       : std::optional<pid_t>(grpc_client->pid),
                   riegeli::Maker<riegeli::GcsReader>(
                       grpc_client == nullptr ? array_record::MakeGcsClient()
                                              : grpc_client->client,
                       riegeli::GcsObject(path), std::move(gcs_reader_options),
                       google::cloud::storage::ReadLast(
                           status_or_option->tail_prefetch_bytes())),
                   status_or_option.value(),
                   array_record::ArrayRecordGlobalPool());
             } else {
               base_reader.reset(new array_record::ArrayRecordReader(
                   riegeli::Maker<riegeli::FdReader>(
                       path, std::move(file_reader_options)),
                   status_or_option.value(),
                   array_record::ArrayRecordGlobalPool()));
             }
             return new PyArrayRecordReader(std::move(base_reader));
           }),
           py::arg("path"), py::arg("options") = "", R"(
           ArrayRecordReader for fast sequential or random access.

           Args:
               path: File path to the input file.
               options: String with options for ArrayRecord. See syntax below.
           Kwargs:
               file_reader_buffer_size: Optional size of the buffer (in bytes)
                 for the underlying file (Riegeli) reader. The default buffer
                 size is 1 MiB.
               file_options: Optional file::Options to use for the underlying
                 file (Riegeli) reader.

           options ::= option? ("," option?)*
           option ::=
             "readahead_buffer_size" ":" readahead_buffer_size |
             "max_parallelism" ":" max_parallelism |
             "index_storage_option" ":" index_storage_option |
             "footer_prefetch_bytes" ":" footer_prefetch_bytes |
             "verify_checksum" ":" verify_checksum
           readahead_buffer_size ::= non-negative integer expressed as real with
             optional suffix [BkKMGTPE]. (Default 16MB). Set to 0 optimizes
             random access performance.
           max_parallelism ::= `auto` or non-negative integer. Each parallel
             thread owns its readhaed buffer with the size
             `readahead_buffer_size`.  (Default thread pool size) Set to 0
             optimizes random access performance.
           index_storage_option ::= `in_memory` or `offloaded`. Defaults to
             `in_memory`.
           footer_prefetch_bytes ::= `auto` or non-negative integer expressed as
             real with optional suffix [BkKMGTPE]. Defaults to 1MB when
             `index_storage_option` is `in_memory`, and 0 when `offloaded`.
             Values > 0 are only supported with
             `index_storage_option:in_memory`. The first read still covers
             the 64KB postscript with smaller values.
           verify_checksum ::= `true` or `false`. Defaults to `true`. When
             `false`, skips chunk payload data-hash verification across all
             read methods (chunk header hashes and postscript/footer checksums
             are always verified).

           The default option is optimized for sequential access. To optimize
           the random access performance, set the options to
           "readahead_buffer_size:0,max_parallelism:0".

           Google Cloud Storage:
             `path` can be a `gs://bucket/object` path. Only ArrayRecordReader
             supports `gs://` paths, ArrayRecordWriter doesn't. The environment
             variable `ARRAY_RECORD_GCS_TRANSPORT` selects the transport:
             `http` (default) or `grpc`, case-insensitive. Unset or empty means
             `http`. Any other value raises ValueError. With `http`, each reader
             has its own client. With `grpc`, all readers in the process share
             one gRPC client, which uses fewer connections and file
             descriptors.

             Reads go over DirectPath only from a Compute Engine VM with an
             attached service account, in the bucket's region, with egress to
             the DirectPath IP ranges. Otherwise they go over CloudPath. With
             `grpc`, an HTTP emulator
             (`CLOUD_STORAGE_EMULATOR_ENDPOINT`) still selects HTTP unless
             `CLOUD_STORAGE_EXPERIMENTAL_GRPC_TESTBENCH_ENDPOINT` is also set
             and not empty.

             The gRPC client can't be used in a process created by fork() after
             the client was created. Opening a `gs://` reader there raises
             RuntimeError, and so do seek(), read() and read_all() on a `gs://`
             reader opened before the fork. Start workers with the "spawn" or
             "forkserver" method instead.
           )")
      .def("ok",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() && self.reader().ok();
           })
      .def("close", [](PyArrayRecordReader& self) { self.Close(); })
      .def("is_open",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() && self.reader().is_open();
           })
      .def("num_records",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() ? self.reader().NumRecords() : uint64_t{0};
           })
      .def("record_group_size",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() ? self.reader().RecordGroupSize()
                                   : uint64_t{0};
           })
      .def("__len__",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() ? self.reader().NumRecords() : uint64_t{0};
           })
      .def("__getitem__",
           [](PyArrayRecordReader& self, int64_t index) {
             self.CheckUsableInThisProcess();
             if (index < 0) {
               auto guard = self.TryBeginOp();
               const uint64_t num_records =
                   guard.active() ? self.reader().NumRecords() : uint64_t{0};
               throw std::out_of_range(
                   absl::StrFormat("Index %d is out of range of [0, %d)", index,
                                   num_records));
             }
             return ReadRecordToPyBytes(self, static_cast<uint64_t>(index),
                                        /*out_of_range_as_index_err=*/true);
           })
      .def("record_index",
           [](PyArrayRecordReader& self) {
             auto guard = self.TryBeginOp();
             return guard.active() ? self.reader().RecordIndex() : uint64_t{0};
           })
      .def("writer_options_string",
           [](const PyArrayRecordReader& self) {
             return self.reader().WriterOptionsString();
           })
      .def("seek",
           [](PyArrayRecordReader& self, int64_t record_index) {
             self.CheckUsableInThisProcess();
             auto guard = self.TryBeginOp();
             if (!guard.active()) {
               throw std::runtime_error("Object closed");
             }
             if (!self.reader().SeekRecord(record_index)) {
               throw std::runtime_error(
                   std::string(self.reader().status().message()));
             }
           })
      // See write() for why this returns py::bytes.
      .def("read",
           [](PyArrayRecordReader& self) {
             self.CheckUsableInThisProcess();
             auto guard = self.TryBeginOp();
             if (!guard.active()) {
               throw std::runtime_error("Object closed");
             }
             absl::string_view string_view;
             if (!self.reader().ReadRecord(&string_view)) {
               if (self.reader().ok()) {
                 throw std::out_of_range(
                     absl::StrFormat("Out of range of num_records: %d",
                                     self.reader().NumRecords()));
               }
               throw std::runtime_error(
                   std::string(self.reader().status().message()));
             }
             return py::bytes(string_view);
           })
      .def("read",
           [](PyArrayRecordReader& self, std::vector<uint64_t> indices) {
             self.CheckUsableInThisProcess();
             if (indices.size() == 1) {
               py::bytes py_record = ReadRecordToPyBytes(
                   self, indices[0], /*out_of_range_as_index_err=*/false);
               py::list output(1);
               PyList_SET_ITEM(output.ptr(), 0, py_record.release().ptr());
               return output;
             }
             if (indices.empty()) {
               auto guard = self.TryBeginOp();
               if (!guard.active()) {
                 throw std::runtime_error("Object closed");
               }
               if (!self.reader().ok()) {
                 throw std::runtime_error(
                     std::string(self.reader().status().message()));
               }
               return py::list(0);
             }
             std::vector<PyObject*> py_objs(indices.size(), nullptr);
             absl::Status status;
             {
               py::gil_scoped_release scoped_release;
               auto guard = self.TryBeginOp();
               if (!guard.active()) {
                 status = absl::FailedPreconditionError("Object closed");
               } else {
                 status = self.reader().ParallelReadRecordsWithIndices(
                     indices,
                     [&](uint64_t indices_index,
                         size_t size) -> absl::StatusOr<char*> {
                       return AllocPyBytesBuffer(py_objs[indices_index], size);
                     });
               }
             }
             if (!status.ok()) {
               for (PyObject* obj : py_objs) {
                 Py_XDECREF(obj);
               }
               throw std::runtime_error(std::string(status.message()));
             }
             py::list output(indices.size());
             for (size_t i = 0; i < py_objs.size(); ++i) {
               PyObject* obj = py_objs[i];
               if (obj == nullptr) {
                 obj = PyBytes_FromStringAndSize("", 0);
                 if (obj == nullptr) {
                   for (size_t j = i + 1; j < py_objs.size(); ++j) {
                     Py_XDECREF(py_objs[j]);
                   }
                   throw py::error_already_set();
                 }
               }
               PyList_SET_ITEM(output.ptr(), static_cast<Py_ssize_t>(i), obj);
             }
             return output;
           })
      .def("read",
           [](PyArrayRecordReader& self, int32_t begin, int32_t end) {
             self.CheckUsableInThisProcess();
             auto guard = self.TryBeginOp();
             if (!guard.active()) {
               throw std::runtime_error("Object closed");
             }
             if (!self.reader().ok()) {
               throw std::runtime_error(
                   std::string(self.reader().status().message()));
             }
             int32_t range_begin = begin, range_end = end;
             const uint64_t num_records = self.reader().NumRecords();
             if (range_begin < 0) {
               range_begin = num_records + range_begin;
             }
             if (range_end < 0) {
               range_end = num_records + range_end;
             }
             if (range_begin > num_records || range_begin < 0 ||
                 range_end > num_records || range_end < 0 ||
                 range_end <= range_begin) {
               throw std::out_of_range(
                   absl::StrFormat("[%d, %d) is of range of [0, %d)", begin,
                                   end, num_records));
             }
             int32_t num_to_read = range_end - range_begin;
             std::vector<std::string> staging(num_to_read);
             py::list output(num_to_read);
             {
               py::gil_scoped_release scoped_release;
               auto status = self.reader().ParallelReadRecordsInRange(
                   range_begin, range_end,
                   [&](uint64_t index,
                       absl::string_view record_data) -> absl::Status {
                     staging[index - range_begin] = record_data;
                     return absl::OkStatus();
                   });
               if (!status.ok()) {
                 throw std::runtime_error(std::string(status.message()));
               }
             }
             // TODO(fchern): Can we write the data directly to the output
             // list in our Parallel loop?
             ssize_t index = 0;
             for (const auto& record : staging) {
               auto py_record = py::bytes(record);
               PyList_SET_ITEM(output.ptr(), index++,
                               py_record.release().ptr());
             }
             return output;
           })
      .def("read_all", [](PyArrayRecordReader& self) {
        self.CheckUsableInThisProcess();
        auto guard = self.TryBeginOp();
        if (!guard.active()) {
          throw std::runtime_error("Object closed");
        }
        if (!self.reader().ok()) {
          throw std::runtime_error(
              std::string(self.reader().status().message()));
        }
        const uint64_t num_records = self.reader().NumRecords();
        std::vector<std::string> staging(num_records);
        py::list output(num_records);
        {
          py::gil_scoped_release scoped_release;
          auto status = self.reader().ParallelReadRecords(
              [&](uint64_t index,
                  absl::string_view record_data) -> absl::Status {
                staging[index] = record_data;
                return absl::OkStatus();
              });
          if (!status.ok()) {
            throw std::runtime_error(std::string(status.message()));
          }
        }
        // TODO(fchern): Can we write the data directly to the output
        // list in our Parallel loop?
        ssize_t index = 0;
        for (const auto& record : staging) {
          auto py_record = py::bytes(record);
          PyList_SET_ITEM(output.ptr(), index++, py_record.release().ptr());
        }
        return output;
      });
}
