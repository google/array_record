# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""array_record_data_source module.

Warning: this is an experimental module. The interface might change in the
future without backwards compatibility.

Data source is an abstraction that is responsible for retrieving data records
from storage backend in ML workloads (e.g. a set of files, a database). It
implements a simple Python interface to query ArrayRecord files:

```
class RandomAccessDataSource(Protocol, Generic[T]):

  def __len__(self) -> int:
    ...

  def __getitem__(self, record_key: SupportsIndex) -> T:
    ...

  def __getitems__(self, record_keys: Sequence[SupportsIndex]) -> Sequence[T]:
    ...
```
"""

import bisect
from concurrent import futures
import dataclasses
import hashlib
import itertools
import os
import pathlib
import re
import threading
import typing
from typing import Any, Callable, Iterator, List, Mapping, Optional, Protocol, Sequence, SupportsIndex, Tuple, TypeVar, Union

from absl import flags
from absl import logging
from etils import epath

from . import array_record_module

_PathLike = epath.PathLike

T = TypeVar("T")
_ARRAY_RECORD_READER_TYPE = array_record_module.ArrayRecordReader


@typing.runtime_checkable
class FileInstruction(Protocol):
  """Protocol with same interface as FileInstruction returned by TFDS.

  ArrayRecordDataSource would accept objects implementing this protocol without
  depending on TFDS.
  """

  filename: str
  skip: int
  take: int
  examples_in_shard: int


PathLikeOrFileInstruction = Union[_PathLike, FileInstruction]
ArrayRecordDataSourcePaths = Union[
    PathLikeOrFileInstruction, Sequence[PathLikeOrFileInstruction]
]


# TODO(jolesiak): Decide what to do with these flags, e.g., remove them (could
# be appropriate if we decide to use asyncio) or move them somewhere else and
# pass the number of threads as an argument. For now, since we experiment, it's
# convenient to have them.
_GRAIN_NUM_THREADS_COMPUTING_NUM_RECORDS = flags.DEFINE_integer(
    "grain_num_threads_computing_num_records",
    64,
    (
        "The number of threads used to fetch file instructions (i.e., the max"
        " number of Array Record files opened while calculating the total"
        " number of records)."
    ),
)
_GRAIN_NUM_THREADS_FETCHING_RECORDS = flags.DEFINE_integer(
    "grain_num_threads_fetching_records",
    64,
    (
        "The number of threads used to fetch records from Array Record files. "
        "(i.e., the max number of Array Record files opened while fetching "
        "records)."
    ),
)
# TODO(nithintati): Remove once no launch configs set this flag.
_ARRAY_RECORD_READER_POOL_SIZE = flags.DEFINE_integer(
    "array_record_reader_pool_size",
    None,
    (
        "DEPRECATED: Has no effect. ArrayRecordDataSource shares a single"
        " thread-safe reader per shard."
    ),
)
_GRAIN_REUSE_GCS_READERS = flags.DEFINE_bool(
    "grain_reuse_gcs_readers",
    False,
    (
        "Reuse the readers opened for gs:// files while counting records"
        " instead of opening each file again on first read. Each kept reader"
        " holds its index, GCS client and about 3 file descriptors (see"
        " RLIMIT_NOFILE) until the data source is closed or garbage-collected,"
        " also for files this process never reads."
    ),
)


def _run_in_parallel(
    function: Callable[..., T],
    list_of_kwargs_to_function: Sequence[Mapping[str, Any]],
    num_workers: int,
) -> List[T]:
  """Runs `function` in parallel threads with given keyword arguments.

  This is useful for performing IO in parallel. CPU bound functions will likely
  not be faster.

  Args:
    function: The function to execute in parallel.
    list_of_kwargs_to_function: A list of dicts mapping from string to argument
      value. These will be passed into `function` as kwargs.
    num_workers: Number of threads in the thread pool.

  Returns:
    list of return values from function, in the same order as the arguments in
    list_of_kwargs_to_function.
  """
  if num_workers < 1:
    raise ValueError("num_workers must be >=1 for parallelism.")

  thread_futures = []
  with futures.ThreadPoolExecutor(num_workers) as executor:
    for kwargs in list_of_kwargs_to_function:
      future = executor.submit(function, **kwargs)
      thread_futures.append(future)
    futures_as_completed = futures.as_completed(thread_futures)
    for completed_future in futures_as_completed:
      if completed_future.exception():
        # Cancel all remaining futures, if possible. In Python>3.8, you can call
        # `executor.shutdown(cancel_futures=True)`.
        for remaining_future in thread_futures:
          remaining_future.cancel()
        raise completed_future.exception()  # pyrefly: ignore[bad-raise]
  return [future.result() for future in thread_futures]


@dataclasses.dataclass(frozen=True)
class _ReadInstruction:
  """Internal class used to keep track of files and records to read from them."""

  filename: str
  start: int
  end: int
  num_records: int = dataclasses.field(init=False)

  def __post_init__(self):
    object.__setattr__(self, "num_records", self.end - self.start)


def _is_gcs_path(path: _PathLike) -> bool:
  return os.fspath(path).startswith("gs://")


def _has_nonzero_readahead(reader_options_string: str) -> bool:
  """Returns True if reader options override readahead_buffer_size to >0."""
  for opt in reader_options_string.split(","):
    if opt.startswith("readahead_buffer_size:"):
      if opt.split(":", 1)[1].strip() != "0":
        return True
  return False


def _get_read_instructions(
    paths: Sequence[PathLikeOrFileInstruction],
    readers: list[Any] | None = None,
    reader_options_string: str = "",
) -> Sequence[_ReadInstruction]:
  """Constructs ReadInstructions for given paths.

  Opening a gs:// file is expensive. If `readers` is given, readers opened for
  gs:// paths are kept in it at the path's index so that reads can reuse them.
  All other readers are closed.

  Args:
    paths: The paths to read.
    readers: A list with one slot per path that receives the kept readers, or
      None to close every reader.
    reader_options_string: Options for the kept readers.

  Returns:
    One ReadInstruction per path.
  """

  def get_read_instruction(
      idx: int, path: PathLikeOrFileInstruction
  ) -> _ReadInstruction:
    if isinstance(path, FileInstruction):
      start = path.skip
      end = path.skip + path.take
      path = os.fspath(path.filename)
    elif m := re.fullmatch(r"(.*)\[(\d+):(\d+)\]", os.fspath(path)):
      path = m.group(1)
      start = int(m.group(2))
      end = int(m.group(3))
    else:
      path = os.fspath(path)
      start = 0  # Using whole file.
      if readers is not None and _is_gcs_path(path):
        reader = _create_reader(path, reader_options_string)
        readers[idx] = reader  # Stored first, so a failure below closes it.
        _check_group_size(path, reader)
        end = reader.num_records()
      else:
        reader = array_record_module.ArrayRecordReader(path)
        end = reader.num_records()
        reader.close()
    return _ReadInstruction(path, start, end)

  num_threads = _get_flag_value(_GRAIN_NUM_THREADS_COMPUTING_NUM_RECORDS)
  num_workers = min(len(paths), num_threads)
  return _run_in_parallel(
      function=get_read_instruction,
      list_of_kwargs_to_function=[
          {"idx": idx, "path": path} for idx, path in enumerate(paths)
      ],
      num_workers=num_workers,
  )


def _create_reader(filename: _PathLike, additional_reader_options: str):
  """Returns an ArrayRecordReader for the given filename."""
  if any(
      opt.strip().startswith("readahead_buffer_size:")
      for opt in additional_reader_options.split(",")
  ):
    reader_options = additional_reader_options
  else:
    reader_options = f"readahead_buffer_size:0,{additional_reader_options}"
  reader = array_record_module.ArrayRecordReader(
      filename,
      options=reader_options,
      file_reader_buffer_size=32768,
  )
  if not reader.ok():
    # Opening doesn't raise on errors such as a missing file. close() does.
    reader.close()
  return reader


def _check_group_size(
    filename: _PathLike, reader: array_record_module.ArrayRecordReader
) -> None:
  """Logs an error if the group size of the underlying file is not 1."""
  options = reader.writer_options_string()
  # The ArrayRecord Python API does not include methods to parse the options.
  # We will likely move this to C++ soon. In the meantime, we just test if
  # 'group_size:1' is in the options string.
  # The string might be empty for old files written before October 2022.
  if not options:
    return
  group_size = re.search(r"group_size:(\d+),", options)
  if not group_size:
    raise ValueError(
        f"Couldn't detect group_size for {filename}. Extracted writer options:"
        f" {options}."
    )
  if group_size[1] != "1":
    logging.error(
        (
            "File %s was created with group size %s. Grain requires group size"
            " 1 for good performance. Please re-generate your ArrayRecord files"
            " with 'group_size:1'."
        ),
        filename,
        group_size[1],
    )


class ArrayRecordDataSource:
  """Datasource for ArrayRecord files."""

  def __init__(
      self,
      paths: Union[
          PathLikeOrFileInstruction, Sequence[PathLikeOrFileInstruction]
      ],
      reader_options: dict[str, str] | None = None,
  ):
    """Creates a new ArrayRecordDataSource object.

    Note on the terminology:
    * record_key: This is the global key of a record in a list of files.
    * position: position of a record within a specific file.

    For example, assume we have two files: my_file-00000-of-00002 and
    my_file-00001-of-00002. If both files have 100 records each, then we can
    read keys in [0, 199] (record_keys can be anywhere in that range).
    record_key 40 will map to the record at position 40 in
    my_file-00000-of-00002 and key 121 would map to the record at position 21
    in my_file-00001-of-00002.

    Args:
      paths: This can be a single path/FileInstruction or list of
        paths/FileInstructions. When you want to read subsets or have a large
        number of files prefer to pass FileInstructions. This makes the
        initialization faster.
      reader_options: string of comma-separated options to be passed when
        creating a reader.
    """
    if isinstance(paths, (str, pathlib.Path, FileInstruction)):
      paths = [paths]
    elif isinstance(paths, Sequence):
      # Validate correct format of a sequence path
      if len(paths) <= 0:
        raise ValueError("Paths sequence can not be of 0 length")
      elif not all(
          isinstance(path, (str, pathlib.Path, FileInstruction))
          for path in paths
      ):
        raise ValueError(
            "All elements in a path sequence must be of type: String,"
            " pathlib.Path, or FileInstruction."
        )
    else:
      raise ValueError(
          "Unsupported path format was used. Path format must be "
          "a Sequence, String, pathlib.Path or FileInstruction."
      )
    if reader_options is None:
      self._reader_options_string = ""
    else:
      self._reader_options_string = ",".join(
          [f"{k}:{v}" for k, v in reader_options.items()]
      )
    # With --grain_reuse_gcs_readers, readers for gs:// paths are opened while
    # counting records and kept. Other readers are opened on first read.
    self._readers: List[Any] = [None] * len(paths)
    self._executor: Optional[futures.ThreadPoolExecutor] = None
    self._executor_num_workers: int = 0
    self._executor_lock = threading.Lock()
    try:
      self._read_instructions = _get_read_instructions(
          paths,
          self._readers if _get_flag_value(_GRAIN_REUSE_GCS_READERS) else None,
          self._reader_options_string,
      )
    except BaseException:
      try:
        self._close_readers()
      except Exception:  # pylint: disable=broad-exception-caught
        # Keeps the original error. A close error is secondary.
        logging.exception("Failed to close readers after an error in init.")
      raise
    self._paths = [ri.filename for ri in self._read_instructions]
    # Each shard has its own lock, so first reads of different shards open them
    # in parallel.
    self._reader_locks = [threading.Lock() for _ in self._read_instructions]
    self._num_records = sum(
        map(lambda x: x.num_records, self._read_instructions)
    )
    records_per_instruction = map(
        lambda x: x.num_records, self._read_instructions
    )
    self._prefix_sums = list(itertools.accumulate(records_per_instruction))

  def __enter__(self):
    logging.debug("__enter__ for ArrayRecordDataSource is called.")
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    logging.debug("__exit__ for ArrayRecordDataSource is called.")
    self._close_readers()

  def _get_executor(self, num_workers: int) -> futures.ThreadPoolExecutor:
    """Returns a lazily-created persistent ThreadPoolExecutor."""
    with self._executor_lock:
      if (
          self._executor is not None
          and self._executor_num_workers >= num_workers
      ):
        return self._executor
      old_executor = self._executor
      self._executor = futures.ThreadPoolExecutor(max_workers=num_workers)
      self._executor_num_workers = num_workers
      executor = self._executor
    if old_executor is not None:
      old_executor.shutdown(wait=False)
    return executor

  def _shutdown_executor(self) -> None:
    """Shuts down the persistent executor if one was created."""
    with self._executor_lock:
      executor = self._executor
      self._executor = None
      self._executor_num_workers = 0
    if executor is not None:
      executor.shutdown(wait=True)

  def _close_readers(self) -> None:
    """Closes every open reader, then raises the first close error if any."""
    errors = []
    # Shut down the executor first so any in-flight `open_futures` or reads
    # finish before we sweep and close `self._readers`.
    try:
      self._shutdown_executor()
    finally:
      # Clears the list in place. Other references to it, such as the traceback
      # of a failed __init__, would otherwise keep the readers alive, and a GCS
      # reader holds its file descriptors until it's garbage-collected.
      for idx, reader in enumerate(self._readers):
        if reader is None:
          continue
        self._readers[idx] = None
        try:
          reader.close()
        except Exception as e:  # pylint: disable=broad-exception-caught
          errors.append(e)
      reader = None  # The raised error's traceback keeps this frame.
    if errors:
      raise errors[0]

  def __len__(self) -> int:
    return self._num_records

  def __iter__(self) -> Iterator[bytes]:
    for index in range(self._num_records):
      yield self[index]

  def _reader_idx_and_position(
      self, record_key: SupportsIndex
  ) -> Tuple[int, int]:
    """Computes reader idx and position of given record key."""
    record_key = record_key.__index__()
    if record_key < 0 or record_key >= self._num_records:
      raise ValueError("Record key should be in [0, num_records)")
    reader_idx = bisect.bisect_right(self._prefix_sums, record_key)
    records_in_previous_instructions = 0
    if reader_idx > 0:
      records_in_previous_instructions = self._prefix_sums[reader_idx - 1]
    return (
        reader_idx,
        record_key
        - records_in_previous_instructions
        + self._read_instructions[reader_idx].start,
    )

  def _split_keys_per_reader(
      self, record_keys: Sequence[SupportsIndex]
  ) -> Mapping[int, Sequence[Tuple[int, int]]]:
    """Splits record_keys among readers."""
    positions_and_indices = {}
    for idx, record_key in enumerate(record_keys):
      reader_idx, position = self._reader_idx_and_position(record_key)
      if reader_idx in positions_and_indices:
        positions_and_indices[reader_idx].append((position, idx))
      else:
        positions_and_indices[reader_idx] = [(position, idx)]
    return positions_and_indices

  def _ensure_reader_exists(self, reader_idx: int) -> None:
    """Threadsafe method to create corresponding reader if it doesn't exist."""
    if self._readers[reader_idx] is not None:
      return
    with self._reader_locks[reader_idx]:
      if self._readers[reader_idx] is not None:
        return
      filename = self._read_instructions[reader_idx].filename
      reader = _create_reader(filename, self._reader_options_string)
      _check_group_size(filename, reader)
      self._readers[reader_idx] = reader

  def __getitem__(self, record_key: SupportsIndex) -> bytes:
    reader_idx, position = self._reader_idx_and_position(record_key)
    self._ensure_reader_exists(reader_idx)
    reader = self._readers[reader_idx]
    if isinstance(reader, _ARRAY_RECORD_READER_TYPE):
      return reader[position]
    if hasattr(reader, "read"):
      return reader.read([position])[0]
    return reader[position]

  def __getitems__(
      self, record_keys: Sequence[SupportsIndex]
  ) -> Sequence[bytes]:
    if not record_keys:
      return []

    positions_and_indices = self._split_keys_per_reader(record_keys)
    num_threads = _get_flag_value(_GRAIN_NUM_THREADS_FETCHING_RECORDS)
    if num_threads < 1:
      raise ValueError("num_workers must be >=1 for parallelism.")

    # Ensure all referenced readers are open (in parallel on cold batches).
    unopened = [
        ridx for ridx in positions_and_indices if self._readers[ridx] is None
    ]
    if len(unopened) == 1:
      self._ensure_reader_exists(unopened[0])
    elif len(unopened) > 1:
      executor = self._get_executor(num_threads)
      open_futures = [
          executor.submit(self._ensure_reader_exists, ridx) for ridx in unopened
      ]
      for completed in futures.as_completed(open_futures):
        if completed.exception():
          for remaining in open_futures:
            remaining.cancel()
          raise completed.exception()  # pyrefly: ignore[bad-raise]

    # Fast flat path for `group_size:1` ArrayRecordReader when readahead
    # coalescing is disabled (the default `readahead_buffer_size:0`): dispatch
    # each unique record directly on the persistent executor so there are no
    # per-shard stragglers, no per-batch thread creation overhead, and no nested
    # C++ threadpool contention. When a non-zero `readahead_buffer_size` is
    # configured (e.g. for GCS range coalescing), keep `reader.read(positions)`
    # so C++ `ParallelReadRecordsWithIndices` coalesces nearby chunks.
    if not _has_nonzero_readahead(self._reader_options_string) and all(
        isinstance(self._readers[ridx], _ARRAY_RECORD_READER_TYPE)
        and self._readers[ridx].record_group_size() == 1
        for ridx in positions_and_indices
    ):
      if len(record_keys) == 1:
        ridx, pos_list = next(iter(positions_and_indices.items()))
        return [self._readers[ridx][pos_list[0][0]]]
      unique_tasks = {}
      for ridx, pos_list in positions_and_indices.items():
        for pos, out_idx in pos_list:
          unique_tasks.setdefault((ridx, pos), []).append(out_idx)
      executor = self._get_executor(num_threads)
      sorted_records = [b""] * len(record_keys)
      indexed_futures = [
          (out_indices, executor.submit(self._readers[ridx].__getitem__, pos))
          for (ridx, pos), out_indices in unique_tasks.items()
      ]
      all_futures = [f for _, f in indexed_futures]
      for completed in futures.as_completed(all_futures):
        if completed.exception():
          for remaining in all_futures:
            remaining.cancel()
          raise completed.exception()  # pyrefly: ignore[bad-raise]
      for out_indices, future in indexed_futures:
        record = future.result()
        for out_idx in out_indices:
          sorted_records[out_idx] = record
      return sorted_records

    def read_records(
        reader_idx: int, reader_positions_and_indices: Sequence[Tuple[int, int]]
    ) -> Sequence[Tuple[Any, int]]:
      """Reads records using the given reader keeping track of the indices."""
      self._ensure_reader_exists(reader_idx)
      positions, indices = list(zip(*reader_positions_and_indices))
      if hasattr(self._readers[reader_idx], "read"):
        records = self._readers[reader_idx].read(positions)
      else:
        records = [self._readers[reader_idx][p] for p in positions]
      return list(zip(records, indices))

    executor = self._get_executor(num_threads)
    thread_futures = [
        executor.submit(
            read_records,
            reader_idx=reader_idx,
            reader_positions_and_indices=reader_positions_and_indices,
        )
        for reader_idx, reader_positions_and_indices in (
            positions_and_indices.items()
        )
    ]
    for completed_future in futures.as_completed(thread_futures):
      if completed_future.exception():
        for remaining_future in thread_futures:
          remaining_future.cancel()
        raise completed_future.exception()  # pyrefly: ignore[bad-raise]

    sorted_records = [b""] * len(record_keys)
    for future in thread_futures:
      for record, index in future.result():
        sorted_records[index] = record
    return sorted_records

  def __getstate__(self):
    logging.debug("__getstate__ for ArrayRecordDataSource is called.")
    state = self.__dict__.copy()
    del state["_readers"]
    del state["_reader_locks"]
    state.pop("_executor", None)
    state.pop("_executor_num_workers", None)
    state.pop("_executor_lock", None)
    return state

  def __setstate__(self, state):
    logging.debug("__setstate__ for ArrayRecordDataSource is called.")
    self.__dict__.update(state)
    # We open readers lazily when we need to read from them. Thus, we don't
    # need to re-open the same files as before pickling.
    self._readers = [None] * len(self._read_instructions)
    self._reader_locks = [threading.Lock() for _ in self._read_instructions]
    self._executor = None
    self._executor_num_workers = 0
    self._executor_lock = threading.Lock()

  def __repr__(self) -> str:
    """Storing a hash of paths since paths can be a very long list."""
    h = hashlib.sha1()
    for p in self._paths:
      h.update(p.encode())
    return f"ArrayRecordDataSource(hash_of_paths={h.hexdigest()})"


def _get_flag_value(flag: flags.FlagHolder[T]) -> T:
  """Retrieves the flag value, also when absl hasn't parsed flags."""
  try:
    return flag.value
  except flags.UnparsedFlagAccessError:
    # Returns a value set in code (for example in Colab), or the default.
    value = flags.FLAGS[flag.name].value
    return flag.default if value is None else value
