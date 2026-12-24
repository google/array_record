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

"""Tests for ArrayRecord data sources."""

from concurrent import futures
import dataclasses
import os
import pathlib
import pickle
import threading
import time
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized

from python import array_record_data_source
from python import array_record_module


FLAGS = flags.FLAGS
_TRUE_BY_DEFAULT = flags.DEFINE_bool(
    "array_record_test_true_by_default", True, "A flag for tests."
)


@dataclasses.dataclass
class DummyFileInstruction:
  filename: str
  skip: int
  take: int
  examples_in_shard: int


class ArrayRecordDataSourcesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.testdata_dir = pathlib.Path(__file__).resolve().parent / "testdata"

  def test_check_default_group_size(self):
    filename = os.path.join(FLAGS.test_tmpdir, "test.array_record")
    writer = array_record_module.ArrayRecordWriter(filename, "group_size:65536")
    writer.write(b"foobar")
    writer.close()
    reader = array_record_module.ArrayRecordReader(filename)
    with self.assertLogs(level="ERROR") as log_output:
      array_record_data_source._check_group_size(filename, reader)
    self.assertRegex(
        log_output.output[0],
        (
            r"File .* was created with group size 65536. Grain requires group"
            r" size 1 for good performance"
        ),
    )

  def test_check_valid_group_size(self):
    filename = os.path.join(FLAGS.test_tmpdir, "test.array_record")
    writer = array_record_module.ArrayRecordWriter(filename, "group_size:1")
    writer.write(b"foobar")
    writer.close()
    reader = array_record_module.ArrayRecordReader(filename)

  def test_check_invalid_group_size(self):
    filename = os.path.join(FLAGS.test_tmpdir, "test.array_record")
    writer = array_record_module.ArrayRecordWriter(filename, "group_size:11")
    writer.write(b"foobar")
    writer.close()
    reader = array_record_module.ArrayRecordReader(filename)
    with self.assertLogs(level="ERROR") as log_output:
      array_record_data_source._check_group_size(filename, reader)
    self.assertRegex(
        log_output.output[0],
        (
            r"File .* was created with group size 11. Grain requires group size"
            r" 1 for good performance"
        ),
    )

  def test_array_record_data_source_len(self):
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ])
    self.assertLen(ar, 10)

  def test_array_record_data_source_iter(self):
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ])
    digits = [b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"]
    for actual, expected in zip(ar, digits):
      self.assertEqual(actual, expected)

  def test_array_record_data_source_single_path(self):
    indices_to_read = [0, 1, 2, 3, 4]
    expected_data = [b"0", b"1", b"2", b"3", b"4"]
    # Use a single path instead of a list of paths/file_instructions.
    with array_record_data_source.ArrayRecordDataSource(
        self.testdata_dir / "digits.array_record-00000-of-00002"
    ) as ar:
      actual_data = [ar[x] for x in indices_to_read]
    self.assertEqual(expected_data, actual_data)
    self.assertTrue(all(reader is None for reader in ar._readers))

  def test_array_record_data_source_string_read_instructions(self):
    indices_to_read = [0, 1, 2, 3, 4]
    expected_data = [b"0", b"1", b"2", b"7", b"8"]
    # Use a single path instead of a list of paths/file_instructions.
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002[0:3]",
        self.testdata_dir / "digits.array_record-00001-of-00002[2:4]",
    ])
    self.assertLen(ar, 5)
    actual_data = [ar[x] for x in indices_to_read]
    self.assertEqual(expected_data, actual_data)

  def test_array_record_data_source_reverse_order(self):
    indices_to_read = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    expected_data = [b"9", b"8", b"7", b"6", b"5", b"4", b"3", b"2", b"1", b"0"]
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      actual_data = [ar[x] for x in indices_to_read]
    self.assertEqual(expected_data, actual_data)
    self.assertTrue(all(reader is None for reader in ar._readers))

  def test_array_record_data_source_random_order(self):
    # some random permutation
    indices_to_read = [3, 0, 5, 9, 2, 1, 4, 7, 8, 6]
    expected_data = [b"3", b"0", b"5", b"9", b"2", b"1", b"4", b"7", b"8", b"6"]
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      actual_data = [ar[x] for x in indices_to_read]
    self.assertEqual(expected_data, actual_data)
    self.assertTrue(all(reader is None for reader in ar._readers))

  def test_array_record_data_source_random_order_batched(self):
    # some random permutation
    indices_to_read = [3, 0, 5, 9, 2, 1, 4, 7, 8, 6]
    expected_data = [b"3", b"0", b"5", b"9", b"2", b"1", b"4", b"7", b"8", b"6"]
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      self.assertEqual(ar.__getitems__([]), [])
      self.assertEqual(ar.__getitems__([3]), [b"3"])
      actual_data = ar.__getitems__(indices_to_read)
      executor = ar._executor
      self.assertIsNotNone(executor)
      dup_indices = [9, 0, 9, 5, 0]
      self.assertEqual(
          ar.__getitems__(dup_indices), [b"9", b"0", b"9", b"5", b"0"]
      )
      self.assertIs(ar._executor, executor)
    self.assertEqual(expected_data, actual_data)
    self.assertIsNone(ar._executor)
    self.assertTrue(all(reader is None for reader in ar._readers))

  def test_array_record_data_source_offloaded_index(self):
    indices_to_read = [3, 0, 5, 9, 2, 1, 4, 7, 8, 6]
    expected_data = [b"3", b"0", b"5", b"9", b"2", b"1", b"4", b"7", b"8", b"6"]
    with array_record_data_source.ArrayRecordDataSource(
        [
            self.testdata_dir / "digits.array_record-00000-of-00002",
            self.testdata_dir / "digits.array_record-00001-of-00002",
        ],
        {"index_storage_option": "offloaded"},
    ) as ar:
      actual_data = [ar[x] for x in indices_to_read]
    self.assertEqual(expected_data, actual_data)

  def test_array_record_data_source_file_instructions(self):
    file_instruction_one = DummyFileInstruction(
        filename=os.fspath(
            self.testdata_dir / "digits.array_record-00000-of-00002"
        ),
        skip=2,
        take=1,
        examples_in_shard=3,
    )

    file_instruction_two = DummyFileInstruction(
        filename=os.fspath(
            self.testdata_dir / "digits.array_record-00001-of-00002"
        ),
        skip=2,
        take=2,
        examples_in_shard=99,
    )

    indices_to_read = [0, 1, 2]
    expected_data = [b"2", b"7", b"8"]

    with array_record_data_source.ArrayRecordDataSource(
        [file_instruction_one, file_instruction_two]
    ) as ar:
      self.assertLen(ar, 3)
      actual_data = [ar[x] for x in indices_to_read]

    self.assertEqual(expected_data, actual_data)
    self.assertTrue(all(reader is None for reader in ar._readers))

  def test_array_record_source_reader_idx_and_position(self):
    file_instructions = [
        # 2 records
        DummyFileInstruction(
            filename="file_1", skip=0, take=2, examples_in_shard=2
        ),
        # 3 records
        DummyFileInstruction(
            filename="file_2", skip=2, take=3, examples_in_shard=99
        ),
        # 1 record
        DummyFileInstruction(
            filename="file_3", skip=10, take=1, examples_in_shard=99
        ),
    ]

    expected_indices_and_positions = [
        (0, 0),
        (0, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 10),
    ]

    with array_record_data_source.ArrayRecordDataSource(
        file_instructions
    ) as ar:
      self.assertLen(ar, 6)
      for record_key in range(len(ar)):
        self.assertEqual(
            expected_indices_and_positions[record_key],
            ar._reader_idx_and_position(record_key),
        )

  def test_array_record_source_reader_idx_and_position_negative_idx(self):
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      with self.assertRaises(ValueError):
        ar._reader_idx_and_position(-1)

      with self.assertRaises(ValueError):
        ar._reader_idx_and_position(len(ar))

  def test_array_record_source_empty_sequence(self):
    with self.assertRaises(ValueError):
      with array_record_data_source.ArrayRecordDataSource([]):
        pass

  def test_repr(self):
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ])
    self.assertRegex(repr(ar), r"ArrayRecordDataSource\(hash_of_paths=[\w]+\)")

  def test_first_reads_of_different_shards_do_not_wait_for_each_other(self):
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ])
    real_create_reader = array_record_data_source._create_reader
    shard_0_opening = threading.Event()
    release_shard_0 = threading.Event()

    def create_reader(filename, additional_reader_options):
      if os.fspath(filename).endswith("00000-of-00002"):
        shard_0_opening.set()
        release_shard_0.wait()
      return real_create_reader(filename, additional_reader_options)

    with mock.patch.object(
        array_record_data_source, "_create_reader", side_effect=create_reader
    ), futures.ThreadPoolExecutor(max_workers=2) as executor:
      read_shard_0 = executor.submit(lambda: ar[0])
      try:
        self.assertTrue(shard_0_opening.wait(timeout=10))
        # Shard 1 opens and reads while shard 0 is still opening.
        self.assertEqual(
            executor.submit(lambda: ar[5]).result(timeout=10), b"5"
        )
      finally:
        release_shard_0.set()
      self.assertEqual(read_shard_0.result(timeout=10), b"0")

  def _patch_gcs_reader(
      self,
      failing_shard: str | None = None,
      local_dir: pathlib.Path | None = None,
  ):
    """Serves gs://test-bucket/<name> from <local_dir>/<name> and logs opens.

    Args:
      failing_shard: A gs:// path whose open raises RuntimeError.
      local_dir: The directory with the files. Defaults to testdata.

    Returns:
      The patcher and a list of (path, options, reader) for each open.
    """
    real_reader = array_record_module.ArrayRecordReader
    local_dir = local_dir or self.testdata_dir
    opened = []

    def open_reader(path, options="", **kwargs):
      path = os.fspath(path)
      if path == failing_shard:
        raise RuntimeError(f"cannot open {path}")
      local_path = local_dir / path.removeprefix("gs://test-bucket/")
      reader = mock.MagicMock(
          wraps=real_reader(os.fspath(local_path), options=options, **kwargs)
      )
      opened.append((path, options, reader))
      return reader

    patcher = mock.patch.object(
        array_record_module, "ArrayRecordReader", side_effect=open_reader
    )
    return patcher, opened

  @flagsaver.flagsaver(grain_reuse_gcs_readers=True)
  def test_gcs_shards_are_opened_once(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/digits.array_record-00001-of-00002",
    ]
    patcher, opened = self._patch_gcs_reader()
    with patcher:
      with array_record_data_source.ArrayRecordDataSource(
          shards, reader_options={"index_storage_option": "in_memory"}
      ) as ar:
        self.assertEqual(ar[0], b"0")
        self.assertEqual(ar.__getitems__([1, 6, 9]), [b"1", b"6", b"9"])
      self.assertCountEqual([path for path, _, _ in opened], shards)
      for _, options, reader in opened:
        self.assertEqual(
            options, "readahead_buffer_size:0,index_storage_option:in_memory"
        )
        reader.close.assert_called_once()

  def test_gcs_shards_are_reopened_by_default(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/digits.array_record-00001-of-00002",
    ]
    patcher, opened = self._patch_gcs_reader()
    with patcher:
      with array_record_data_source.ArrayRecordDataSource(shards) as ar:
        self.assertEqual(ar._readers, [None, None])
        self.assertEqual(ar[7], b"7")
    # Counting opens both shards, then the read opens shard 1 again.
    self.assertCountEqual([path for path, _, _ in opened], shards + shards[1:])
    for _, _, reader in opened:
      reader.close.assert_called_once()

  def test_missing_gcs_shard_raises_on_first_read(self):
    # FileInstructions aren't opened in __init__, so the first read opens the
    # file.
    patcher, opened = self._patch_gcs_reader()
    with patcher:
      ar = array_record_data_source.ArrayRecordDataSource([
          DummyFileInstruction(
              filename="gs://test-bucket/missing.array_record",
              skip=0,
              take=1,
              examples_in_shard=1,
          )
      ])
      self.assertEmpty(opened)
      with self.assertRaises(RuntimeError):
        ar[0]  # pylint: disable=pointless-statement
    self.assertLen(opened, 1)
    opened[0][2].close.assert_called_once()
    self.assertEqual(ar._readers, [None])

  @flagsaver.flagsaver(grain_reuse_gcs_readers=True)
  def test_pickling_drops_kept_gcs_readers(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/digits.array_record-00001-of-00002",
    ]
    patcher, opened = self._patch_gcs_reader()
    with patcher:
      with array_record_data_source.ArrayRecordDataSource(shards) as ar:
        # The test pickles its own object.
        # pylint: disable-next=g-unsafe-pickle-load
        restored = pickle.loads(pickle.dumps(ar))
        self.assertEqual(restored._readers, [None, None])
        self.assertEqual(restored[7], b"7")
        self.assertEqual(ar[7], b"7")
      restored.__exit__(None, None, None)
    # The copy opens shard 1 again. The original reuses its kept readers.
    self.assertCountEqual([path for path, _, _ in opened], shards + shards[1:])
    for _, _, reader in opened:
      reader.close.assert_called_once()

  @flagsaver.flagsaver(
      grain_reuse_gcs_readers=True, grain_num_threads_computing_num_records=1
  )
  def test_gcs_readers_are_closed_when_init_fails(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/digits.array_record-00001-of-00002",
    ]
    with self.subTest("open fails"):
      patcher, opened = self._patch_gcs_reader(failing_shard=shards[1])
      with patcher, self.assertRaisesRegex(RuntimeError, "cannot open"):
        array_record_data_source.ArrayRecordDataSource(shards)
      self.assertLen(opened, 1)
      opened[0][2].close.assert_called_once()
    with self.subTest("group size check fails"):
      patcher, opened = self._patch_gcs_reader()
      with patcher, mock.patch.object(
          array_record_data_source,
          "_check_group_size",
          autospec=True,
          side_effect=ValueError("bad group size"),
      ), self.assertRaisesRegex(ValueError, "bad group size"):
        array_record_data_source.ArrayRecordDataSource(shards[:1])
      self.assertLen(opened, 1)
      opened[0][2].close.assert_called_once()

  def test_get_read_instructions_without_readers_closes_gcs_readers(self):
    shard = "gs://test-bucket/digits.array_record-00000-of-00002"
    patcher, opened = self._patch_gcs_reader()
    with patcher:
      instructions = array_record_data_source._get_read_instructions([shard])
    self.assertEqual(instructions[0].num_records, 5)
    opened[0][2].close.assert_called_once()

  @flagsaver.flagsaver(grain_reuse_gcs_readers=True)
  def test_local_shards_open_on_first_read(self):
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      self.assertEqual(ar._readers, [None, None])
      self.assertEqual(ar[0], b"0")
      self.assertIsNotNone(ar._readers[0])
      self.assertIsNone(ar._readers[1])

  @flagsaver.flagsaver(grain_num_threads_computing_num_records=1)
  def test_missing_gcs_shard_raises(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/missing.array_record",
    ]
    for reuse in (False, True):
      with self.subTest(reuse=reuse), flagsaver.flagsaver(
          grain_reuse_gcs_readers=reuse
      ):
        patcher, opened = self._patch_gcs_reader()
        # The real reader doesn't raise on a missing file. It returns a reader
        # that isn't ok().
        with patcher, self.assertRaises(RuntimeError):
          array_record_data_source.ArrayRecordDataSource(shards)
        self.assertLen(opened, 2)
        for _, _, reader in opened:
          reader.close.assert_called_once()

  @flagsaver.flagsaver(grain_reuse_gcs_readers=True)
  def test_kept_gcs_reader_checks_group_size(self):
    filename = os.path.join(FLAGS.test_tmpdir, "large_groups.array_record")
    writer = array_record_module.ArrayRecordWriter(filename, "group_size:65536")
    writer.write(b"foobar")
    writer.close()
    patcher, opened = self._patch_gcs_reader(
        local_dir=pathlib.Path(FLAGS.test_tmpdir)
    )
    with patcher, self.assertLogs(level="ERROR") as logs:
      with array_record_data_source.ArrayRecordDataSource(
          ["gs://test-bucket/large_groups.array_record"]
      ) as ar:
        self.assertEqual(ar[0], b"foobar")
    self.assertRegex(logs.output[0], "created with group size 65536")
    self.assertLen(opened, 1)

  @flagsaver.flagsaver(
      grain_reuse_gcs_readers=True, grain_num_threads_computing_num_records=1
  )
  def test_init_error_wins_over_close_error(self):
    shards = [
        "gs://test-bucket/digits.array_record-00000-of-00002",
        "gs://test-bucket/digits.array_record-00001-of-00002",
    ]
    patcher, opened = self._patch_gcs_reader(failing_shard=shards[1])
    with patcher, mock.patch.object(
        array_record_data_source,
        "_check_group_size",
        autospec=True,
        side_effect=lambda path, reader: setattr(
            reader.close, "side_effect", RuntimeError("close failed")
        ),
    ), self.assertRaisesRegex(RuntimeError, "cannot open"):
      array_record_data_source.ArrayRecordDataSource(shards)
    opened[0][2].close.assert_called_once()

  def test_exit_closes_every_reader_when_one_close_fails(self):
    ar = array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ])
    failing, healthy = mock.Mock(), mock.Mock()
    failing.close.side_effect = RuntimeError("close failed")
    readers = [failing, healthy]
    ar._readers = readers
    with self.assertRaisesRegex(RuntimeError, "close failed"):
      ar.__exit__(None, None, None)
    healthy.close.assert_called_once()
    # Cleared in place, so other references to the list don't keep readers.
    self.assertIs(ar._readers, readers)
    self.assertEqual(readers, [None, None])

  def test_get_flag_value_without_parsed_flags(self):
    get_flag_value = array_record_data_source._get_flag_value
    reuse = array_record_data_source._GRAIN_REUSE_GCS_READERS
    with mock.patch.object(
        type(reuse),
        "value",
        new_callable=mock.PropertyMock,
        side_effect=flags.UnparsedFlagAccessError("flags not parsed"),
    ):
      self.assertFalse(get_flag_value(reuse))  # The default.
      with flagsaver.flagsaver(grain_reuse_gcs_readers=True):
        self.assertTrue(get_flag_value(reuse))
      with flagsaver.flagsaver(array_record_test_true_by_default=False):
        self.assertFalse(get_flag_value(_TRUE_BY_DEFAULT))

  def test_getitems_duplicate_keys_and_nonzero_readahead(self):
    with array_record_data_source.ArrayRecordDataSource([
        self.testdata_dir / "digits.array_record-00000-of-00002",
        self.testdata_dir / "digits.array_record-00001-of-00002",
    ]) as ar:
      self.assertEqual(
          ar.__getitems__([0, 2, 0, 5, 2, 9]),
          [b"0", b"2", b"0", b"5", b"2", b"9"],
      )
    with array_record_data_source.ArrayRecordDataSource(
        [self.testdata_dir / "digits.array_record-00000-of-00002"],
        reader_options={"readahead_buffer_size": "16M"},
    ) as ar_readahead:
      self.assertEqual(ar_readahead.__getitems__([0, 2, 4]), [b"0", b"2", b"4"])

  def test_close_readers_waits_for_inflight_open_futures(self):
    # Regression test: if one open_future fails during __getitems__ and __exit__
    # invokes _close_readers(), it must wait for in-flight open_futures to
    # finish before closing self._readers so no newly opened reader leaks.
    shard1_started = threading.Event()
    release_shard1 = threading.Event()
    created_reader = mock.MagicMock()
    created_reader.record_group_size.return_value = 1
    created_reader.writer_options_string.return_value = "group_size:1,"

    def fake_create_reader(filename, options):
      del options
      if filename.endswith("00000-of-00002"):
        shard1_started.wait(timeout=5.0)
        raise RuntimeError("boom opening shard 0")
      shard1_started.set()
      release_shard1.wait(timeout=5.0)
      return created_reader

    def release_later():
      shard1_started.wait(timeout=5.0)
      time.sleep(0.05)
      release_shard1.set()

    releaser = threading.Thread(target=release_later)
    releaser.start()
    try:
      with self.assertRaisesRegex(RuntimeError, "boom opening shard 0"):
        with array_record_data_source.ArrayRecordDataSource([
            self.testdata_dir / "digits.array_record-00000-of-00002",
            self.testdata_dir / "digits.array_record-00001-of-00002",
        ]) as ar:
          with mock.patch.object(
              array_record_data_source,
              "_create_reader",
              side_effect=fake_create_reader,
          ):
            ar.__getitems__([0, 5])
    finally:
      release_shard1.set()
      releaser.join(timeout=5.0)

    created_reader.close.assert_called_once()

  def test_init_error_closes_readers_without_attribute_error(self):
    with mock.patch.object(
        array_record_data_source,
        "_get_read_instructions",
        side_effect=RuntimeError("init boom"),
    ):
      with self.assertRaisesRegex(RuntimeError, "init boom"):
        array_record_data_source.ArrayRecordDataSource([
            self.testdata_dir / "digits.array_record-00000-of-00002",
        ])


class RunInParallelTest(parameterized.TestCase):

  def test_the_function_is_executed_with_kwargs(self):
    function = mock.Mock(return_value="return value")
    list_of_kwargs_to_function = [
        {"foo": 1},
        {"bar": 2},
    ]
    result = array_record_data_source._run_in_parallel(
        function=function,
        list_of_kwargs_to_function=list_of_kwargs_to_function,
        num_workers=1,
    )
    self.assertEqual(result, ["return value", "return value"])
    self.assertEqual(function.call_count, 2)
    function.assert_has_calls([mock.call(foo=1), mock.call(bar=2)])

  def test_exception_is_re_raised(self):
    function = mock.Mock()
    side_effect = ["return value", ValueError("Raised!")]
    function.side_effect = side_effect
    list_of_kwargs_to_function = [
        {"foo": 1},
        {"bar": 2},
    ]
    self.assertEqual(len(side_effect), len(list_of_kwargs_to_function))
    with self.assertRaisesRegex(ValueError, "Raised!"):
      array_record_data_source._run_in_parallel(
          function=function,
          list_of_kwargs_to_function=list_of_kwargs_to_function,
          num_workers=1,
      )

  @parameterized.parameters([(-2,), (-1,), (0,)])
  def test_num_workers_cannot_be_null_or_negative(self, num_workers):
    function = mock.Mock(return_value="return value")
    list_of_kwargs_to_function = [
        {"foo": 1},
        {"bar": 2},
    ]
    with self.assertRaisesRegex(
        ValueError, "num_workers must be >=1 for parallelism."
    ):
      array_record_data_source._run_in_parallel(
          function=function,
          list_of_kwargs_to_function=list_of_kwargs_to_function,
          num_workers=num_workers,
      )

  def test_num_workers_is_passed_to_thread_executor(self):
    function = mock.Mock(return_value="return value")
    list_of_kwargs_to_function = [
        {"foo": 1},
        {"bar": 2},
    ]
    num_workers = 42
    with mock.patch(
        "concurrent.futures.ThreadPoolExecutor",
        wraps=futures.ThreadPoolExecutor,
    ) as executor:
      array_record_data_source._run_in_parallel(
          function=function,
          list_of_kwargs_to_function=list_of_kwargs_to_function,
          num_workers=num_workers,
      )
      executor.assert_called_with(num_workers)


if __name__ == "__main__":
  absltest.main()
