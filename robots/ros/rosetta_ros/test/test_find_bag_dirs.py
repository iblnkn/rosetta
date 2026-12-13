# Copyright 2025 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""find_bag_dirs: discovery and the sharding contract parallel porting relies on.

convert_bags_parallel.sh fans one shard per process; shards must be
deterministic, disjoint, and jointly cover every bag. Finding no bags at all
is an error; a valid shard that happens to receive none is an empty list.
"""

import pytest

from rosetta_ros.offline.bag_frames import find_bag_dirs


def _make_bags(root, n):
    for i in range(n):
        d = root / f"bag_{i:02d}"
        d.mkdir(parents=True)
        (d / "metadata.yaml").write_text("{}")


def test_finds_all_bags_sorted(tmp_path):
    _make_bags(tmp_path, 3)
    dirs = find_bag_dirs(tmp_path)
    assert [d.name for d in dirs] == ["bag_00", "bag_01", "bag_02"]


def test_shard_i_takes_every_nth_bag_starting_at_i(tmp_path):
    _make_bags(tmp_path, 5)
    all_bags = find_bag_dirs(tmp_path)
    # Shard i of n takes every nth bag starting at i (docs/reference/rosetta-port.md),
    # which is deterministic, disjoint and covering by construction.
    for i in range(3):
        assert find_bag_dirs(tmp_path, num_shards=3, shard_index=i) == all_bags[i::3]


def test_valid_but_empty_shard_returns_empty_list(tmp_path):
    _make_bags(tmp_path, 2)
    assert find_bag_dirs(tmp_path, num_shards=8, shard_index=7) == []


def test_shard_index_required_with_num_shards(tmp_path):
    _make_bags(tmp_path, 1)
    with pytest.raises(ValueError, match="shard_index required"):
        find_bag_dirs(tmp_path, num_shards=2)


def test_shard_index_out_of_range_rejected(tmp_path):
    _make_bags(tmp_path, 1)
    with pytest.raises(ValueError, match=">= num_shards"):
        find_bag_dirs(tmp_path, num_shards=2, shard_index=2)


def test_no_bags_at_all_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No bag directories"):
        find_bag_dirs(tmp_path)


def test_symlinked_setup_directories_are_followed(tmp_path):
    # Gathering setups recorded elsewhere under one --raw-dir, without copying.
    _make_bags(tmp_path / "elsewhere" / "mujoco", 2)
    raw = tmp_path / "raw"
    _make_bags(raw / "gazebo", 1)
    (raw / "mujoco").symlink_to(tmp_path / "elsewhere" / "mujoco", target_is_directory=True)

    dirs = find_bag_dirs(raw)

    assert [d.relative_to(raw).as_posix() for d in dirs] == ["gazebo/bag_00", "mujoco/bag_00", "mujoco/bag_01"]


def test_a_bag_reached_twice_counts_once_and_a_loop_ends(tmp_path):
    _make_bags(tmp_path / "setup", 1)
    (tmp_path / "setup" / "again").symlink_to(tmp_path / "setup", target_is_directory=True)  # a loop
    (tmp_path / "alias").symlink_to(tmp_path / "setup", target_is_directory=True)

    dirs = find_bag_dirs(tmp_path)

    assert [d.relative_to(tmp_path).as_posix() for d in dirs] == ["alias/bag_00"]
