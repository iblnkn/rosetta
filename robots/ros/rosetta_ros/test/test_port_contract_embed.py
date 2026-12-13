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

"""The contract-drift heads-up: a warning per bag, never a failure.

warn_if_contract_mismatch must warn, naming the bag, when a bag's embedded
contract differs from --contract, without ever failing the port (--contract
always wins for decoding). That --contract and --no-embed-contract reach the
writer is test_port_cli_hub_opts's job. That every bag is checked, and that
damaged metadata fails only its bag, is test_port_cli_failures's.
"""

import logging

import pytest
import yaml

from rosetta.contract.sidecar import contract_digest
from rosetta_ros.bag_metadata import BAG_CONTRACT_KEY, BAG_CUSTOM_DATA_KEY, BAG_METADATA_KEY
from rosetta_ros.offline.port import warn_if_contract_mismatch

EXPECTED = contract_digest("robot_type: x\n")


def _bag(tmp_path, embedded):
    bag = tmp_path / "ep0"
    bag.mkdir()
    custom = {BAG_CONTRACT_KEY: embedded} if embedded else None
    (bag / "metadata.yaml").write_text(yaml.safe_dump({BAG_METADATA_KEY: {BAG_CUSTOM_DATA_KEY: custom}}))
    return bag


def test_different_contract_warns_naming_the_bag(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        warn_if_contract_mismatch(_bag(tmp_path, "robot_type: y\n"), EXPECTED)

    assert caplog.messages == [
        "ep0: recorded with a different contract than --contract; using --contract for decoding and embedding."
    ]


@pytest.mark.parametrize(
    "embedded",
    [
        "robot_type: x\n",  # identical
        "robot_type:   x\n\n",  # compared as parsed YAML, not text
        "",  # plain `ros2 bag record` or embed_contract:=false: nothing to compare
        "robot_type: [\n",  # an embedded contract that doesn't parse: skip, never fail the port
    ],
    ids=["matching", "whitespace", "no-embedded", "unparsable-embedded"],
)
def test_no_warning_or_error(tmp_path, caplog, embedded):
    with caplog.at_level(logging.WARNING):
        warn_if_contract_mismatch(_bag(tmp_path, embedded), EXPECTED)

    assert not caplog.records


def test_damaged_metadata_is_left_to_the_episode(tmp_path, caplog):
    bag = tmp_path / "ep0"
    bag.mkdir()
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information: [\n")

    with caplog.at_level(logging.WARNING):
        warn_if_contract_mismatch(bag, EXPECTED)

    assert not caplog.records
