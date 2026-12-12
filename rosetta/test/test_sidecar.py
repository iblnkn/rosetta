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

"""checkpoint_contract: the contract a checkpoint directory carries, and nothing further away.

policy_runner_node started without contract_path runs on it. A Hub repo id
is never fetched and a dataset is never looked up, so a miss is None and
the node asks for contract_path.
"""

import pytest

from rosetta.contract.schema import parse_contract
from rosetta.contract.sidecar import (
    CONTRACT_SIDECAR_FILENAME,
    checkpoint_contract,
    contract_digest,
    frame_digest,
    frame_name_changes,
)


def test_the_sidecar_in_a_checkpoint_directory_is_found(tmp_path):
    sidecar = tmp_path / CONTRACT_SIDECAR_FILENAME
    sidecar.write_text("robot_type: x\n")
    assert checkpoint_contract(str(tmp_path)) == sidecar


@pytest.mark.parametrize(
    "pretrained",
    [
        pytest.param("", id="empty"),
        pytest.param("org/model", id="hub-repo-id"),
        pytest.param("{tmp}", id="directory-without-sidecar"),
        pytest.param("{tmp}/weights.safetensors", id="a-file"),
    ],
)
def test_anything_but_a_directory_holding_the_sidecar_is_none(tmp_path, pretrained):
    (tmp_path / "weights.safetensors").write_text("")
    assert checkpoint_contract(pretrained.format(tmp=tmp_path)) is None


BASE = """\
x-qos: &qos {depth: 10}
fps: 30
actions:
  action: {channel: {topic: /cmd, qos: *qos}}
"""


@pytest.mark.parametrize(
    "same",
    [
        pytest.param("# a comment\n" + BASE, id="comment"),
        pytest.param(BASE.replace("fps: 30", "fps:    30"), id="whitespace"),
        pytest.param(BASE.replace("fps: 30\n", "") + "fps: 30\n", id="key-order"),
        pytest.param(BASE.replace("x-qos: &qos {depth: 10}", "x-qos: &qos {depth: 10}\nx-note: unused"), id="x-keys"),
    ],
)
def test_the_digest_ignores_what_contract_loading_ignores(same):
    assert contract_digest(same) == contract_digest(BASE)


def test_the_digest_changes_with_any_value():
    assert contract_digest(BASE.replace("depth: 10", "depth: 5")) != contract_digest(BASE)
    assert contract_digest(BASE.replace("/cmd", "/command")) != contract_digest(BASE)


TRAINED = """
robot_type: test
robot_interface: fake
fps: 30
observations:
  observation.state:
    channel: {topic: /joint_states, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1, j2]
    apply: [rad2deg]
actions:
  action:
    channel: {topic: /cmd, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1, j2]
"""


@pytest.mark.parametrize(
    ("deployed", "same"),
    [
        pytest.param(
            TRAINED.replace("/cmd", "/arm/cmd").replace("[j1, j2]\n", "[joint_1, joint_2]\n"),
            True,
            id="channels-and-names-free",
        ),
        pytest.param(TRAINED.replace("strategy: hold", "strategy: drop", 1), True, id="align-free"),
        pytest.param(
            TRAINED.replace("    select: [j1, j2]\n", "    group: arm\n    select: [j1, j2]\n"), True, id="group-free"
        ),
        pytest.param(TRAINED.replace("fps: 30", "fps: 15"), False, id="fps"),
        pytest.param(TRAINED.replace("    apply: [rad2deg]\n", ""), False, id="apply"),
        pytest.param(TRAINED.replace("select: [j1, j2]\n    apply", "select: [j1]\n    apply"), False, id="width"),
    ],
)
def test_the_frame_digest_covers_what_the_policy_sees(fake_interface, deployed, same):
    assert (frame_digest(parse_contract(deployed)) == frame_digest(parse_contract(TRAINED))) is same


@pytest.mark.parametrize(
    ("deployed", "changes"),
    [
        pytest.param(TRAINED.replace("/cmd", "/arm/cmd"), [], id="same-names"),
        # A group is part of each name in it, so naming or renaming a part shows.
        pytest.param(
            TRAINED.replace("    select: [j1, j2]\n", "    group: arm\n    select: [j1, j2]\n"),
            [
                "observation.state was trained on other values than this contract gives: j1 -> arm.j1, j2 -> arm.j2",
                "action was trained on other values than this contract gives: j1 -> arm.j1, j2 -> arm.j2",
            ],
            id="group-named",
        ),
        # A model trained on positions, on a contract that gives efforts.
        pytest.param(
            TRAINED.replace("select: [j1, j2]\n    apply", "select: [effort.j1, effort.j2]\n    apply"),
            [
                "observation.state was trained on other values than this contract gives: "
                "j1 -> effort.j1, j2 -> effort.j2"
            ],
            id="quantity",
        ),
    ],
)
def test_frame_name_changes_name_each_value_that_differs(fake_interface, deployed, changes):
    assert frame_name_changes(parse_contract(TRAINED), parse_contract(deployed)) == changes


def test_frame_name_changes_list_a_few_and_count_the_rest(fake_interface):
    wide = TRAINED.replace("select: [j1, j2]\n    apply", "select: [j1, j2, j3, j4, j5]\n    apply")
    renamed = wide.replace("[j1, j2, j3, j4, j5]", "[a1, a2, a3, a4, a5]")
    (change,) = frame_name_changes(parse_contract(wide), parse_contract(renamed))
    assert change.endswith("j1 -> a1, j2 -> a2, j3 -> a3 and 2 more")


def test_frame_name_changes_show_two_groups_swapped(fake_interface):
    grouped = TRAINED.replace(
        """    channel: {topic: /joint_states, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1, j2]
    apply: [rad2deg]
""",
        """    - group: arm
      channel: {topic: /joint_states, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [j1]
    - group: hand
      channel: {topic: /joint_states, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [j2]
""",
    )
    swapped = (
        grouped.replace("group: arm", "group: tmp")
        .replace("group: hand", "group: arm")
        .replace("group: tmp", "group: hand")
    )
    assert frame_name_changes(parse_contract(grouped), parse_contract(swapped)) == [
        "observation.state was trained on other values than this contract gives: arm.j1 -> hand.j1, hand.j2 -> arm.j2"
    ]
