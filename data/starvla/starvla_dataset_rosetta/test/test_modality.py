# Copyright 2026 Isaac Blankenau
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

"""starVLA's meta/modality.json, written into a Rosetta LeRobot port from its embedded contract.

What starVLA's dataloader relies on (its GR00T schema): each group's start
and end cover the state and action vectors exactly, in frame order, every
camera key is named, the language key is task_index, and a group's rotation
type and normalization follow its source's kind.
"""

import json

import numpy as np
import pytest

from lerobot_dataset_rosetta.dataset_writer import LeRobotDatasetWriter
from rosetta.contract.schema import parse_contract
from starvla_dataset_rosetta.modality import MODALITY_PATH, main, modality, write_modality

CONTRACT = """
robot_type: arm_with_imu
robot_interface: ros2
fps: 10
observations:
  observation.images.wrist:
    channel: {topic: /wrist/image, type: sensor_msgs/msg/Image}
    align: {strategy: hold, timeline: receive}
    apply: [{resize: [64, 64]}]
  observation.state:
    - channel: {topic: /arm/joint_states, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1, position.j2]
    - channel: {topic: /arm/imu, type: sensor_msgs/msg/Imu}
      align: {strategy: hold, timeline: receive}
      select: [orientation.x, orientation.y, orientation.z, orientation.w]
      kind: quaternion
actions:
  action:
    - channel: {topic: /arm/cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1, position.j2]
    - channel: {topic: /gripper/cmd, type: std_msgs/msg/Float64}
      align: {strategy: hold, timeline: receive}
      select: [data]
      kind: binary
"""


def test_groups_cover_state_and_action_in_frame_order_with_their_kinds():
    meta = modality(parse_contract(CONTRACT))
    state, action = meta["state"], meta["action"]
    assert [(g["start"], g["end"]) for g in state.values()] == [(0, 2), (2, 6)]
    assert [(g["start"], g["end"]) for g in action.values()] == [(0, 2), (2, 3)]
    assert {g["original_key"] for g in state.values()} == {"observation.state"}
    assert {g["original_key"] for g in action.values()} == {"action"}
    imu = list(state.values())[1]
    assert (imu["rotation_type"], imu["rosetta_normalization"]) == ("quaternion", "min_max")
    gripper = list(action.values())[1]
    assert gripper["rosetta_normalization"] == "binary" and "rotation_type" not in gripper
    assert all(name.isidentifier() for name in [*state, *action])  # starVLA keys them as state.<name>
    assert meta["video"] == {"wrist": {"original_key": "observation.images.wrist"}}
    assert meta["annotation"] == {"human.action.task_description": {"original_key": "task_index"}}


GROUPED = (
    CONTRACT.replace(
        "    - channel: {topic: /arm/joint_states", "    - group: joints\n      channel: {topic: /arm/joint_states"
    )
    .replace("    - channel: {topic: /arm/imu", "    - group: wrist_orientation\n      channel: {topic: /arm/imu")
    .replace("    - channel: {topic: /arm/cmd", "    - group: joints\n      channel: {topic: /arm/cmd")
    .replace("    - channel: {topic: /gripper/cmd", "    - group: gripper\n      channel: {topic: /gripper/cmd")
)


def test_groups_are_named_as_the_contract_names_them():
    meta = modality(parse_contract(GROUPED))
    assert list(meta["state"]) == ["joints", "wrist_orientation"]
    assert list(meta["action"]) == ["joints", "gripper"]


def test_ungrouped_sources_are_named_after_their_topics():
    meta = modality(parse_contract(CONTRACT))
    assert list(meta["state"]) == ["joint_states", "imu"]
    assert list(meta["action"]) == ["arm", "gripper"]


def test_another_numeric_observation_key_is_a_state_group_under_its_own_column():
    imu_key = CONTRACT.replace(
        """    - channel: {topic: /arm/imu, type: sensor_msgs/msg/Imu}
      align: {strategy: hold, timeline: receive}
      select: [orientation.x, orientation.y, orientation.z, orientation.w]
      kind: quaternion
""",
        "",
    ).replace(
        """actions:""",
        """  observation.imu:
    channel: {topic: /arm/imu, type: sensor_msgs/msg/Imu}
    align: {strategy: hold, timeline: receive}
    select: [orientation.x, orientation.y, orientation.z, orientation.w]
    kind: quaternion
actions:""",
    )
    meta = modality(parse_contract(imu_key))
    assert list(meta["state"]) == ["state", "imu"]
    assert meta["state"]["imu"] == {
        "start": 0,
        "end": 4,
        "original_key": "observation.imu",
        "dtype": "float64",
        "rosetta_normalization": "min_max",
        "rotation_type": "quaternion",
    }


def test_a_contract_without_an_action_is_refused():
    no_action = CONTRACT[: CONTRACT.index("actions:")]
    with pytest.raises(ValueError, match=r"no \['action'\]"):
        modality(parse_contract(no_action))


def test_a_contract_with_another_action_key_is_refused():
    # starVLA trains on action alone: a policy would never learn to drive the base.
    with_base = (
        CONTRACT
        + """  action.base:
    channel: {topic: /cmd_vel, type: geometry_msgs/msg/Twist}
    align: {strategy: hold, timeline: receive}
    select: [linear.x]
"""
    )
    with pytest.raises(ValueError, match="this contract has action.base too"):
        modality(parse_contract(with_base))


def test_a_depth_camera_is_refused():
    # starVLA would decode its one channel as RGB video.
    with_depth = CONTRACT.replace(
        "observations:\n",
        """observations:
  observation.images.depth:
    channel: {topic: /depth, type: sensor_msgs/msg/Image, dtype: depth}
    align: {strategy: hold, timeline: receive}
    range: [0.2, 4.0]
    apply: [{resize: [16, 16]}]
""",
    )
    with pytest.raises(ValueError, match="observation.images.depth is a depth image"):
        modality(parse_contract(with_depth))


def test_a_lerobot_port_gets_the_modality_of_its_embedded_contract(tmp_path):
    contract_path = tmp_path / "robot.yaml"
    contract_path.write_text(CONTRACT)
    writer = LeRobotDatasetWriter()
    writer.open(contract=parse_contract(CONTRACT), repo_id="arm", root=tmp_path / "out", contract_path=contract_path)
    # 64 px, not smaller: the SVT-AV1 encoder in PyPI's FFmpeg build dies
    # with a floating-point exception on 16 px frames, taking pytest with it.
    for i in range(3):
        writer.add_frame(
            {
                "observation.images.wrist": np.full((64, 64, 3), i, np.uint8),
                "observation.state": np.arange(6, dtype=np.float64) + i,
                "action": np.array([0.1 * i, 0.2 * i, float(i % 2)]),
                "is_first": np.array([i == 0]),
                "is_last": np.array([i == 2]),
                "is_terminal": np.array([i == 2]),
                "task": "stack the cubes",
            }
        )
    writer.save_episode()
    writer.finalize()

    root = tmp_path / "out" / "arm"
    # starVLA's step cache, built under an earlier modality, would outlive it.
    (root / "meta" / "steps_data_index.pkl").write_bytes(b"stale")
    main([str(root)])
    assert not (root / "meta" / "steps_data_index.pkl").exists()
    assert json.loads((root / MODALITY_PATH).read_text()) == modality(parse_contract(CONTRACT))
    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["features"]["action"]["shape"] == [3]  # what the action groups slice


def test_a_directory_without_a_rosetta_contract_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="port it with rosetta_port"):
        write_modality(tmp_path)
