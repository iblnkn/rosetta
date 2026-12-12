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

"""OutputForwarder: whoever has control drives every action topic, once per message, and rewards follow the label.

Rewards cross the forwarder through the contract's codec, as commands do. A
reward channel may carry ``select`` and ``apply`` like any other: the
classifier's value is read through the spec and a human's is encoded through
it, so the recorded reward stream is in the contract's units whichever side
wrote it.
"""

import math

import pytest
from forwarder_fakes import STONE, Controls, FakeNode, forwarder
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from rosetta.contract.schema import load_contract, parse_contract
from rosetta_ros_hil.forwarding import OutputForwarder
from rosetta_ros_hil.hil_episode import Control

ARM = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_pitch", "wrist_roll", "wrist_yaw"]


@pytest.fixture
def stone():
    return forwarder(load_contract(STONE))


def _arm(positions):
    return JointState(name=ARM, position=positions)


def test_policy_output_reaches_every_action_topic(stone):
    node, _ = stone
    commands = {"/arm/joint_commands": _arm([0.1] * 6), "/gripper/command": Float64(data=1.0)}
    commands["/cmd_vel"] = TwistStamped()
    for topic, msg in commands.items():
        node.deliver(f"/hil/policy{topic}", msg)
    assert {topic: node.published[topic] for topic in commands} == {t: [m] for t, m in commands.items()}


def test_policy_output_is_dropped_while_the_human_drives(stone):
    node, control = stone
    control.now = Control.TELEOP
    node.deliver("/hil/policy/arm/joint_commands", _arm([0.1] * 6))
    assert node.published["/arm/joint_commands"] == []


def test_teleop_input_is_ignored_while_the_policy_drives(stone):
    node, _ = stone
    node.deliver("/human/leader_arm/joint_states", _arm([0.1] * 6))
    assert node.published["/arm/joint_commands"] == []


@pytest.mark.parametrize("who", [Control.POLICY, Control.TELEOP])
def test_feedback_reaches_the_device_whoever_drives(stone, who):
    node, control = stone
    control.now = who
    node.deliver("/arm/joint_states", _arm([0.6, 0.5, 0.4, 0.3, 0.2, 0.1]))
    (feedback,) = node.published["/human/leader_arm/joint_feedback"]
    assert list(feedback.position) == pytest.approx([0.6, 0.5, 0.4, 0.3, 0.2, 0.1])


SHARED_TOPIC = """\
robot_type: t
robot_interface: ros2
fps: 10
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.a]
actions:
  action:
    - channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.a]
    - channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.b]
"""

TELEOP_ON_SHARED_TOPIC = """\
teleop:
  input:
    - target: /cmd
      channel: {topic: /leader, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.a]
"""


def _load(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return load_contract(path)


def test_a_topic_shared_by_two_sources_is_forwarded_once(tmp_path):
    node, _ = forwarder(_load(tmp_path, SHARED_TOPIC))
    node.deliver("/hil/policy/cmd", JointState(name=["a", "b"], position=[1.0, 2.0]))
    assert len(node.published["/cmd"]) == 1


def test_teleop_onto_a_shared_topic_is_rejected_and_cleaned_up(tmp_path):
    contract = _load(tmp_path, SHARED_TOPIC + TELEOP_ON_SHARED_TOPIC)
    node = FakeNode()
    with pytest.raises(ValueError, match="exactly one"):
        OutputForwarder(node, contract, "/hil/policy", Controls())
    assert node.destroyed == 2  # the /cmd publisher and the /hil/policy/cmd subscription it had made


REWARDS = """\
robot_type: t
robot_interface: ros2
fps: 10
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.a]
actions:
  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.a]
rewards:
  next.reward:
    channel: {topic: /reward, type: std_msgs/msg/Float64MultiArray, dtype: float64}
    align: {strategy: hold, timeline: receive}
    select: [score]
    apply: [rad2deg]
"""


@pytest.mark.parametrize("accepted", [True, False], ids=["unlabeled", "labeled"])
def test_the_classifier_reward_is_read_through_the_spec_and_forwarded_as_is_unless_a_label_holds(accepted):
    seen = []
    node, _ = forwarder(
        parse_contract(REWARDS), reward_prefix="/hil/reward", accept_reward=lambda v: seen.append(v) or accepted
    )
    msg = Float64MultiArray(data=[math.pi / 2])  # radians on the wire, degrees in the contract
    node.deliver("/hil/reward/reward", msg)
    assert seen == [pytest.approx(90.0)]
    assert node.published["/reward"] == ([msg] if accepted else [])


def test_without_a_classifier_nothing_is_read_and_a_label_still_reaches_the_reward_topic():
    node = FakeNode()
    rewards = OutputForwarder(node, parse_contract(REWARDS), "/hil/policy", Controls())
    assert "/hil/reward/reward" not in node.callbacks
    rewards.publish_reward(90.0)
    (msg,) = node.published["/reward"]
    assert isinstance(msg, Float64MultiArray)
    assert list(msg.data) == pytest.approx([math.pi / 2])  # encoded through the spec


SHARED_REWARD_TOPIC = (
    REWARDS.split("rewards:", maxsplit=1)[0]
    + """\
rewards:
  next.reward:
    - channel: {topic: /reward, type: std_msgs/msg/Float64MultiArray, dtype: float64}
      align: {strategy: hold, timeline: receive}
      select: [score]
    - channel: {topic: /reward, type: std_msgs/msg/Float64MultiArray, dtype: float64}
      align: {strategy: hold, timeline: receive}
      select: [bonus]
"""
)


def test_a_reward_topic_shared_by_two_sources_is_rejected():
    # Each source encodes a message of its own, so a label would reach the
    # topic as two messages, each with only its own fields set.
    node = FakeNode()
    with pytest.raises(ValueError, match="Reward topic '/reward' carries 2 contract sources"):
        OutputForwarder(node, parse_contract(SHARED_REWARD_TOPIC), "/hil/policy", Controls())


TRAJECTORIES = """\
robot_type: t
robot_interface: ros2
fps: 20
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.a]
actions:
  action:
    channel: {topic: /arm_traj, type: trajectory_msgs/msg/JointTrajectory}
    align: {strategy: hold, timeline: header}
    select: [position.a]
teleop:
  input:
    - target: /arm_traj
      channel: {topic: /leader_traj, type: trajectory_msgs/msg/JointTrajectory}
      align: {strategy: hold, timeline: header}
      select: [position.a]
"""


def test_a_teleop_trajectory_reaches_the_controller_on_the_action_tick_grid_and_ends_when_it_did(tmp_path):
    # Points due at 0.1 s and 0.2 s, at 20 fps: each point holds until it is due.
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    node, control = forwarder(_load(tmp_path, TRAJECTORIES))
    control.now = Control.TELEOP
    points = [
        JointTrajectoryPoint(positions=[1.0], time_from_start=Duration(nanosec=100_000_000)),
        JointTrajectoryPoint(positions=[2.0], time_from_start=Duration(nanosec=200_000_000)),
    ]
    node.deliver("/leader_traj", JointTrajectory(joint_names=["a"], points=points))

    (sent,) = node.published["/arm_traj"]
    assert [p.positions[0] for p in sent.points] == [1.0, 1.0, 2.0, 2.0]
    assert [p.time_from_start.nanosec for p in sent.points] == [50_000_000, 100_000_000, 150_000_000, 200_000_000]
