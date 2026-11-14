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

"""on_configure with no contract_path: the node runs on the rosetta_contract.yaml
in the pretrained_name_or_path directory, and fails the transition when there is
none. Failures are ERROR, not FAILURE: setup() raises and the base routes
through on_error so partial construction is torn down."""

from node_helpers import FakeRunner
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.parameter import Parameter

import rosetta_ros.nodes.policy_runner_node as node_mod
from rosetta_ros.nodes.policy_runner_node import PolicyRunnerNode

MINIMAL_CONTRACT = """
robot_type: test
robot_interface: ros2
fps: 30
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
actions:
  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
"""


CLASSIFIER_CONTRACT = (
    MINIMAL_CONTRACT
    + """
rewards:
  next.reward:
    channel: {topic: /reward, type: std_msgs/msg/Float64, dtype: float64}
    align: {strategy: hold, timeline: receive}
"""
)


def test_configure_without_contract_path_runs_on_the_checkpoints_contract(monkeypatch, tmp_path):
    (tmp_path / "rosetta_contract.yaml").write_text(MINIMAL_CONTRACT)
    monkeypatch.setattr(node_mod, "load_policy_runner", lambda name: FakeRunner())

    node = PolicyRunnerNode(parameter_overrides=[Parameter("pretrained_name_or_path", value=str(tmp_path))])
    try:
        assert node.on_configure(None) == TransitionCallbackReturn.SUCCESS
        assert "/joint_states" in {sub.topic_name for sub in node.subscriptions}
    finally:
        node.on_cleanup(None)
        node.destroy_node()


def test_configure_without_contract_path_fails_when_the_checkpoint_has_none(monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(node_mod, "load_policy_runner", lambda name: loaded.append(name) or FakeRunner())

    node = PolicyRunnerNode(parameter_overrides=[Parameter("pretrained_name_or_path", value=str(tmp_path))])
    try:
        assert node.on_configure(None) == TransitionCallbackReturn.ERROR
    finally:
        node.destroy_node()

    assert loaded == []  # the plain configuration error never waits on a runner's import


def test_configure_with_no_contract_and_no_checkpoint_fails_before_loading_a_runner(monkeypatch):
    loaded = []
    monkeypatch.setattr(node_mod, "load_policy_runner", lambda name: loaded.append(name) or FakeRunner())

    node = PolicyRunnerNode()
    try:
        assert node.on_configure(None) == TransitionCallbackReturn.ERROR
    finally:
        node.destroy_node()

    assert loaded == []


class FakeClassifier(FakeRunner):
    output = "rewards"


def test_a_runner_whose_output_is_rewards_publishes_to_the_reward_topics(monkeypatch, tmp_path):
    """The runner's output picks the bridge's section: rewards, not actions."""
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(CLASSIFIER_CONTRACT)
    monkeypatch.setattr(node_mod, "load_policy_runner", lambda name: FakeClassifier())

    node = PolicyRunnerNode(parameter_overrides=[Parameter("contract_path", value=str(contract_path))])
    try:
        assert node.on_configure(None) == TransitionCallbackReturn.SUCCESS
        published = {pub.topic_name for pub in node.publishers}
        assert "/reward" in published
        assert "/cmd" not in published
    finally:
        node.on_cleanup(None)
        node.destroy_node()
