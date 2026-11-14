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

"""The robot side of a policy run needs no policy framework installed.

policy_runner_node configures with its default runner, core's ``chunk``,
and nothing on that path imports LeRobot or torch. A ROS 2 machine with
``rosetta`` and ``rosetta_ros`` runs the robot side; the framework lives
with the model, in inference_node.
"""

import subprocess
import sys

CONTRACT = """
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

PROBE = """
import sys
import rclpy
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.parameter import Parameter
from rosetta_ros.nodes.policy_runner_node import PolicyRunnerNode

rclpy.init()
node = PolicyRunnerNode(parameter_overrides=[Parameter("contract_path", value=sys.argv[1])])
try:
    assert node.on_configure(None) == TransitionCallbackReturn.SUCCESS
    assert node.get_parameter("runner").value == "chunk"
    assert node.get_parameter("chunk.refill_seconds").value == 0.5, "the chunk runner declared its settings"
finally:
    node.destroy_node()
    rclpy.try_shutdown()
for name in ("lerobot", "torch"):
    assert name not in sys.modules, f"{name} was imported on the robot side"
"""


def test_the_node_configures_with_its_default_runner_and_no_framework_imported(tmp_path):
    # A subprocess gives a clean sys.modules and its own rclpy context,
    # whatever this test session has imported already.
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(CONTRACT)
    proc = subprocess.run(
        [sys.executable, "-c", PROBE, str(contract_path)], check=False, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
