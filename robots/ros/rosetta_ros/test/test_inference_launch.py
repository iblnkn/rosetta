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

"""inference_launch.py under a pushed namespace: the node lands in it.

The runner's link names the inference node relatively (``inference``), so a
runner and an inference node launched under one namespace find each other
only if the node's ``~/request`` and ``~/reply`` resolve there. The node
stays unconfigured, so no checkpoint is needed: its name is what decides
where its topics resolve (test_inference_node.py checks they do).
"""

import os
import time
import unittest

import launch
import launch_testing.actions
import pytest
from ament_index_python.packages import get_package_share_directory
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import PushRosNamespace

NAMESPACE = "/robot1"


@pytest.mark.launch_test
def generate_test_description():
    actions = []
    if os.environ.get("RMW_IMPLEMENTATION", "") == "rmw_zenoh_cpp":
        actions.append(launch.actions.ExecuteProcess(cmd=["ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"]))
    inference = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("rosetta_ros"), "launch", "inference_launch.py")
        ),
        launch_arguments={"configure": "false"}.items(),
    )
    actions += [GroupAction([PushRosNamespace(NAMESPACE), inference]), launch_testing.actions.ReadyToTest()]
    return launch.LaunchDescription(actions)


class TestInferenceLaunchNamespace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rclpy

        cls._owns_rclpy = not rclpy.ok()
        if cls._owns_rclpy:
            rclpy.init()

    @classmethod
    def tearDownClass(cls):
        import rclpy

        if cls._owns_rclpy:
            rclpy.try_shutdown()

    def test_the_inference_node_lands_in_the_pushed_namespace(self):
        from rclpy.node import Node

        probe = Node("namespace_probe")
        try:
            deadline = time.monotonic() + 15.0
            names = []
            while time.monotonic() < deadline:
                names = probe.get_node_names_and_namespaces()
                if ("inference", NAMESPACE) in names:
                    break
                time.sleep(0.1)
            self.assertIn(("inference", NAMESPACE), names)
        finally:
            probe.destroy_node()
