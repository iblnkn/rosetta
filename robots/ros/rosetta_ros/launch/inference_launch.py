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

r"""
Launch file for InferenceNode - runs a trained model for a policy runner.

This is a lifecycle node. By default, it auto-configures (loading the model)
and auto-activates. policy_runner_launch.py includes this file, so a runner
and its inference node start together. Launch it alone to run the model on
another machine in the same ROS 2 graph, and start the runner with
launch_inference_node:=false.

Usage:
    ros2 launch rosetta_ros inference_launch.py pretrained_name_or_path:=/path/to/model

    # On a machine without CUDA
    ros2 launch rosetta_ros inference_launch.py device:=cpu
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode

from rosetta_ros.launch_utils import autostart_handlers, typed_config, yaml_params

DEFAULT_PARAMS = os.path.join(get_package_share_directory("rosetta_ros"), "params", "inference.yaml")


def launch_setup(context, *args, **kwargs):
    """Build the node with the non-empty launch arguments over the params files."""
    params_file = LaunchConfiguration("inference_params_file").perform(context)
    overrides = {}
    pretrained_name_or_path = LaunchConfiguration("pretrained_name_or_path").perform(context)
    if pretrained_name_or_path:
        overrides["pretrained_name_or_path"] = pretrained_name_or_path
    device = LaunchConfiguration("device").perform(context)
    if device:
        overrides["model.device"] = device
    if LaunchConfiguration("use_sim_time").perform(context):
        overrides["use_sim_time"] = typed_config(context, "use_sim_time", bool)

    node = LifecycleNode(
        package="rosetta_ros",
        executable="inference_node",
        name="inference",
        namespace="",
        output="both",
        emulate_tty=True,
        # Dicts, not a path, so the params apply under a namespace too (see yaml_params).
        parameters=[yaml_params(DEFAULT_PARAMS, "inference"), yaml_params(params_file, "inference"), overrides],
        arguments=["--ros-args", "--log-level", LaunchConfiguration("log_level").perform(context)],
    )
    return [node, *autostart_handlers(node, context)]


def generate_launch_description():
    """Generate the launch description for the inference node."""
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "inference_params_file",
                default_value=DEFAULT_PARAMS,
                description="Parameters YAML layered over the package defaults (keys under inference)",
            ),
            DeclareLaunchArgument(
                "pretrained_name_or_path",
                default_value="",
                description="Path or HF repo ID of the trained model (empty = use params file value)",
            ),
            DeclareLaunchArgument(
                "device",
                default_value="",
                description="Device to run the model on, e.g. cuda, cuda:1, cpu (empty = use params file value)",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="",
                description="Use simulated time from /clock topic (empty = use params file value)",
            ),
            DeclareLaunchArgument("log_level", default_value="info", description="Logging level"),
            DeclareLaunchArgument("configure", default_value="true", description="Auto-configure node on startup"),
            DeclareLaunchArgument(
                "activate",
                default_value="true",
                description="Auto-activate node after configure (requires configure:=true)",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
