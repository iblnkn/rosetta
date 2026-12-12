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
Launch file for PolicyRunnerNode and the InferenceNode it asks for actions.

Both are lifecycle nodes. By default, they auto-configure and auto-activate.
Set configure:=false activate:=false for manual lifecycle control. The
inference node comes from inference_launch.py; launch_inference_node:=false
leaves it out, for a model running on another machine in the same graph.

Configuration is loaded from params/policy_runner.yaml and
params/inference.yaml (source of truth). Launch arguments override only
deployment-specific settings (paths, device, etc.). Tuning parameters should
be set in the YAML files.

Usage:
    # Launch with default params file
    ros2 launch rosetta_ros policy_runner_launch.py

    # Use custom params file
    ros2 launch rosetta_ros policy_runner_launch.py \\
        params_file:=/path/to/custom_params.yaml

    # Override deployment-specific settings
    ros2 launch rosetta_ros policy_runner_launch.py \\
        contract_path:=/path/to/contract.yaml \\
        pretrained_name_or_path:=/path/to/model \\
        device:=cpu

    # Use the contract the checkpoint was trained with (omit contract_path)
    ros2 launch rosetta_ros policy_runner_launch.py \\
        pretrained_name_or_path:=/path/to/model

    # Manual lifecycle control
    ros2 launch rosetta_ros policy_runner_launch.py \\
        configure:=false activate:=false

    # Use an inference node started elsewhere (inference_launch.py)
    ros2 launch rosetta_ros policy_runner_launch.py \\
        launch_inference_node:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode

from rosetta_ros.launch_utils import autostart_handlers, contract_output_remaps, typed_config, yaml_params

SHARE = get_package_share_directory("rosetta_ros")
DEFAULT_PARAMS = os.path.join(SHARE, "params", "policy_runner.yaml")
INFERENCE_LAUNCH = os.path.join(SHARE, "launch", "inference_launch.py")


def launch_setup(context, *args, **kwargs):
    """Build node with conditional parameter overrides."""
    # Resolve launch configurations in context
    params_file = LaunchConfiguration("params_file").perform(context)
    contract_path = LaunchConfiguration("contract_path").perform(context)
    pretrained_name_or_path = LaunchConfiguration("pretrained_name_or_path").perform(context)
    buffer_backends = LaunchConfiguration("buffer_backends").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    log_level = LaunchConfiguration("log_level").perform(context)
    output_prefix = LaunchConfiguration("output_prefix").perform(context)

    # YAML first; overrides carry only the non-empty launch args (empty =
    # keep the params-file value). An empty contract_path everywhere makes the
    # node fall back to the contract the checkpoint was trained with.
    overrides = {}
    if contract_path:
        overrides["contract_path"] = contract_path
    if pretrained_name_or_path:
        overrides["pretrained_name_or_path"] = pretrained_name_or_path
    if buffer_backends:
        overrides["buffer_backends"] = buffer_backends
    if use_sim_time:
        overrides["use_sim_time"] = typed_config(context, "use_sim_time", bool)

    policy_runner_node = LifecycleNode(
        package="rosetta_ros",
        executable="policy_runner_node",
        name="policy_runner",
        namespace="",
        output="both",
        emulate_tty=True,
        # Loaded as dicts, not a file path: a params file's top-level node key
        # matches only the root-namespace node, so a path would be inert when
        # this file is included under a namespace. params_file layers over the
        # package defaults, so it only needs the keys it changes.
        parameters=[yaml_params(DEFAULT_PARAMS, "policy_runner"), yaml_params(params_file, "policy_runner"), overrides],
        remappings=contract_output_remaps(contract_path, output_prefix),
        arguments=["--ros-args", "--log-level", log_level],
    )

    # The inference node loads the checkpoint the runner is configured with:
    # the launch argument, else the runner's params files. It sees this file's
    # other launch arguments (device, use_sim_time, log_level, configure,
    # activate) and its own params file.
    runner_params = {**yaml_params(DEFAULT_PARAMS, "policy_runner"), **yaml_params(params_file, "policy_runner")}
    checkpoint = pretrained_name_or_path or runner_params.get("pretrained_name_or_path", "")
    inference = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(INFERENCE_LAUNCH),
        launch_arguments={"pretrained_name_or_path": checkpoint}.items(),
        condition=IfCondition(LaunchConfiguration("launch_inference_node")),
    )

    return [policy_runner_node, *autostart_handlers(policy_runner_node, context), inference]


def generate_launch_description():
    """Generate the launch description for policy_runner_node."""
    # Declare launch arguments
    # Only deployment-specific settings are exposed as launch args
    # Algorithm/tuning parameters should be set in the params YAML file
    launch_description = [
        # Parameters file path - source of truth for tuning params
        DeclareLaunchArgument(
            "params_file",
            default_value=DEFAULT_PARAMS,
            description="Parameters YAML layered over the package defaults (keys under policy_runner)",
        ),
        # Deployment-specific paths
        DeclareLaunchArgument(
            "contract_path",
            default_value="",  # Empty = params file value, else the checkpoint's contract
            description="Path to robot contract YAML file (empty = params file value, else the checkpoint's contract)",
        ),
        DeclareLaunchArgument(
            "pretrained_name_or_path",
            default_value="",  # Empty = use value from params file
            description="Path or HF repo ID of trained policy (empty = use params file value)",
        ),
        DeclareLaunchArgument(
            "buffer_backends",
            default_value="",  # Empty = use value from params file
            description="rosidl buffer backends subscriptions accept, e.g. cuda (empty = use params file value)",
        ),
        # Inference node
        DeclareLaunchArgument(
            "launch_inference_node",
            default_value="true",
            description="Start the inference node too (false = use one started elsewhere)",
        ),
        DeclareLaunchArgument(
            "inference_params_file",
            default_value=os.path.join(SHARE, "params", "inference.yaml"),
            description="Inference node parameters YAML layered over its package defaults (keys under inference)",
        ),
        DeclareLaunchArgument(
            "device",
            default_value="",  # Empty = use value from params file
            description="Device the inference node runs the model on, e.g. cuda, cuda:1, cpu "
            "(empty = use inference params file value)",
        ),
        # Runtime settings
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="",  # Empty = use value from params file
            description="Use simulated time from /clock topic (empty = use params file value)",
        ),
        DeclareLaunchArgument(
            "output_prefix",
            default_value="",
            description="Publish every contract action and reward topic under this prefix instead, "
            "e.g. /hil/policy for a mux between the runner and the robot (empty = the contract's topics)",
        ),
        DeclareLaunchArgument(
            "log_level",
            default_value="info",
            description="Logging level (debug, info, warn, error)",
        ),
        # Lifecycle control
        DeclareLaunchArgument("configure", default_value="true", description="Auto-configure node on startup"),
        DeclareLaunchArgument(
            "activate",
            default_value="true",
            description="Auto-activate node after configure (requires configure:=true)",
        ),
    ]

    # Use OpaqueFunction to build node with conditional parameter overrides
    launch_description.append(OpaqueFunction(function=launch_setup))

    return LaunchDescription(launch_description)
