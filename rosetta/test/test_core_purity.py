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

"""Core's purity: it imports without ROS.

Core (``rosetta.contract``, ``rosetta.frames``, ``rosetta.data``, ``rosetta.policies``,
``rosetta.robots``) imports without any ROS dependency, so dataset writers, policy runners
and robot interfaces other than ROS 2 are usable and testable without ROS.
"""

import subprocess
import sys

NO_RCLPY_PROBE = """
import sys
import rosetta
import rosetta.arrays
import rosetta.codecs
import rosetta.contract.robot_interface
import rosetta.contract.schema
import rosetta.contract.sidecar
import rosetta.contract.specs
import rosetta.errors
import rosetta.frames.codecs
import rosetta.frames.ingest
import rosetta.frames.layout
import rosetta.frames.recording
import rosetta.frames.pacing
import rosetta.contract.naming
import rosetta.frames.protocols
import rosetta.frames.resample
import rosetta.frames.safety
import rosetta.operators
import rosetta.plugins
import rosetta.data
import rosetta.data.porting
import rosetta.data.protocols
import rosetta.data.readers
import rosetta.data.stats
import rosetta.policies
import rosetta.policies.chunk_runner
import rosetta.policies.chunking
import rosetta.policies.classifier_runner
import rosetta.policies.inference
import rosetta.policies.link_io
import rosetta.policies.registry
import rosetta.robots.protocols
assert 'rclpy' not in sys.modules, 'rclpy leaked into the core import graph'
assert 'rosidl_runtime_py' not in sys.modules, 'rosidl leaked into the core import graph'
assert 'torch' not in sys.modules, 'an accelerator library leaked into the core import graph'
assert 'lerobot' not in sys.modules, 'LeRobot leaked into the core import graph'
assert 'rerun' not in sys.modules, 'Rerun leaked into the core import graph'
"""


def test_core_imports_without_rclpy():
    # A subprocess gives a clean sys.modules regardless of what this test
    # session has already imported.
    subprocess.run([sys.executable, "-c", NO_RCLPY_PROBE], check=True)
