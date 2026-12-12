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

"""Rosetta's LeRobot policy model.

The model (:mod:`.model`, registered as ``lerobot`` under
``rosetta.policy_models``) loads a LeRobot checkpoint and predicts action
chunks, in ``inference_node``. The robot side that plays them is core's
chunk runner (:mod:`rosetta.policies.chunk_runner`), so this package is
needed only where the model runs. The dataset writer is in
lerobot_dataset_rosetta. Deliberately NOT named with a 'lerobot_robot_*'/
'lerobot_teleoperator_*' prefix so LeRobot's register_third_party_plugins()
does not import it; the LeRobot-discovered Robot plugin lives in
lerobot_robot_rosetta.

Import from the submodules. This module imports nothing, and the model
imports no ROS.
"""
