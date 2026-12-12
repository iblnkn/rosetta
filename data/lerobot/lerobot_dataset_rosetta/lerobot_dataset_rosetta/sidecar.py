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

"""Where a LeRobot dataset keeps its contract.

:class:`~lerobot_dataset_rosetta.dataset_writer.LeRobotDatasetWriter` copies
the contract to :data:`LEROBOT_CONTRACT_SIDECAR_PATH` in each dataset, and
``rosetta-lerobot-train`` copies it into each checkpoint, where
:func:`rosetta.contract.sidecar.checkpoint_contract` finds it.
"""

from rosetta.contract.sidecar import CONTRACT_SIDECAR_FILENAME

__all__ = ["LEROBOT_CONTRACT_SIDECAR_PATH", "READER_DATASET_NAMESPACE"]

LEROBOT_CONTRACT_SIDECAR_PATH = f"meta/{CONTRACT_SIDECAR_FILENAME}"
"""Repo-relative sidecar path in the LeRobot dataset layout (extra file under ``meta/``)."""

READER_DATASET_NAMESPACE = "rosetta-lerobot-train"
"""Namespace of the placeholder ``--dataset.repo_id`` that ``rosetta-lerobot-train`` sets.

A checkpoint trained from a frame reader has no dataset to point back to; its
contract is the copy in the checkpoint.
"""
