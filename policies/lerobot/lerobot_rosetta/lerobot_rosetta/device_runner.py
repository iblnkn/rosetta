# Copyright 2025 Isaac Blankenau
# Portions copyright 2026 The HuggingFace Inc. team: DevicePolicyRunner._batch
# is LeRobot 0.7.0's PolicyRunner._batch (lerobot/inference/policy_runner.py),
# modified to take torch tensors.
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

"""LeRobot's PolicyRunner, taking observations already in device memory.

LeRobot 0.7's ``PolicyRunner`` reads numpy only: ``ObservationSnapshot``
copies every feature to numpy, and ``PolicyRunner._batch`` checks and
converts with numpy (``lerobot/inference/policy_runner.py:206-226`` and
``contracts.py:107-112`` in 0.7.0). Everything after ``_batch`` (the
processors and ``predict_chunk``) already takes torch tensors on any device.

:class:`DevicePolicyRunner` overrides ``_batch`` alone. A snapshot whose
features are all numpy goes through LeRobot's own ``_batch`` unchanged. One
with a torch tensor or any DLPack array is checked and converted with torch,
on the device it arrived on, by the same rules. Such a snapshot is an
:class:`Observation`, not an ``ObservationSnapshot``, which would copy it
back to the host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from lerobot.inference import PolicyRunner

__all__ = ["DevicePolicyRunner", "Observation"]


@dataclass(frozen=True)
class Observation:
    """What ``PolicyRunner.predict`` reads from a snapshot, with features left where they are."""

    features: dict[str, Any]
    capture_time: float = 0.0
    task: str = ""
    task_version: int = 0
    observation_id: str = ""


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    return torch.from_dlpack(value)


class DevicePolicyRunner(PolicyRunner):
    """A ``PolicyRunner`` whose ``_batch`` also takes device arrays."""

    def _batch(self, observation: Any) -> dict[str, Any]:
        if all(isinstance(value, np.ndarray) for value in observation.features.values()):
            return super()._batch(observation)
        # LeRobot's _batch, with each numpy step done in torch.
        if set(observation.features) != {feature.name for feature in self.capabilities.features}:
            raise ValueError("Observation feature names differ from the serving contract.")
        if len(observation.task) > self.max_text_input:
            raise ValueError("Instruction exceeds the configured text-input limit.")
        batch: dict[str, Any] = {}
        for feature in self.capabilities.features:
            tensor = _as_tensor(observation.features[feature.name])
            if tuple(tensor.shape) != feature.shape or tensor.dtype != _TORCH_DTYPES[feature.dtype]:
                raise ValueError(f"Observation shape/dtype differs from the serving contract: {feature.name}.")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Observation contains non-finite values: {feature.name}.")
            if feature.kind == "rgb":
                tensor = tensor.permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
            batch[feature.name] = tensor.unsqueeze(0)
        batch["task"] = [observation.task]
        batch["robot_type"] = self.robot_type
        return batch


_TORCH_DTYPES = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int32": torch.int32,
    "int64": torch.int64,
    "float32": torch.float32,
    "float64": torch.float64,
}
"""FeatureSpec's dtypes (``lerobot/utils/feature_spec.py`` in 0.7.0) as torch dtypes."""
