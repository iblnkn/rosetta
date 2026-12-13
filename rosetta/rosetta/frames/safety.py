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


"""What an action stream publishes when the policy stops producing actions.

The contract declares it per channel (``safety: none``, ``zeros`` or
``hold``); this is the one place that reads the declaration, so every robot
interface secures the robot the same way.
"""

from __future__ import annotations

import numpy as np

from rosetta.contract.schema import SafetyBehavior
from rosetta.contract.specs import ActionStreamSpec

__all__ = ["safety_command"]


def safety_command(spec: ActionStreamSpec, last_sent: np.ndarray | None) -> np.ndarray | None:
    """The command to publish on ``spec`` when the policy goes quiet, or None to publish nothing.

    ``none``: nothing. ``hold``: ``last_sent``, the stream's last command in
    action space, and nothing before there is one: the robot is still where
    its controller last put it, and zeros would be a pose to move to.
    ``zeros``: action-space zeros. Either vector then goes through the
    inverse operators like any command, so a declared ``clamp`` still bounds
    it.
    """
    safety = spec.source.channel.safety
    if safety == SafetyBehavior.HOLD:
        return last_sent
    if safety == SafetyBehavior.ZEROS:
        return np.zeros(spec.dim)
    return None
