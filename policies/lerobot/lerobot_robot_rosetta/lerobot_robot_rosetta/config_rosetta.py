#!/usr/bin/env python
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

"""
RosettaConfig: a LeRobot ``RobotConfig`` that loads a Rosetta contract.

``config_path`` names the contract YAML; its format is in
``docs/reference/contract.md``. ``fps`` and ``id`` default to the contract's
``fps`` and ``robot_type``. With ``is_classifier``, the contract's reward
streams take the place of its actions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.robots.config import RobotConfig

from rosetta.contract.schema import Contract, load_contract
from rosetta.contract.specs import (
    ActionStreamSpec,
    ObservationStreamSpec,
    iter_action_specs,
    iter_observation_specs,
    iter_reward_as_action_specs,
)


@RobotConfig.register_subclass("rosetta")
@dataclass
class RosettaConfig(RobotConfig):
    """LeRobot RobotConfig backed by a contract YAML file."""

    config_path: str = ""
    fps: int | None = None
    is_classifier: bool = False
    # The connection runs on the simulator's clock (ros2: /clock), and the
    # robot's pacing follows it.
    use_sim_time: bool = False
    # connect() waits this long, on the robot's clock, for every observation
    # stream to deliver, then closes the robot and raises.
    warmup_timeout_s: float = 5.0

    _contract: Contract | None = field(default=None, init=False, repr=False)
    _observation_specs: list[ObservationStreamSpec] | None = field(default=None, init=False, repr=False)
    _action_specs: list[ActionStreamSpec] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()

        if self.config_path:
            self._bind(load_contract(self.config_path))

    @classmethod
    def from_contract(cls, contract: Contract, **kwargs) -> RosettaConfig:
        """Build a config around an already-loaded contract (config_path stays empty)."""
        config = cls(**kwargs)
        config._bind(contract)
        return config

    def _bind(self, contract: Contract) -> None:
        self._contract = contract

        if self.fps is None:
            self.fps = contract.fps

        if self.id is None:
            self.id = contract.robot_type

        self._observation_specs = list(iter_observation_specs(contract))
        if self.is_classifier:
            self._action_specs = list(iter_reward_as_action_specs(contract))
        else:
            self._action_specs = list(iter_action_specs(contract))

    @property
    def contract(self) -> Contract:
        if self._contract is None:
            raise ValueError("No contract loaded")
        return self._contract

    @property
    def observation_specs(self) -> list[ObservationStreamSpec]:
        if self._observation_specs is None:
            raise ValueError("No contract loaded")
        return self._observation_specs

    @property
    def action_specs(self) -> list[ActionStreamSpec]:
        if self._action_specs is None:
            raise ValueError("No contract loaded")
        return self._action_specs
