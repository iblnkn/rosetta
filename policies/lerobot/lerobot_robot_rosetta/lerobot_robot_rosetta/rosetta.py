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
Rosetta: a LeRobot Robot over a live robot's frames.

This module presents a :class:`~rosetta.frames.protocols.Connection` as a
LeRobot Robot, for LeRobot's own tools hosting the run. ``connect()`` opens
the robot through the contract's robot interface
(``RobotInterface.connect``), ``reset()`` clears it between episodes and
``disconnect()`` closes it. It translates between the frame dict
({contract_key: array | str}) and LeRobot's flattened observation/action
shape: images by short key, state and action as individual namespaced
floats. LeRobot's observations are numpy, so this is where an image
delivered in device memory comes to the host. It imports no robot
middleware.
"""

from __future__ import annotations

import logging
import time
from functools import cached_property
from typing import Optional

import numpy as np
from lerobot.processor import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from rosetta.arrays import to_host
from rosetta.contract.naming import IMAGE_KEY_PREFIX
from rosetta.frames.layout import FrameLayout
from rosetta.frames.pacing import Ticks
from rosetta.frames.protocols import Connection, RobotClock
from rosetta.robots.protocols import load_robot_interface

from .config_rosetta import RosettaConfig

WARMUP_POLL_SEC = 0.02


def ensure_live_observation_layout(observation_specs, action_specs=()) -> None:
    """Reject contracts the live LeRobot stack silently mangles.

    lerobot's hw_to_dataset_features collapses ALL numeric observation leaves
    into a single ``observation.state`` feature (and all action leaves into
    one ``action``), while rosetta's offline datasets keep one feature per
    contract key (the layout LeRobot policies actually expect —
    ``observation.environment_state`` is a distinct policy input). A policy
    trained on the ported dataset would therefore receive missing, misshaped,
    or misrouted inputs live. Fail loudly at connect/setup instead. Counting
    KEYS (not specs) keeps multi-topic aggregation under one key working.
    """
    obs_layout = FrameLayout(list(observation_specs))
    act_layout = FrameLayout(list(action_specs)) if action_specs else None
    numeric_keys = [k for k in obs_layout.keys if obs_layout[k].category == "numeric"]
    action_keys = list(act_layout.keys) if act_layout else []
    problems = []
    if len(numeric_keys) > 1:
        problems.append(f"{len(numeric_keys)} numeric observation keys ({numeric_keys})")
    if len(action_keys) > 1:
        problems.append(f"{len(action_keys)} action keys ({action_keys})")

    # Select-less numeric streams have no selector names, and the live stack
    # derives its motor/feature names from selector names — so such a stream
    # is silently dropped live while the offline dataset keeps it.
    nameless = [spec for layout in (obs_layout, act_layout) if layout is not None for spec in layout.nameless_specs]
    selectless = [f"'{s.key}' (topic {s.source.channel.topic})" for s in nameless if s.source.shape is None]
    tensors = [f"'{s.key}' (topic {s.source.channel.topic})" for s in nameless if s.source.shape is not None]
    if selectless:
        problems.append(f"numeric streams without select: ({', '.join(selectless)})")
    if tensors:
        # LeRobot's Robot features are per-name floats and (H, W, C) camera
        # images, so it has no way to declare an unnamed tensor.
        problems.append(
            f"tensor streams with a declared shape, which LeRobot's Robot API cannot declare: ({', '.join(tensors)})"
        )
    if problems:
        raise ValueError(
            f"Contract declares {' and '.join(problems)}, which the live "
            f"LeRobot stack silently mangles: it collapses all numeric "
            f"observations into a single 'observation.state' feature and all "
            f"actions into a single 'action' feature (lerobot "
            f"hw_to_dataset_features), and it derives motor names from "
            f"selector names, dropping select-less numeric streams entirely — "
            f"while rosetta datasets keep every key. A policy trained on the "
            f"ported dataset would receive missing, misrouted, or misshaped "
            f"inputs live. Merge numeric streams under one key per role "
            f"(values concatenate in declaration order) and give every "
            f"numeric stream a select:, or deploy with a policy runner "
            f"that preserves per-key layout."
        )


class Rosetta(Robot):
    """LeRobot Robot over a live robot's frames, opened through the contract's robot interface."""

    config_class = RosettaConfig
    name = "rosetta"

    def __init__(self, config: RosettaConfig):
        super().__init__(config)
        self._config: RosettaConfig = config

        # The live robot while connected.
        self._connection: Optional[Connection] = None

        # Sim pacing: created in connect() when the clock is simulated; None on wall time
        self._obs_gate: Optional[Ticks] = None
        self._act_gate: Optional[Ticks] = None

    # -------------------- LeRobot <-> frame-dict conversion --------------------
    #
    # All name/shape derivations come from the same FrameLayout the offline
    # dataset writer uses (build_lerobot_features), so live and ported
    # features agree by construction rather than by test.

    @cached_property
    def _obs_layout(self) -> FrameLayout:
        return FrameLayout(list(self.config.observation_specs))

    @cached_property
    def _act_layout(self) -> FrameLayout:
        return FrameLayout(list(self.config.action_specs))

    @cached_property
    def _obs_vector_names(self) -> dict[str, list[str]]:
        """Numeric observation key -> ordered namespaced selector names."""
        layout = self._obs_layout
        return {key: list(layout[key].names) for key in layout.keys if layout[key].category == "numeric"}

    @cached_property
    def _obs_image_keys(self) -> dict[str, str]:
        """Image observation full key -> LeRobot short key."""
        return {
            key: key.removeprefix(IMAGE_KEY_PREFIX)
            for key in self._obs_layout.keys
            if self._obs_layout[key].category == "image"
        }

    @cached_property
    def _act_vector_names(self) -> dict[str, list[str]]:
        """Action key -> ordered namespaced selector names."""
        layout = self._act_layout
        return {key: list(layout[key].names) for key in layout.keys if layout[key].category == "numeric"}

    def _flatten_observation(self, frame: dict) -> RobotObservation:
        """Frame dict -> LeRobot observation (images by short key, state as floats)."""
        obs: RobotObservation = {}
        for key, names in self._obs_vector_names.items():
            vec = to_host(frame[key]).flatten()
            for i, name in enumerate(names):
                obs[name] = float(vec[i])
        for key, short in self._obs_image_keys.items():
            obs[short] = to_host(frame[key])  # (H, W, C) uint8, copied once if on a device
        return obs

    def _unflatten_action(self, action: RobotAction) -> dict:
        """LeRobot action (namespaced floats) -> frame dict (combined per-key vectors)."""
        action_frame: dict = {}
        for key, names in self._act_vector_names.items():
            action_frame[key] = np.array([action[name] for name in names], dtype=np.float32)
        return action_frame

    # -------------------- Features --------------------

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Feature spec: individual state values as float, images as (H, W, C) tuples.

        Image shapes come from FrameLayout.features(), which declares the
        decoded shape: (h, w, 3) for an RGB key, whatever the source encoding
        (mono8 and rgba8 are normalized to it), and (h, w, 1) for a depth key,
        which LeRobot's recorder then stores as a depth map.
        """
        features: dict[str, type | tuple] = {}
        feats = self._obs_layout.features()
        for key, short in self._obs_image_keys.items():
            features[short] = tuple(feats[key]["shape"])
        for names in self._obs_vector_names.values():
            for name in names:
                features[name] = float
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Feature spec: individual action values as float."""
        return {name: float for names in self._act_vector_names.values() for name in names}

    # -------------------- Connection state --------------------

    @property
    def is_connected(self) -> bool:
        """Returns True when ready to send/receive data."""
        return self._connection is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        """Nothing to configure: connect() opens the robot ready to run."""

    def connect(self, calibrate: bool = True) -> None:
        """Open the robot through the contract's robot interface and wait for its first observations."""
        del calibrate  # unused; the robot needs no calibration
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Live LeRobot cannot represent >1 numeric observation key (or >1
        # action key); fail loudly here instead of silently recording/serving
        # lumped features.
        ensure_live_observation_layout(self.config.observation_specs, self.config.action_specs)

        interface = load_robot_interface(self.config.contract.robot_interface)
        connection = interface.connect(
            observations=self.config.observation_specs,
            actions=self.config.action_specs,
            fps=self.config.fps,
            name=f"rosetta_{self.config.id}",
            use_sim_time=self.config.use_sim_time,
        )
        self._connection = connection
        self._make_gates(connection.clock)
        self._wait_for_warmup(connection)

    def _make_gates(self, clock: RobotClock) -> None:
        """Create the per-loop pacing gates on a simulated clock; on wall time LeRobot's loop paces itself.

        Two independent gates: LeRobot's control loop skips get_observation
        when the action queue is deep and send_action when it is empty, so a
        shared gate would halve the rate when one iteration does both.
        """
        self._obs_gate = self._act_gate = None
        if not clock.simulated:
            return
        self._obs_gate = Ticks(clock, self.config.fps)
        self._act_gate = Ticks(clock, self.config.fps)
        logging.info(
            "Pacing observations/actions at %d fps on simulated time (a stalled sim clock will block gated calls).",
            self.config.fps,
        )

    def _wait_for_warmup(self, connection: Connection) -> None:
        """Block until every observation stream has delivered a message, or fail and close.

        The bag porter skips warmup ticks, so a ported dataset never holds a
        cold bridge's zero-filled frames; the live side waits on the same
        predicate so first frames agree. A robot whose streams never all
        deliver within ``warmup_timeout_s`` on its own clock is closed, and
        ``connect()`` raises rather than serving zeros to a policy.
        """
        deadline = connection.clock.now_ns() + int(self.config.warmup_timeout_s * 1e9)
        while not connection.warmed_up:
            if connection.clock.now_ns() >= deadline:
                self._connection = None
                connection.close()
                raise TimeoutError(
                    f"Observation streams not all delivering after {self.config.warmup_timeout_s:g} s; "
                    "check that every observation topic in the contract is published"
                )
            time.sleep(WARMUP_POLL_SEC)

    def disconnect(self) -> None:
        """Stop the robot and release it. Closing sends the safety action and releases the middleware."""
        connection = self._connection
        if connection is None:
            return
        # Let go first: a close that raises has still released what it could
        # (Connection.close), so the robot reads as disconnected either way.
        self._connection = None
        connection.close()

    def reset(self) -> None:
        """Start the next episode fresh: no held observations, no held command, no pending tick."""
        if self._connection is not None:
            self._connection.reset_state()
        for gate in (self._obs_gate, self._act_gate):
            if gate is not None:
                gate.reset()

    # -------------------- Observation / Action --------------------

    def get_observation(self) -> RobotObservation:
        """
        Get current observations.

        Returns a RobotObservation with state values as individual namespaced
        floats and images by short key. Missing data is zero-filled.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._obs_gate is not None:
            self._obs_gate.wait()
        return self._flatten_observation(self._connection.sample_frame())

    def send_action(self, action: RobotAction) -> RobotAction:
        """
        Publish an action to the robot.

        action is keyed by namespaced selector names. Returns the values sent.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._act_gate is not None:
            self._act_gate.wait()
        self._connection.publish_frame(self._unflatten_action(action))
        # Echo back the values sent, as the namespaced floats LeRobot recorded.
        return {name: action[name] for names in self._act_vector_names.values() for name in names}

    @property
    def config(self) -> RosettaConfig:
        return self._config

    @config.setter
    def config(self, value: RosettaConfig) -> None:
        self._config = value
