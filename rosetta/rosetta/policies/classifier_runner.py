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

"""The classifier runner: one reward per tick from a model that answers each observation with one.

:class:`ClassifierRunner` is the robot side of a reward classifier. Each
tick it sends the observation to the inference node and publishes the reward
it gets back on the contract's reward channel. There is no queue: a reward
describes the observation it was computed from, so nothing is planned ahead.
A slow model stalls the tick, bounded by the host's reply timeout.
Registered as ``classifier`` under ``rosetta.policy_runners``. Its
``output`` is the contract's ``rewards`` section, which the host publishes
in place of ``actions``.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Optional

from rosetta.contract.schema import Contract
from rosetta.contract.specs import iter_observation_specs, iter_reward_as_action_specs
from rosetta.frames.layout import FrameLayout
from rosetta.frames.pacing import Ticks
from rosetta.frames.protocols import FrameIO
from rosetta.frames.recording import TaskSource

from .inference import InferenceRequest
from .link_io import check_model, check_reply, declare_inference_node, model_features
from .protocols import RunnerFeedback, RunnerResult

__all__ = ["ClassifierRunner"]


class ClassifierRunner:
    """PolicyRunner that publishes one reward per tick from a model behind an inference link."""

    output = "rewards"

    def __init__(self) -> None:
        self._host = None
        self._contract: Optional[Contract] = None
        self._link = None
        self._reward_key = ""
        self._reward_names: list[str] = []
        self._published = 0
        self._inference_s = 0.0
        self._halt = threading.Event()
        self._session: str | None = None  # the current or last run's, for request_stop

    def setup(self, host, contract: Contract) -> None:
        """Check the contract has one reward key and open the link to the inference node."""
        self._host = host
        self._contract = contract
        layout = FrameLayout(list(iter_reward_as_action_specs(contract)))
        if len(layout.keys) != 1:
            raise ValueError(
                f"A classifier answers one reward, and the contract has {len(layout.keys)} reward keys: "
                f"{', '.join(layout.keys)}."
            )
        (self._reward_key,) = layout.keys
        self._reward_names = list(layout[self._reward_key].names)
        observations = FrameLayout(list(iter_observation_specs(contract)))
        self._observations = {key: observations[key].category for key in observations.keys}
        self._link = host.inference_link(declare_inference_node(host))

    def teardown(self) -> None:
        """Nothing to release: the host closes the link."""
        self._link = None

    def run(self, frames: FrameIO, *, task: str, stop_event: threading.Event) -> RunnerResult:
        """Publish one reward per tick, each from the observation sampled that tick."""
        self._halt.clear()
        self._published = 0
        self._inference_s = 0.0
        try:
            caps = self._link.capabilities()
        except TimeoutError as e:
            return RunnerResult(False, str(e))
        problem = check_model(caps, self._contract, self._host.logger)
        if problem:
            return RunnerResult(False, problem)
        session = self._session = uuid.uuid4().hex
        # The goal's task, until a task channel brings one (the porter's rule).
        tasks = TaskSource(task)
        ticks = Ticks(frames.clock, self._contract.fps, stop_event, self._halt)
        while ticks.wait():
            if not frames.warmed_up:
                continue
            frame = frames.sample_frame()
            if "task" in frame:
                tasks.update(frame["task"])
            features = model_features(frame, self._observations)
            request = InferenceRequest(session, uuid.uuid4().hex, tasks.task, features)
            sent = time.monotonic()
            try:
                reply = self._link.infer(request)
                self._inference_s = time.monotonic() - sent
            except InterruptedError:
                break  # request_stop ended the session while the request waited
            except TimeoutError as e:
                if stop_event.is_set() or self._halt.is_set():
                    break  # asked to stop while waiting: not a failure
                return RunnerResult(False, str(e))
            problem = check_reply(reply, self._reward_key, self._reward_names)
            if not problem and (reply.actions.shape[0] != 1 or reply.execution_steps != 1):
                problem = (
                    f"The model answered with a chunk of {reply.actions.shape[0]} steps; "
                    "a classifier answers one reward per observation"
                )
            if problem:
                return RunnerResult(False, problem)
            frames.publish_frame({self._reward_key: reply.actions[0]})
            self._published += 1
        return RunnerResult(True, "Stopped")

    def request_stop(self) -> None:
        """End the tick loop and the run's session on the link; ``run`` clears this on entry."""
        self._halt.set()
        if self._session is not None:
            self._link.cancel(self._session)

    def feedback(self) -> RunnerFeedback:
        """Rewards published this run, and the last reply's round trip. Nothing is queued."""
        return RunnerFeedback(0, self._published, self._inference_s)
