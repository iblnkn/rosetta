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

"""ClassifierRunner publishing rewards from a fake inference link.

One reward per tick on the contract's reward key; a chunk where a reward was
expected ends the run; a stop while a request waits is a stop. The fakes are
the chunk runner test's.
"""

import threading
import time

import numpy as np
from test_chunk_runner import CONTRACT, REWARDS, Frames, Host, Link, _run_until

from rosetta.contract.schema import parse_contract
from rosetta.policies.classifier_runner import ClassifierRunner
from rosetta.policies.inference import InferenceReply
from rosetta.policies.protocols import PolicyRunner

REWARD_CONTRACT = CONTRACT.split("actions:", maxsplit=1)[0] + REWARDS


def test_the_runner_implements_the_protocol_and_publishes_rewards():
    assert isinstance(ClassifierRunner(), PolicyRunner)
    assert ClassifierRunner.output == "rewards"


def test_a_run_publishes_one_reward_per_tick_on_the_reward_key(fake_interface):
    link = Link()
    link.answer = lambda request, timeout: InferenceReply(
        request_id=request.request_id, actions=np.ones((1, 1), np.float32), execution_steps=1
    )
    runner = ClassifierRunner()
    runner.setup(Host(link), parse_contract(REWARD_CONTRACT))
    frames = Frames()

    result = _run_until(runner, frames, lambda: len(frames.published) >= 5)

    assert result.success
    assert len(link.requests) >= 5
    assert all(reward.tolist() == [1.0] for reward in frames.published)
    assert runner.feedback().published_actions == len(frames.published)
    assert runner.feedback().inference_s > 0.0


def test_each_request_carries_the_frames_task_else_the_goals(fake_interface):
    link = Link()
    link.answer = lambda request, timeout: InferenceReply(
        request_id=request.request_id, actions=np.ones((1, 1), np.float32), execution_steps=1
    )
    runner = ClassifierRunner()
    runner.setup(Host(link), parse_contract(REWARD_CONTRACT))
    frames = Frames()

    def drive():
        if len(link.requests) == 2:
            frames.extra["task"] = "place"
        return len(link.requests) >= 6

    result = _run_until(runner, frames, drive)

    assert result.success
    tasks = [r.task for r in link.requests]
    assert tasks[0] == "pick" and tasks[-1] == "place"


def test_a_chunk_where_one_reward_was_expected_ends_the_run(fake_interface):
    link = Link()
    link.answer = lambda request, timeout: InferenceReply(
        request_id=request.request_id, actions=np.ones((4, 1), np.float32), execution_steps=4
    )
    runner = ClassifierRunner()
    runner.setup(Host(link), parse_contract(REWARD_CONTRACT))

    result = _run_until(runner, Frames(), lambda: False)

    assert not result.success
    assert (
        result.message == "The model answered with a chunk of 4 steps; a classifier answers one reward per observation"
    )


def test_a_stop_while_a_request_waits_ends_the_run_at_once(fake_interface):
    # request_stop ends the run's session on the link, so the stop doesn't
    # wait out the request's own timeout.
    link = Link()
    asked = threading.Event()

    def waits_for_cancel(request, timeout):
        asked.set()
        if link.canceled.wait(10.0):
            raise InterruptedError("Session canceled while waiting for /inference")
        raise TimeoutError("No reply from /inference within 10 s")

    link.answer = waits_for_cancel
    runner = ClassifierRunner()
    runner.setup(Host(link), parse_contract(REWARD_CONTRACT))
    started = time.monotonic()

    result = _run_until(runner, Frames(), asked.is_set)

    assert time.monotonic() - started < 2.0
    assert (result.success, result.message) == (True, "Stopped")
    assert link.canceled_sessions == [link.requests[0].session_id]
