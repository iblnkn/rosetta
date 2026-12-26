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

"""The rules of an episode, in core: the plan, the warmup gate, the grid, the frame, the task.

What every frame source promises (docs/explanation/design.md, "The same
code, twice"): observations gate warmup and refuse an episode when absent,
actions are warned about when silent and zero-filled when absent, a frame
carries the markers and the task, and the task is the latest string on a
task topic, else the task.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from rosetta.contract.schema import parse_contract
from rosetta.frames.layout import FrameLayout
from rosetta.frames.recording import (
    EpisodePlan,
    TaskSource,
    TickGrid,
    episode_frame,
    first_tick_at_or_after,
    warmed_up,
)
from rosetta.frames.resample import StreamBuffer

CONTRACT = """
robot_type: test
robot_interface: fake
fps: 15
observations:
  observation.state:
    channel: {topic: /joint_states, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1, j2]
actions:
  action:
    channel: {topic: /cmd, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1, j2]
rewards:
  next.reward:
    channel: {topic: /reward, type: fake/Data, dtype: float32}
    align: {strategy: hold, timeline: arrival}
tasks:
  task:
    channel: {topic: /task, type: fake/Text}
"""


@pytest.fixture
def plan(fake_interface):
    return EpisodePlan.from_contract(parse_contract(CONTRACT))


def test_the_plan_says_what_each_stream_does(plan):
    assert [s.key for s in plan.specs] == ["observation.state", "action", "next.reward"]
    assert [s.key for s in plan.policy_specs] == ["observation.state", "action"]
    assert plan.warmup_keys == {"observation.state"}
    assert plan.warn_empty_keys == {"action"}
    assert plan.task_topics == {"/task": "fake/Text"}
    assert plan.fps == 15
    assert [s.key for s in plan.warmup_specs] == ["observation.state"]


def test_an_absent_observation_refuses_the_episode_and_anything_else_zero_fills(plan):
    assert plan.absent("observation.state") == "refuse"
    assert plan.absent("action") == "zero_fill"
    assert plan.absent("next.reward") == "zero_fill"


def test_what_answers_an_observation_is_sampled_a_tick_after_it(plan):
    # The runner plays the answer to an observation from the next tick, and the
    # reward goes with that action.
    assert plan.ticks_after("observation.state") == 0
    assert plan.ticks_after("action") == 1
    assert plan.ticks_after("next.reward") == 1


def test_a_plan_over_hand_picked_specs_takes_their_fps(plan):
    picked = EpisodePlan.of(plan.specs[:1], warmup_keys=["observation.state"])
    assert picked.fps == 15
    assert picked.policy_specs == plan.specs[:1]
    with pytest.raises(ValueError, match="at least one stream"):
        EpisodePlan.of([])


def test_warmup_ends_when_every_warmup_buffer_has_a_value(plan):
    (spec,) = plan.warmup_specs
    buffers = [StreamBuffer.from_spec(spec), StreamBuffer.from_spec(spec)]
    assert not warmed_up(buffers)
    buffers[0].push(1_000, np.zeros(2))
    assert not warmed_up(buffers)
    buffers[1].push(1_000, np.zeros(2))
    assert warmed_up(buffers)
    assert warmed_up([])  # nothing gates: warm from the start


def test_the_grid_is_exact_and_counts_ticks_at_or_before_the_end():
    grid = TickGrid.from_span(100, 100 + 1_000_000_000, 15)
    assert grid.n_ticks == 16  # ticks at 0 ... 15/15 s inclusive
    assert grid.tick(15) == 100 + 1_000_000_000
    assert grid.tick(3) == 100 + 3 * 1_000_000_000 // 15
    assert grid.step_ns == 66_666_666


@pytest.mark.parametrize(
    ("t", "expected"),
    [(50, 100), (100, 100), (101, 110), (110, 110), (119, 120)],
)
def test_the_first_tick_at_or_after_a_time_on_a_fixed_step_grid(t, expected):
    assert first_tick_at_or_after(100, t, 10) == expected


def test_a_frame_carries_the_markers_and_the_task(plan):
    layout = FrameLayout(list(plan.specs))
    frame = episode_frame([np.array([1.0, 2.0]), None, None], layout, first=True, last=False, task="pick")
    assert frame["observation.state"].tolist() == [1.0, 2.0]
    assert frame["action"].tolist() == [0.0, 0.0]  # zero-filled
    assert frame["is_first"].tolist() == [True]
    assert frame["is_last"].tolist() == [False]
    assert frame["is_terminal"].tolist() == [False]
    assert frame["task"] == "pick"
    assert frame["is_first"].dtype == bool and frame["is_first"].shape == (1,)


def test_the_task_is_the_latest_string_on_a_task_topic_else_the_recordings():
    task = TaskSource("fold the towel")
    assert task.task == "fold the towel"
    assert not task.update(3)  # not a task; ignored
    assert task.task == "fold the towel"
    assert task.update("stack the cups")
    assert task.task == "stack the cups"
    assert task.update("put them away")
    assert task.task == "put them away"


def test_a_task_message_without_a_string_is_ignored_and_warned_about_once_per_topic():
    warnings = []
    task = TaskSource("fold the towel", warn=warnings.append)
    for _ in range(3):
        assert not task.take(SimpleNamespace(data=3), "/task", "std_msgs/msg/Int32")
    assert not task.take(SimpleNamespace(), "/other", "std_msgs/msg/Empty")
    assert task.take(SimpleNamespace(data="stack the cups"), "/task", "std_msgs/msg/String")

    assert warnings == [
        "task topic /task (std_msgs/msg/Int32) has no string 'data' field; ignoring",
        "task topic /other (std_msgs/msg/Empty) has no string 'data' field; ignoring",
    ]
    assert task.task == "stack the cups"
    task.clear()
    assert task.task == "fold the towel"
