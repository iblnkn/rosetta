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

"""ChunkScheduler, driven by hand on a clock the test moves.

What the chunk.* parameters promise (docs/reference/nodes.md, "Chunk
runner parameters"): a chunk is asked for when refill_seconds of actions
remain, or one round trip earlier when replies are slower; a delivered chunk
drops the rows that played since its observation and replaces the plan; a
queue that runs dry holds the robot for starvation_grace_s and then fails,
with the message the docs list.
"""

import numpy as np
import pytest

from rosetta.policies.chunking import ChunkScheduler

INTERVAL = 0.1


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def tick(self, seconds=INTERVAL):
        self.now += seconds


def scheduler(clock, **overrides):
    settings = dict(
        action_interval=INTERVAL,
        refill_seconds=0.5,
        starvation_grace_s=1.0,
        clock=clock,
    )
    settings.update(overrides)
    return ChunkScheduler(**settings)


def rows(n, value):
    """n actions [value, row index], so a popped action says which chunk and row it came from."""
    return np.stack([np.full(n, value, np.float32), np.arange(n, dtype=np.float32)], axis=1)


def ask(s, clock):
    """Observe now and open a request for it."""
    request = s.request(s.observe(clock.now))
    assert request is not None, "the scheduler refused a request it should have allowed"
    return request


def play(s, clock, n):
    """Pop n actions, one per tick."""
    played = []
    for _ in range(n):
        rows = s.pop()
        assert rows is not None, f"the queue ran dry after {len(played)} actions"
        played.append(rows[0].tolist())
        clock.tick()
    return played


# --- When to ask ---------------------------------------------------------------


def test_a_chunk_is_asked_for_once_refill_seconds_of_actions_or_fewer_remain():
    clock = Clock()
    s = scheduler(clock)
    assert s.wants_chunk()  # nothing queued yet
    assert s.deliver(ask(s, clock), rows(10, 1), 10)

    assert not s.wants_chunk()  # 1.0 s queued, refill is 0.5 s
    play(s, clock, 5)
    assert s.wants_chunk()  # 0.5 s left


def test_slow_replies_raise_the_refill_threshold_by_the_measured_round_trip():
    clock = Clock()
    s = scheduler(clock)
    request = ask(s, clock)
    clock.tick(0.8)  # the reply took 0.8 s
    assert s.deliver(request, rows(20, 1), 20)

    # A request now goes out with 0.8 + 0.1 = 0.9 s of actions left, not 0.5.
    play(s, clock, 10)
    assert not s.wants_chunk()  # 1.0 s left
    play(s, clock, 1)
    assert s.wants_chunk()


def test_one_request_in_flight_at_a_time_and_each_from_a_newer_observation():
    clock = Clock()
    s = scheduler(clock)
    observation = s.observe(clock.now)
    assert s.request(observation) is not None
    assert s.request(observation) is None  # in flight
    clock.tick()
    assert s.request(s.observe(clock.now)) is None  # still in flight


# --- The plan a request carries ---------------------------------------------


def test_the_plan_says_which_reply_is_playing_how_far_it_got_and_what_remains():
    clock = Clock()
    s = scheduler(clock, refill_seconds=5.0)
    first = ask(s, clock)
    assert first.plan is None  # nothing queued yet
    clock.tick(0.25)  # the reply took 2.5 ticks
    assert s.deliver(first, rows(10, 1), 10)
    play(s, clock, 3)

    second = ask(s, clock)
    plan = second.plan
    assert (plan.reply_id, plan.played, plan.delay) == (first.request_id, 3, 3)
    assert plan.remaining.tolist() == rows(10, 1)[3:].tolist()

    play(s, clock, 2)
    assert s.deliver(second, rows(10, 2), 10)  # rows 0 and 1 of it are the past
    plan = ask(s, clock).plan
    assert (plan.reply_id, plan.played) == (second.request_id, 2)
    assert plan.remaining.tolist() == rows(10, 2)[2:].tolist()


def test_the_plan_starts_at_the_observation_the_reply_is_aligned_to():
    clock = Clock()
    s = scheduler(clock, refill_seconds=5.0)
    first = ask(s, clock)
    clock.tick(0.25)
    assert s.deliver(first, rows(10, 1), 10)
    play(s, clock, 3)
    observation = s.observe(clock.now)
    play(s, clock, 1)  # a tick passes before the worker sends it

    plan = s.request(observation).plan
    assert plan.played == 3  # row 3 was still to play when the observation was taken
    assert plan.remaining.tolist() == rows(10, 1)[3:].tolist()
    assert plan.delay == 1 + 3  # the row played since, and the 2.5-tick round trip


# --- Where a chunk joins the queue ------------------------------------------


def test_a_delivered_chunk_drops_the_rows_that_played_since_its_observation():
    clock = Clock()
    s = scheduler(clock, refill_seconds=5.0)
    assert s.deliver(ask(s, clock), rows(10, 1), 10)
    play(s, clock, 3)
    request = ask(s, clock)  # observed with 3 actions played
    play(s, clock, 2)  # 2 more play while the model thinks
    assert s.deliver(request, rows(10, 2), 10)

    # Rows 0 and 1 of chunk 2 are the past; row 2 is the next action.
    assert play(s, clock, 2) == [[2.0, 2.0], [2.0, 3.0]]
    assert s.qsize() == 6


def test_a_chunk_entirely_in_the_past_is_ignored_and_the_old_plan_keeps_playing():
    clock = Clock()
    s = scheduler(clock, refill_seconds=5.0)
    assert s.deliver(ask(s, clock), rows(10, 1), 10)
    play(s, clock, 3)
    request = ask(s, clock)
    play(s, clock, 2)
    assert not s.deliver(request, rows(2, 2), 2)

    assert s.failure is None
    assert play(s, clock, 1) == [[1.0, 5.0]]
    assert s.wants_chunk()  # the slot is free for the next request


def test_only_the_first_execution_steps_rows_of_a_chunk_play():
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(10, 1), 4)
    assert s.qsize() == 4


@pytest.mark.parametrize(
    ("actions", "execution_steps"),
    [
        pytest.param(np.ones(10, np.float32), 10, id="one-dimensional"),
        pytest.param(np.zeros((0, 2), np.float32), 1, id="empty"),
        pytest.param(np.full((10, 2), np.nan, np.float32), 10, id="not-finite"),
        pytest.param(np.ones((10, 2), np.float32), 0, id="zero-steps"),
        pytest.param(np.ones((10, 2), np.float32), 11, id="more-steps-than-rows"),
    ],
)
def test_a_chunk_that_cannot_be_played_fails_the_run(actions, execution_steps):
    clock = Clock()
    s = scheduler(clock)
    assert not s.deliver(ask(s, clock), actions, execution_steps)
    assert s.failure.startswith("The model's chunk must be (steps, action_dim)")


# --- Holding ------------------------------------------------------------------------


def test_a_queue_that_runs_dry_holds_the_robot_until_a_chunk_from_after_the_hold_arrives():
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(3, 1), 3)
    play(s, clock, 3)
    assert s.pop() is None
    assert s.holding
    before = s.observe(clock.now)  # taken as the hold began, not after it
    assert s.request(before) is None
    clock.tick()
    request = ask(s, clock)
    assert s.deliver(request, rows(5, 2), 5)

    assert not s.holding
    assert play(s, clock, 1) == [[2.0, 0.0]]


def test_a_reply_to_a_request_in_flight_when_the_hold_began_is_ignored():
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(2, 1), 2)
    play(s, clock, 1)
    request = ask(s, clock)
    play(s, clock, 1)
    assert s.pop() is None  # dry: the robot was still moving when the request went out

    assert not s.deliver(request, rows(10, 2), 10)
    assert s.failure is None
    assert s.qsize() == 0
    assert s.wants_chunk()


def test_a_reply_a_hold_dropped_still_counts_its_round_trip():
    """The slow reply that let the queue run dry is the one the refill threshold must learn from."""
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(2, 1), 2)
    play(s, clock, 1)
    request = ask(s, clock)
    play(s, clock, 1)
    assert s.pop() is None
    clock.tick(0.7)  # the reply took 0.8 s

    assert not s.deliver(request, rows(10, 2), 10)
    assert s.turnaround == pytest.approx(0.8)


def test_a_hold_that_outlasts_the_grace_fails_the_run():
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(1, 1), 1)
    play(s, clock, 1)
    assert s.pop() is None
    clock.tick(1.01)
    assert s.pop() is None
    assert s.failure == "Out of actions for more than 1 s"


def test_without_a_grace_the_run_fails_the_moment_the_queue_runs_dry():
    clock = Clock()
    s = scheduler(clock, starvation_grace_s=0.0)
    assert s.deliver(ask(s, clock), rows(1, 1), 1)
    play(s, clock, 1)
    assert s.pop() is None
    assert s.failure == "Out of actions"


def test_an_empty_queue_before_the_first_action_is_startup_not_a_hold():
    clock = Clock()
    s = scheduler(clock)
    assert s.pop() is None
    assert not s.holding
    assert s.failure is None


# --- Failures ---------------------------------------------------------------------


def test_a_failure_stays_latched_and_empties_the_queue():
    clock = Clock()
    s = scheduler(clock)
    assert s.deliver(ask(s, clock), rows(5, 1), 5)
    s.fail("the model went away")
    s.fail("something later")
    assert s.failure == "the model went away"
    assert s.qsize() == 0 and s.pop() is None


# --- Settings -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"refill_seconds": -1.0}, "refill_seconds must be a non-negative", id="negative-refill"),
        pytest.param({"action_interval": 0.0}, "action_interval must be a positive", id="zero-interval"),
        pytest.param({"starvation_grace_s": float("nan")}, "starvation_grace_s must be", id="nan-grace"),
    ],
)
def test_settings_that_cannot_work_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        scheduler(Clock(), **overrides)
