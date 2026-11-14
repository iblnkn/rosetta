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

"""Ticks on a simulated clock the test moves: one release per period, whatever the clock does.

The module's sleep is patched to advance the fake clock, so nothing sleeps
and every release is deterministic. The policy runner's tick loop and the
LeRobot Robot plugin's pacing both run on this.
"""

import threading

import pytest

from rosetta.frames import pacing
from rosetta.frames.pacing import Ticks

PERIOD_NS = 100
FPS = 1e9 / PERIOD_NS


class SimClock:
    simulated = True

    def __init__(self, t=0):
        self.t = t

    def now_ns(self):
        return self.t


@pytest.fixture
def sleeping_advances(monkeypatch):
    """Each sleep moves the clock by step_ns and is counted; returns (clock, sleeps)."""

    def install(clock, step_ns):
        sleeps = []

        def _sleep(_sec):
            sleeps.append(_sec)
            assert len(sleeps) < 1000, "the tick never released"
            clock.t += step_ns

        monkeypatch.setattr(pacing.time, "sleep", _sleep)
        return sleeps

    return install


def releases(ticks, clock, n):
    out = []
    for _ in range(n):
        assert ticks.wait()
        out.append(clock.t)
    return out


def test_the_first_two_ticks_are_a_period_apart(sleeping_advances):
    # A loop's first turn is free; its second waits a whole period, not zero.
    clock = SimClock()
    sleeps = sleeping_advances(clock, step_ns=10)
    ticks = Ticks(clock, FPS)
    assert ticks.wait() and clock.t == 0
    assert ticks.wait()
    assert clock.t == PERIOD_NS and len(sleeps) == 10


def test_releases_stay_on_the_period_grid_despite_slice_overshoot(sleeping_advances):
    clock = SimClock()
    sleeping_advances(clock, step_ns=30)
    ticks = Ticks(clock, FPS)
    ticks.wait()  # anchors at 0
    # Due at 100, 200, 300; each release is the first 30 ns step at or past it.
    assert releases(ticks, clock, 3) == [120, 210, 300]


def test_a_stall_reanchors_without_a_catch_up_burst(sleeping_advances):
    clock = SimClock()
    sleeps = sleeping_advances(clock, step_ns=30)
    ticks = Ticks(clock, FPS)
    ticks.wait()
    clock.t = 1000  # paused, or an inference stall, for ten periods
    assert ticks.wait() and sleeps == []  # released at once...
    ticks.wait()  # ...and the next tick costs a full period again
    assert 1000 + PERIOD_NS <= clock.t < 1000 + PERIOD_NS + 30


def test_a_clock_that_runs_backwards_reanchors(sleeping_advances):
    # A simulator reset, or a bag looping: the clock rewinds below the anchor.
    clock = SimClock(t=1000)
    sleeps = sleeping_advances(clock, step_ns=30)
    ticks = Ticks(clock, FPS)
    ticks.wait()
    clock.t = 50
    assert ticks.wait() and sleeps == []
    ticks.wait()
    assert 50 + PERIOD_NS <= clock.t < 50 + PERIOD_NS + 30


def test_reset_makes_the_next_tick_immediate(sleeping_advances):
    clock = SimClock()
    sleeps = sleeping_advances(clock, step_ns=30)
    ticks = Ticks(clock, FPS)
    ticks.wait()
    ticks.reset()
    assert ticks.wait() and sleeps == []


def test_a_stop_ends_a_wait_on_a_paused_clock():
    stop = threading.Event()
    ticks = Ticks(SimClock(), FPS, stop)  # the clock never moves
    assert ticks.wait()
    done = threading.Event()

    def second_wait():
        if ticks.wait() is False:
            done.set()

    threading.Thread(target=second_wait, daemon=True).start()
    stop.set()
    assert done.wait(1.0), "the wait outlived the stop"


def test_a_stop_set_before_a_wait_is_seen_without_reading_the_clock():
    stop = threading.Event()
    stop.set()

    class Untouchable:
        simulated = True

        def now_ns(self):
            raise AssertionError("the clock was read after the stop")

    assert Ticks(Untouchable(), FPS, stop).wait() is False


def test_a_clock_that_dies_raises_out_of_the_wait():
    class Dying(SimClock):
        reads = 2

        def now_ns(self):
            self.reads -= 1
            if self.reads < 0:
                raise RuntimeError("spin thread died")
            return self.t

    ticks = Ticks(Dying(), FPS)
    ticks.wait()
    with pytest.raises(RuntimeError, match="spin thread died"):
        ticks.wait()
