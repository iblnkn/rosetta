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

"""Pacing a loop at the contract's fps on the robot's clock.

A policy runner's tick loop and a framework's control loop both want one
turn per frame period, measured on the clock the robot runs on: wall time,
or a simulator's that can pause, stall or run backwards. :class:`Ticks`
is that wait. On a wall clock it sleeps the remainder; on a simulated
clock it polls in short slices, since no sleep can be woken by a clock
that stopped. A stop event ends the wait early.
"""

from __future__ import annotations

import threading
import time

from .protocols import RobotClock
from .resample import step_ns

__all__ = ["Ticks"]

SLICE_SEC = 0.002
"""How often a wait on a simulated clock re-reads it: a paused or jumping clock is noticed within this."""


class Ticks:
    """One release per frame period on ``clock``, until a stop is set.

    The first :meth:`wait` releases at once and sets the next tick one
    period later. A wait that ends more than a period late, a stall, and a
    clock that ran backwards both re-anchor to now rather than burst to
    catch up. Each ``stops`` event ends the loop: the first is waited on,
    the rest are polled. Not thread-safe: one per loop.
    """

    def __init__(self, clock: RobotClock, fps: int, *stops: threading.Event) -> None:
        self._clock = clock
        self._period = step_ns(fps)
        self._stops = stops
        self._due: int | None = None

    def reset(self) -> None:
        """The next :meth:`wait` releases at once, as the first one did."""
        self._due = None

    def _stopped(self) -> bool:
        return any(stop.is_set() for stop in self._stops)

    def _pause(self, seconds: float) -> bool:
        """Sleep ``seconds`` or until the first stop is set; True when it was."""
        if self._stops:
            return self._stops[0].wait(seconds)
        time.sleep(seconds)
        return False

    def wait(self) -> bool:
        """Block until the next tick. False once a stop is set."""
        if self._stopped():
            return False
        now = self._clock.now_ns()
        if self._due is None:
            self._due = now + self._period
            return True
        while now < self._due:
            if self._due - now > self._period:
                self._due = now + self._period  # the clock ran backwards: tick now, re-anchor
                return True
            remaining = (self._due - now) / 1e9
            if self._pause(min(remaining, SLICE_SEC) if self._clock.simulated else remaining) or self._stopped():
                return False
            now = self._clock.now_ns()
        late = now - self._due
        self._due = now + self._period if late > self._period else self._due + self._period
        return True
