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

"""Playing action chunks on the robot: the queue, when to ask for more, and when to stop.

A chunk policy answers one observation with several actions. The robot
plays them one per tick. :class:`ChunkScheduler` keeps that queue and
answers four questions for the runner: is it time to ask for the next
chunk, which observation may the request carry, where does a chunk that
just arrived join the queue, and has the run failed.

A chunk is planned from an observation taken some ticks ago, so its first
rows describe actions that already played. A delivered chunk drops those
rows and replaces the rest of the queue. A queue that runs dry holds the
robot: nothing plays, and the next request must carry an observation taken
after the hold began, so the model plans from a robot that has stopped. A
hold longer than the grace period fails the run.

A hold costs more than the reply that was late. The request in flight when
it began is dropped, since it was planned from a robot still moving, so the
robot stands still for the rest of that round trip, then a whole new one.
Its reply still counts as a round trip, which raises the refill threshold
so the next chunk is asked for earlier.

Two threads drive it. The tick thread pops an action, samples the robot
and calls :meth:`ChunkScheduler.observe`. A worker thread asks
:meth:`ChunkScheduler.wants_chunk`, opens a :meth:`ChunkScheduler.request`,
waits for the model, and hands the chunk to :meth:`ChunkScheduler.deliver`.
One lock serializes them. The clock is injectable, so the rules test
without threads or sleeps.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .inference import Plan

__all__ = ["ChunkRequest", "ChunkScheduler", "Observation"]

TURNAROUNDS_REMEMBERED = 10
"""How many recent request round trips set the refill threshold (the slowest wins)."""


@dataclass(frozen=True, slots=True)
class Observation:
    """When an observation was sampled, and how many actions had played by then.

    ``taken_at`` is on the scheduler's clock. ``played`` tells a delivered
    chunk how many of its rows are already in the past.
    """

    taken_at: float
    played: int


@dataclass(frozen=True, slots=True)
class ChunkRequest:
    """One request in flight: the observation it carries, when it went out, and the plan at that observation."""

    request_id: str
    observation: Observation
    sent_at: float
    plan: Plan | None = None


class ChunkScheduler:
    """The action queue of a chunk policy run, and the rules for feeding it.

    ``action_interval`` is the tick period. ``refill_seconds`` is how many
    seconds of actions may remain before the next chunk is asked for, raised
    to one measured round trip plus a tick when the model is slower than
    that. ``starvation_grace_s`` bounds the wait for a chunk once the queue
    ran dry.
    """

    def __init__(
        self,
        *,
        action_interval: float,
        refill_seconds: float,
        starvation_grace_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, value, positive in (
            ("action_interval", action_interval, True),
            ("refill_seconds", refill_seconds, False),
            ("starvation_grace_s", starvation_grace_s, False),
        ):
            if not (math.isfinite(value) and (value > 0 if positive else value >= 0)):
                kind = "a positive" if positive else "a non-negative"
                raise ValueError(f"{name} must be {kind} finite number, not {value!r}")

        self.interval = float(action_interval)
        self.refill_seconds = float(refill_seconds)
        self.grace = float(starvation_grace_s)
        self.clock = clock

        self.lock = threading.RLock()
        self.failure: str | None = None
        self.holding_since: float | None = None
        self._pending: ChunkRequest | None = None
        self._last_request_taken_at = -math.inf
        self._turnarounds: deque[float] = deque(maxlen=TURNAROUNDS_REMEMBERED)
        self._played = 0  # actions popped this run
        self._actions = np.zeros((0, 0), np.float32)  # the queue: one row per action, the first plays next
        self._source = ""  # the request whose reply the queue came from
        self._source_rows = np.zeros((0, 0), np.float32)  # that reply's rows to play, played or not
        self._source_played = 0  # rows of that reply no longer queued

    # -------------------- State --------------------

    @property
    def holding(self) -> bool:
        """True while the queue ran dry and the robot is to stay put."""
        return self.holding_since is not None

    def qsize(self) -> int:
        """Actions queued and not yet played."""
        with self.lock:
            return len(self._actions)

    @property
    def turnaround(self) -> float:
        """The slowest recent request round trip, or 0 before any."""
        with self.lock:
            return max(self._turnarounds, default=0.0)

    @property
    def last_turnaround(self) -> float:
        """The last request round trip, or 0 before any."""
        with self.lock:
            return self._turnarounds[-1] if self._turnarounds else 0.0

    def fail(self, reason: str) -> None:
        """Latch the first failure and drop the queue. Later calls do nothing."""
        with self.lock:
            if self.failure is None:
                self.failure = reason
                self._actions = self._actions[:0]
                self._pending = None

    def _check_deadlines(self) -> None:
        if self.failure is not None:
            return
        now = self.clock()
        if self.holding_since is not None and now - self.holding_since > self.grace:
            self.fail(f"Out of actions for more than {self.grace:g} s")

    # -------------------- Tick side --------------------

    def observe(self, taken_at: float) -> Observation:
        """Stamp an observation taken at ``taken_at`` with how many actions have played.

        Call it from the tick thread, after that tick's pop, so the count is
        exactly the actions committed before the observation was taken.
        """
        with self.lock:
            return Observation(taken_at, self._played)

    def pop(self) -> np.ndarray | None:
        """The actions from now on, ``(n, action_dim)``, or ``None`` when there is none this tick.

        Row 0 plays this tick and leaves the queue. The rest are what the
        robot is going to play after it, one per tick, for a robot that
        takes them ahead (a trajectory controller).

        A queue that runs dry after playing starts a hold, which also drops
        the request in flight: its reply would be planned from a robot that
        was still moving.
        """
        with self.lock:
            self._check_deadlines()
            if self.failure is not None:
                return None
            if not len(self._actions):
                if self._played and self.holding_since is None:
                    self.holding_since = self.clock()
                    self._pending = None
                    if not self.grace:
                        self.fail("Out of actions")
                return None
            rows = self._actions.copy()
            self._actions = self._actions[1:]
            self._played += 1
            self._source_played += 1
            return rows

    # -------------------- Worker side --------------------

    def wants_chunk(self) -> bool:
        """Whether the worker should ask for a chunk now: nothing in flight, and the queue short enough."""
        with self.lock:
            self._check_deadlines()
            if self.failure is not None or self._pending is not None:
                return False
            threshold = max(self.refill_seconds, self.turnaround + self.interval)
            return len(self._actions) * self.interval <= threshold + 1e-9

    def request(self, observation: Observation) -> ChunkRequest | None:
        """Open a request carrying ``observation``, or ``None`` when it can't be used now.

        The request carries the :class:`~.inference.Plan` the robot was
        playing at the observation, the rows its reply is aligned to.

        Skipped, never failed: a request already in flight or a full enough
        queue, an observation taken before the hold began, or one no newer
        than the last request's.
        """
        with self.lock:
            if not self.wants_chunk():
                return None
            now = self.clock()
            if self.holding_since is not None and observation.taken_at <= self.holding_since:
                return None
            if observation.taken_at <= self._last_request_taken_at:
                return None
            self._last_request_taken_at = observation.taken_at
            # Newer than the last request's, so every row played since it came from the current chunk.
            since = self._played - observation.played
            offset = self._source_played - since
            plan = None
            remaining = self._source_rows[offset:].copy()
            if len(remaining):
                delay = min(len(remaining), since + math.ceil(self.turnaround / self.interval))
                plan = Plan(self._source, offset, remaining, delay)
            self._pending = ChunkRequest(uuid.uuid4().hex, observation, now, plan)
            return self._pending

    def deliver(self, request: ChunkRequest, actions: np.ndarray, execution_steps: int) -> bool:
        """Queue the reply to ``request``. False when it was not used.

        ``actions`` is ``(steps, action_dim)``; the first ``execution_steps``
        rows are the plan. The rows that played since the observation are
        dropped and the rest replaces the queue. A reply to a request no
        longer in flight (one dropped by a hold) is ignored but its round
        trip is counted, and a chunk entirely in the past is ignored. A chunk that is not
        2-D, empty, non-finite, or whose ``execution_steps`` is out of range
        fails the run.
        """
        with self.lock:
            self._check_deadlines()
            if self.failure is not None:
                return False
            # A reply a hold dropped still measured the model: it is often the slow one that caused the hold.
            self._turnarounds.append(self.clock() - request.sent_at)
            if request is not self._pending:
                return False
            self._pending = None
            chunk = np.asarray(actions, dtype=np.float32)
            if not (
                chunk.ndim == 2
                and len(chunk)
                and isinstance(execution_steps, (int, np.integer))
                and 0 < execution_steps <= len(chunk)
                and bool(np.isfinite(chunk).all())
            ):
                self.fail(
                    "The model's chunk must be (steps, action_dim) with finite values and "
                    f"0 < execution_steps <= steps; got shape {chunk.shape} and execution_steps {execution_steps!r}"
                )
                return False
            past = self._played - request.observation.played
            future = chunk[past : int(execution_steps)].copy()
            if not len(future):
                return False
            self._actions = future
            self._source_rows = chunk[: int(execution_steps)].copy()
            self._source, self._source_played = request.request_id, past
            self.holding_since = None
            return True
