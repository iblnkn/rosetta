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

"""The rules that turn a recording into dataset frames.

A recording is a set of streams with messages on them. A dataset is frames on
a tick grid. Between the two sit a few rules, and every source of frames
applies the same ones: the porter over a bag, the live bridge deciding when it
is warm, a catalog reader serving samples to a trainer. They live here once.

- :class:`EpisodePlan` says what the contract's streams do in a recording:
  which are recorded, which the policy reads, which gate warmup, which are
  worth a warning when silent, and which topics carry the task.
- :meth:`EpisodePlan.ticks_after` pairs an observation with what answered it:
  a frame holds the observations at its tick, and the actions, rewards and
  every other stream at the next one. A policy runner plays the answer to an
  observation from the tick after it, so an action is learned and played at
  the same distance from its observation. The last tick completes the last
  frame and starts none.
- :func:`warmed_up` is the warmup gate: a frame is emitted once every
  observation stream has delivered a value. Ticks before that are skipped,
  and the grid stays anchored where the recording started.
- :class:`TickGrid` is the exact grid, ``start + floor(k * 1e9 / fps)``.
  :func:`first_tick_at_or_after` places a time on any fixed-step grid.
- :func:`episode_frame` is the frame itself: the contract's keys assembled
  by a :class:`~.layout.FrameLayout`, the ``is_first``, ``is_last`` and
  ``is_terminal`` markers, and the ``task`` string.
- :class:`TaskSource` holds the latest task-topic value and falls back to the
  recording's task, which :func:`recording_task` reads from the
  recording's metadata under :data:`TASK_KEY`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from rosetta.contract.schema import Contract
from rosetta.contract.specs import (
    StreamSpec,
    iter_action_specs,
    iter_observation_specs,
    iter_policy_specs,
    iter_specs,
)

from .layout import FrameLayout
from .resample import StreamBuffer, num_ticks, step_ns, tick_ns

__all__ = [
    "TASK_KEY",
    "EpisodePlan",
    "TaskSource",
    "TickGrid",
    "episode_frame",
    "first_tick_at_or_after",
    "recording_task",
    "warmed_up",
]

TASK_KEY = "rosetta.task"
"""The key a recording's metadata holds its task under.

The recorder writes it, and every reader of a recording (the bag porter, a
catalog reader) reads it back with :func:`recording_task`.
"""


def recording_task(metadata: Mapping[str, Any]) -> str:
    """The task in a recording's metadata under :data:`TASK_KEY`, or "" when absent."""
    return str(metadata.get(TASK_KEY) or "")


@dataclass(frozen=True)
class EpisodePlan:
    """What each of the contract's streams does in a recording.

    ``specs`` is the recorded view, every stream a dataset stores;
    ``policy_specs`` the ones a policy reads. ``warmup_keys`` gate warmup: the
    observations, since a frame with a zero-filled observation would train on
    a robot that was never seen. ``warn_empty_keys`` are warned about when
    their topic is recorded but silent: the actions, since an all-zero action
    trains a policy that does nothing. ``task_topics`` maps each task topic
    to its message type.
    """

    specs: tuple[StreamSpec, ...]
    warmup_keys: frozenset[str]
    fps: int
    policy_specs: tuple[StreamSpec, ...] = ()
    warn_empty_keys: frozenset[str] = frozenset()
    task_topics: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_contract(cls, contract: Contract) -> EpisodePlan:
        """The plan a contract declares."""
        return cls(
            specs=tuple(iter_specs(contract)),
            policy_specs=tuple(iter_policy_specs(contract)),
            warmup_keys=frozenset(s.key for s in iter_observation_specs(contract)),
            warn_empty_keys=frozenset(s.key for s in iter_action_specs(contract)),
            task_topics={t.channel.topic: t.channel.type for t in contract.tasks},
            fps=contract.fps,
        )

    @classmethod
    def of(
        cls,
        specs: Iterable[StreamSpec],
        *,
        warmup_keys: Iterable[str] = (),
        warn_empty_keys: Iterable[str] = (),
        task_topics: Mapping[str, str] | None = None,
    ) -> EpisodePlan:
        """A plan over hand-picked specs, for tests and tools that don't start from a contract."""
        specs = tuple(specs)
        if not specs:
            raise ValueError("An episode plan needs at least one stream")
        return cls(
            specs=specs,
            policy_specs=specs,
            warmup_keys=frozenset(warmup_keys),
            warn_empty_keys=frozenset(warn_empty_keys),
            task_topics=dict(task_topics or {}),
            fps=specs[0].fps,  # the contract-root value, copied into every spec
        )

    @property
    def warmup_specs(self) -> tuple[StreamSpec, ...]:
        """The recorded streams that gate warmup."""
        return tuple(s for s in self.specs if s.key in self.warmup_keys)

    def absent(self, key: str) -> Literal["refuse", "zero_fill"]:
        """What to do with a stream whose topic the recording doesn't have.

        An observation refuses the episode: every frame would carry fabricated
        zeros for it. Anything else is warned about and zero-filled, since
        actions and record-only streams may legitimately start late or never.
        """
        return "refuse" if key in self.warmup_keys else "zero_fill"

    def ticks_after(self, key: str) -> int:
        """How many ticks after its frame a stream is sampled: 0 for an observation, 1 for anything else.

        An action, and the reward, signal or intervention flag that goes with
        it, answers the observation, so none of them had happened at the
        frame's own tick.
        """
        return 0 if key in self.warmup_keys else 1


def warmed_up(buffers: Iterable[StreamBuffer]) -> bool:
    """True once every warmup buffer has delivered a value. No buffers: warm from the start."""
    return all(buffer.last_ts is not None for buffer in buffers)


@dataclass(frozen=True)
class TickGrid:
    """The exact tick grid of a recording: tick ``k`` is at ``start + floor(k * 1e9 / fps)``."""

    start_ns: int
    fps: int
    n_ticks: int

    @classmethod
    def from_span(cls, start_ns: int, end_ns: int, fps: int) -> TickGrid:
        """The grid from ``start_ns`` with every tick at or before ``end_ns``."""
        return cls(start_ns, fps, num_ticks(end_ns - start_ns, fps))

    @property
    def step_ns(self) -> int:
        """The period, truncated to whole nanoseconds. Ticks come from :meth:`tick`, which never drifts."""
        return step_ns(self.fps)

    def tick(self, index: int) -> int:
        return tick_ns(self.start_ns, index, self.fps)


def first_tick_at_or_after(start_ns: int, t_ns: int, step_ns: int) -> int:
    """The first tick of a fixed-step grid from ``start_ns`` that is at or after ``t_ns``.

    For a grid that adds a whole-nanosecond step (a catalog's sampler, say);
    the exact grid is :class:`TickGrid`. A time before the start is the start.
    """
    if t_ns <= start_ns:
        return start_ns
    return start_ns + -(-(t_ns - start_ns) // step_ns) * step_ns


def episode_frame(values: Sequence[Any], layout: FrameLayout, *, first: bool, last: bool, task: str) -> dict[str, Any]:
    """One dataset frame: ``layout.assemble(values)`` plus the episode markers and the task.

    This is the frame every :class:`~rosetta.data.protocols.DatasetWriter` takes: each
    contract key to an array (or a string), ``is_first``, ``is_last`` and
    ``is_terminal`` as ``(1,)`` bool arrays, and ``task``. ``is_first`` marks
    the first frame emitted after warmup; ``is_last`` and ``is_terminal`` both
    mark the last frame of the recording.
    """
    frame = layout.assemble(values)
    frame["is_first"] = np.array([first], dtype=bool)
    frame["is_last"] = np.array([last], dtype=bool)
    frame["is_terminal"] = np.array([last], dtype=bool)
    frame["task"] = task
    return frame


class TaskSource:
    """The task of each frame: the latest value on a task topic, else the recording's own.

    Hold semantics, so the task may change mid-episode. Only a string is a
    task; :meth:`update` reports whether it took the value, so the caller can
    say what it ignored. :meth:`take` reads a task-topic message and warns
    through ``warn``, once per topic, about one whose ``data`` is no string.
    """

    def __init__(self, fallback: str = "", *, warn: Callable[[str], None] | None = None) -> None:
        self.fallback = fallback
        self.current: str | None = None
        self._warn = warn
        self._warned: set[str] = set()

    @property
    def task(self) -> str:
        return self.fallback if self.current is None else self.current

    def update(self, value: Any) -> bool:
        """Take ``value`` as the task from now on. False, and no change, unless it is a string."""
        if not isinstance(value, str):
            return False
        self.current = value
        return True

    def take(self, msg: Any, topic: str, msg_type: str) -> bool:
        """Take a task-topic message's string ``data`` as the task, as :meth:`update` does.

        Anything else is ignored, and warned about once per topic.
        """
        if self.update(getattr(msg, "data", None)):
            return True
        if topic not in self._warned:
            self._warned.add(topic)
            if self._warn is not None:
                self._warn(f"task topic {topic} ({msg_type}) has no string 'data' field; ignoring")
        return False

    def clear(self) -> None:
        """Forget the topic's task: :attr:`task` is the fallback again."""
        self.current = None
