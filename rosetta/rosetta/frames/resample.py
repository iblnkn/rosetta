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

"""Online stream resampling onto the clock set by the contract's ``fps``.

StreamBuffer is the single resampler behind every place rosetta turns
asynchronous messages into fixed-rate frames: the live topic bridge, the bag
porter (which replays through the same buffers so bag and live frames match
sample-for-sample, see test_bag_live_parity), and warmup gating. One buffer
per stream. ``push()`` on message arrival, ``sample()`` on each frame tick,
per the spec's resample policy (hold / asof / drop).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from ..codecs import Timed
from ..contract.model import ResamplePolicy

if TYPE_CHECKING:
    from ..contract.specs import StreamSpec

__all__ = ["StreamBuffer", "num_ticks", "step_ns", "tick_ns"]

# A buffered stamp this far in the future of the sampling clock is treated as
# a clock reset (sim restart, bag-replay loop) rather than skew. Cross-host
# NTP skew is normally well under 100 ms. Real resets jump backwards by whole
# sessions (seconds+), so 1 s separates the two cleanly.
DEFAULT_RESET_TOL_NS = 1_000_000_000


def step_ns(fps: int) -> int:
    """Frame period in nanoseconds for a contract rate, truncated to whole ns.

    The duration a ``drop`` buffer treats as fresh. Tick times come from
    :func:`tick_ns` instead: a grid built by adding this rounded period drifts
    whenever ``1e9 / fps`` isn't whole (15, 60 fps, ...).
    """
    return int(1e9 / fps)


def tick_ns(start_ns: int, index: int, fps: int) -> int:
    """Time of tick ``index`` on the grid starting at ``start_ns``: ``start + floor(index * 1e9 / fps)``.

    Integer math, so every tick is within 1 ns of exact however long the
    recording, and ticks never drift.
    """
    return start_ns + index * 1_000_000_000 // fps


def num_ticks(duration_ns: int, fps: int) -> int:
    """Number of ticks at or before ``start + duration_ns`` on a grid starting at ``start``."""
    # tick_ns(0, k, fps) <= duration  <=>  k * 1e9 < (duration + 1) * fps
    return -(-(duration_ns + 1) * fps // 1_000_000_000)


class StreamBuffer:
    """
    Thread-safe, constant-memory online resampler.

    One message is held at a time. A message is one value, or a
    :class:`~rosetta.codecs.Timed` schedule of them (a trajectory), which is
    served as if each row had arrived at its own time: the latest row whose
    time has come, or the first while all are ahead. ``sample(tick)``
    returns the value or ``None`` per the policy:

    - "hold": return the last value, whatever its age.
    - "asof": return the last value only if it lands within ``tol_ns`` of the
      tick.
    - "drop": return the last value only if it arrived within one step of the
      tick.

    A buffered stamp slightly ahead of the sampling clock (multi-machine header
    stamps plus clock skew) is served as the current value. Only a jump beyond
    ``reset_tol_ns`` counts as a clock reset and clears the buffer.
    """

    def __init__(
        self,
        policy: str,
        step_ns: int,
        tol_ns: int = 0,
        reset_tol_ns: int | None = None,
    ):
        valid = {p.value for p in ResamplePolicy}
        if policy not in valid:
            raise ValueError(f"Unknown resample policy '{policy}'. Valid: {', '.join(sorted(valid))}.")
        self.policy = policy
        self.step_ns = int(step_ns)
        self.tol_ns = int(tol_ns)
        # Floor of two frame periods keeps the tolerance meaningful at very
        # low contract rates (one period at 2 Hz already exceeds 0.5 s).
        self.reset_tol_ns = max(DEFAULT_RESET_TOL_NS, 2 * self.step_ns) if reset_tol_ns is None else int(reset_tol_ns)
        self.last_ts: int | None = None
        self.last_val: Any | None = None
        self.last_received: int | None = None  # when last_val arrived, on the receiving clock
        self._lock = threading.Lock()

    @classmethod
    def from_spec(cls, spec: StreamSpec) -> "StreamBuffer":
        """Create a StreamBuffer from any resolved stream spec's align block."""
        tol_ns = spec.source.align.tolerance_ms * 1_000_000
        return cls(policy=spec.source.align.strategy, step_ns=step_ns(spec.fps), tol_ns=tol_ns)

    def push(self, ts_ns: int, val: Any, received_ns: int | None = None) -> None:
        """Insert a sample (keeps the newest by timestamp).

        ``ts_ns`` is on the stream's timeline and decides which value a tick
        serves. ``received_ns`` is when the sample arrived, on the receiving
        clock (default ``ts_ns``, which it is for a receive timeline), kept
        as ``last_received`` for whoever watches the stream's silence; a
        header stamp may be on another clock and can't say that. A sample
        stamped before the newest is still a receipt: the stream isn't silent.
        """
        with self._lock:
            self.last_received = ts_ns if received_ns is None else received_ns
            if self.last_ts is None or ts_ns >= self.last_ts:
                self.last_ts, self.last_val = ts_ns, val

    def sample(self, tick_ns: int) -> Any | None:
        """Sample according to policy at a given tick. None when nothing is served."""
        with self._lock:
            if self.last_ts is None:
                return None
            if isinstance(self.last_val, Timed):
                return self._sample_timed(tick_ns)
            return self._sample_one(self.last_ts, self.last_val, tick_ns)

    def _sample_timed(self, tick_ns: int) -> Any | None:
        """The row of the held schedule in force at ``tick_ns``, under the policy."""
        timed = self.last_val
        times = self.last_ts + np.asarray(timed.offsets_ns, np.int64)
        i = max(int(np.searchsorted(times, tick_ns, side="right")) - 1, 0)
        return self._sample_one(int(times[i]), timed.rows[i], tick_ns)

    def _sample_one(self, last_ts: int, last_val: Any, tick_ns: int) -> Any | None:
        """One held value at ``last_ts``, served or not at ``tick_ns``. Called holding the lock."""
        # Tell clock skew apart from a clock reset. A stamp slightly in the
        # future (sensor host clock ahead) is the freshest data, so serve it
        # as age 0. A jump beyond reset_tol_ns means the sampling clock was
        # reset (sim restart), so the buffered data is stale: clear it.
        ahead = last_ts - tick_ns
        if ahead > self.reset_tol_ns:
            self._clear_unsafe()
            return None
        if ahead > 0:
            # Age 0 under every policy: hold trivially, drop since 0 < step,
            # asof since 0 <= tol. last_ts is left untouched so a
            # persistently-ahead sensor keeps serving on each tick.
            return last_val

        if self.policy == ResamplePolicy.DROP.value:
            fresh = last_ts > tick_ns - self.step_ns
        elif self.policy == ResamplePolicy.ASOF.value:
            fresh = tick_ns - last_ts <= self.tol_ns
        else:
            fresh = True  # hold: no freshness gate
        return last_val if fresh else None

    def _clear_unsafe(self) -> None:
        """Clear buffered data without acquiring lock (internal use only)."""
        self.last_ts = None
        self.last_val = None
        self.last_received = None

    def reset(self) -> None:
        """Clear buffered data (e.g., between episodes or after sim reset)."""
        with self._lock:
            self._clear_unsafe()
