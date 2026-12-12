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

"""Tests for StreamBuffer resampling policies and clock-reset handling."""

import numpy as np
import pytest

from rosetta.codecs import Timed
from rosetta.contract.schema import ResamplePolicy
from rosetta.frames.resample import StreamBuffer

STEP = 100  # ns between ticks
TOL = 50  # ns asof tolerance


def test_unknown_policy_rejected_at_construction():
    # No silent hold-fallback: an unrecognized policy is a programming error,
    # not a resampling strategy.
    with pytest.raises(ValueError, match="Unknown resample policy"):
        StreamBuffer("hodl", STEP)


def test_sample_before_any_push_returns_none():
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    assert buf.sample(1000) is None


def test_hold_carries_last_value_forward():
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    buf.push(1000, 1.0)
    # Hold returns the last value at any later tick.
    assert buf.sample(1000) == 1.0
    assert buf.sample(5000) == 1.0


def test_drop_only_returns_recent_value():
    buf = StreamBuffer(ResamplePolicy.DROP.value, STEP)
    buf.push(1000, 2.0)
    # Within one step window of the sample: returned.
    assert buf.sample(1000 + STEP - 1) == 2.0
    # Older than the step window: dropped.
    assert buf.sample(1000 + STEP + 1) is None


def test_asof_respects_tolerance():
    buf = StreamBuffer(ResamplePolicy.ASOF.value, STEP, tol_ns=TOL)
    buf.push(1000, 3.0)
    assert buf.sample(1000 + TOL) == 3.0  # within tolerance
    assert buf.sample(1000 + TOL + 1) is None  # outside tolerance


def test_push_keeps_newest_by_timestamp():
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    buf.push(2000, "new")
    buf.push(1000, "old")  # older timestamp ignored
    assert buf.sample(3000) == "new"


SEC = 1_000_000_000  # ns


@pytest.mark.parametrize(
    ("pushed", "sampled"),
    [
        (5 * SEC, 1 * SEC),  # sim restart: the sampling clock jumps back whole seconds
        (12 * SEC, 10 * SEC),  # a stamp 2 s ahead, beyond the 1 s default tolerance
    ],
)
def test_clock_reset_clears_buffer(pushed, sampled):
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    buf.push(pushed, 9.0)
    assert buf.sample(sampled) is None
    assert buf.sample(sampled + 1) is None  # cleared, nothing left to hold


# ---------- clock skew vs reset ----------


@pytest.mark.parametrize(
    ("policy", "kwargs"),
    [(ResamplePolicy.HOLD.value, {}), (ResamplePolicy.ASOF.value, {"tol_ns": TOL}), (ResamplePolicy.DROP.value, {})],
)
def test_slight_future_stamp_served_under_all_policies(policy, kwargs):
    # A sensor host clock slightly ahead (multi-machine header stamps) must
    # not wipe the freshest value: it is served as age 0 under every policy.
    buf = StreamBuffer(policy, STEP, **kwargs)
    tick = 10 * SEC
    buf.push(tick + 50_000_000, 4.2)  # 50 ms ahead
    assert buf.sample(tick) == 4.2
    # last_ts untouched: a persistently-ahead sensor keeps serving.
    assert buf.sample(tick + 1) == 4.2


def test_reset_tolerance_floor_scales_with_step():
    # At very low rates one frame period can exceed the 1 s default; the
    # tolerance floors at two periods, so a stamp 1.5 periods ahead is skew,
    # not a reset, while one beyond two periods still clears the buffer.
    buf = StreamBuffer(ResamplePolicy.HOLD.value, step_ns=1 * SEC)
    buf.push(int(11.5 * SEC), 4.2)
    assert buf.sample(10 * SEC) == 4.2
    buf.push(13 * SEC, 4.3)
    assert buf.sample(10 * SEC) is None


def test_a_value_remembers_when_it_was_received_not_its_header_stamp():
    # The header is on the sensor's clock (here, far behind); receipt is ours,
    # and it is what a watchdog for a silent stream reads.
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    assert buf.last_received is None
    buf.push(5, 1.0, received_ns=4900)
    assert buf.last_received == 4900
    buf.push(6, 1.0)  # a receive timeline: the stamp is the receipt
    assert buf.last_received == 6


def test_a_message_stamped_earlier_still_counts_as_received():
    # A sensor that restarts, or a simulator that resets, stamps earlier than
    # before. Its value isn't served, but the stream isn't silent either.
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    buf.push(5_000, 1.0, received_ns=10_000)
    buf.push(1_000, 2.0, received_ns=11_000)
    assert buf.last_received == 11_000
    assert buf.sample(5_000) == 1.0


def test_a_timed_message_serves_the_row_in_force_at_each_tick():
    # A trajectory: row i holds from its offset after the stamp, so a ported
    # recording gets the row that was playing at each tick.
    buf = StreamBuffer(ResamplePolicy.HOLD.value, STEP)
    buf.push(1000, Timed(np.array([0, STEP, 2 * STEP]), np.array([[1.0], [2.0], [3.0]])))
    assert [float(buf.sample(t)[0]) for t in (990, 1000, 1099, 1100, 1200, 9000)] == [1.0, 1.0, 1.0, 2.0, 3.0, 3.0]

    buf.push(1150, Timed(np.array([0, STEP]), np.array([[7.0], [8.0]])))  # a newer trajectory replaces it
    assert [float(buf.sample(t)[0]) for t in (1200, 1250)] == [7.0, 8.0]


@pytest.mark.parametrize(
    ("end_ns", "fps", "expected"),
    [
        (200_000_000, 20, [1.0, 1.0, 2.0, 2.0]),  # each row until it is due, the last until the end
        (200_000_000, 10, [1.0, 2.0]),
        (0, 20, [1.0, 1.0, 2.0]),  # no end: the last row is due a tick after it starts
    ],
)
def test_a_timed_schedule_on_ticks_is_the_row_in_force_at_each_tick(end_ns, fps, expected):
    timed = Timed(np.array([0, 100_000_000]), np.array([[1.0], [2.0]]), end_ns)
    assert timed.on_ticks(fps).ravel().tolist() == expected


def test_a_timed_row_is_as_fresh_as_its_own_time():
    buf = StreamBuffer(ResamplePolicy.DROP.value, STEP)
    buf.push(1000, Timed(np.array([0, STEP]), np.array([[1.0], [2.0]])))
    assert float(buf.sample(1100 + STEP - 1)[0]) == 2.0
    assert buf.sample(1100 + STEP + 1) is None
