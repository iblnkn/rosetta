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

"""Bag-porter vs live-semantics oracle parity test.

The train/deploy parity contract: the observations of the frame the porter
emits for tick t must be exactly what the live bridge would serve at time t —
the same StreamBuffers fed with every message received at or before t, assembled
through the same FrameLayout — and its action the one in force a tick later,
where the runner plays the answer to that observation. The oracle here IS the live machinery (StreamBuffer.push/sample +
FrameLayout.assemble) driven with those semantics directly; the porter's output
must match frame-for-frame.

Pinned behaviors:
- tick k is at the bag start plus k / fps, floored to the nanosecond, so the
  grid doesn't drift when 1e9 / fps isn't whole (15 fps), and the last tick is
  the last one at or before the bag end. It completes the last frame and starts
  none;
- a command takes effect as many ticks after its observation when a model of the
  port plays as it did when it was demonstrated;
- a message received exactly at tick t belongs to frame t;
- warmup: ticks before every routed observation stream has data are skipped,
  and the first emitted frame carries real data, not zeros; late action
  streams do NOT gate warmup;
- a routed observation topic with zero messages -> RuntimeError;
- a spec whose type is encode-only (no decoder) -> RuntimeError before any
  message is read (porting it could only record zeros);
- an unstamped message on a header-timeline stream is dropped and a
  stamped one recovers, same as the live ingest guard;
- a bag whose data file holds fewer messages than its metadata.yaml lists
  (truncated) -> RuntimeError, since the grid would drain its missing end as
  held values;
- an action zero-filled for longer than 1 s (a late first command) is
  warned about with its count, whatever the bag's length, a shorter one
  logged at info, and any key zero at every frame although its topic delivered is
  warned about.
"""

import dataclasses
import logging
from fractions import Fraction
from itertools import pairwise
from math import floor

import numpy as np
import pytest
from bridge_helpers import act_spec, joint_state, obs_spec, write_bag

from rosetta.contract.schema import Align, Channel, Source
from rosetta.contract.specs import ActionStreamSpec
from rosetta.frames.codecs import decode_value
from rosetta.frames.layout import FrameLayout
from rosetta.frames.recording import EpisodePlan
from rosetta.frames.resample import StreamBuffer
from rosetta.policies.chunking import ChunkScheduler
from rosetta_ros.offline.bag_frames import iter_bag_frames

FPS = 10
SEC = 1_000_000_000
T0 = 1_000_000_000  # arbitrary bag epoch


SPECS = [
    obs_spec("observation.state", ["position.j1", "position.j2"], "/obs_a", fps=FPS),
    obs_spec("observation.env", ["position.e1"], "/obs_b", fps=FPS),
    act_spec("action", ["position.a1"], "/cmd", fps=FPS),
]
WARMUP_KEYS = {"observation.state", "observation.env"}


# (topic, receive_ns, msg). /obs_b starts late (warmup skips ticks 0 and 1);
# /obs_a has a message at EXACTLY tick 3 (T0 + 300ms); /cmd starts even later
# and must not gate warmup.
EVENTS = [
    ("/obs_a", T0, joint_state(["j1", "j2"], [1.0, 2.0])),
    ("/obs_a", T0 + 95_000_000, joint_state(["j1", "j2"], [3.0, 4.0])),
    ("/obs_b", T0 + 150_000_000, joint_state(["e1"], [7.0])),
    ("/obs_a", T0 + 300_000_000, joint_state(["j1", "j2"], [5.0, 6.0])),  # exact tick boundary
    ("/obs_b", T0 + 400_000_000, joint_state(["e1"], [8.0])),
    ("/cmd", T0 + 450_000_000, joint_state(["a1"], [9.0])),
]


def _oracle_frames(specs, events, warmup_keys, fps=FPS):
    """Live-semantics oracle: at each grid tick t, push every event with
    receive time <= t into the same StreamBuffers the bridge uses, then sample.
    A frame is the observations at one tick and the action at the next, through
    the same FrameLayout. Ticks before all warmup buffers have data are skipped.
    Tick k is start + k / fps seconds, floored to the nanosecond, up to the last
    tick at or before the final event."""
    layout = FrameLayout(specs)
    buffers = [StreamBuffer.from_spec(spec) for spec in specs]

    events = sorted(events, key=lambda e: e[1])
    start_ns = events[0][1]
    end_ns = events[-1][1]
    ticks = []
    while (t := start_ns + floor(Fraction(len(ticks) * SEC, fps))) <= end_ns:
        ticks.append(t)

    sampled = []
    ev = 0
    warmed_up = False
    for tick_ns in ticks:
        while ev < len(events) and events[ev][1] <= tick_ns:
            topic, ns, msg = events[ev]
            for spec, buf in zip(specs, buffers, strict=False):
                if spec.source.channel.topic == topic:
                    buf.push(ns, decode_value(msg, spec))
            ev += 1
        if not warmed_up:
            warmed_up = all(
                buf.last_ts is not None for spec, buf in zip(specs, buffers, strict=False) if spec.key in warmup_keys
            )
            if not warmed_up:
                continue
        sampled.append([buf.sample(tick_ns) for buf in buffers])
    return [
        layout.assemble([n if spec.key == "action" else s for spec, s, n in zip(specs, seen, then, strict=True)])
        for seen, then in pairwise(sampled)
    ]


@pytest.fixture
def bag_dir(tmp_path):
    d = tmp_path / "bag"
    write_bag(d, EVENTS)
    return d


def test_porter_matches_live_oracle(bag_dir):
    ported = list(iter_bag_frames(bag_dir, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))
    oracle = _oracle_frames(SPECS, EVENTS, WARMUP_KEYS)

    assert len(ported) == len(oracle), f"porter emitted {len(ported)} frames, live oracle expects {len(oracle)}"
    for i, (p, o) in enumerate(zip(ported, oracle, strict=False)):
        for key in ("observation.state", "observation.env", "action"):
            np.testing.assert_array_equal(p[key], o[key], err_msg=f"frame {i} key {key}")
        assert p["is_first"][0] == (i == 0)
        assert p["is_last"][0] == (i == len(oracle) - 1)
        assert p["is_terminal"][0] == (i == len(oracle) - 1)


@pytest.mark.parametrize("reply_ticks", [0, 2])
def test_a_command_plays_as_long_after_its_observation_as_it_was_demonstrated(tmp_path, reply_ticks):
    # The state counts ticks and command k answers it 2 ms later, so a tick
    # finds command k in force from tick k + 1 on. A model that learned the port
    # exactly must put it in force from there too, however long it takes to reply.
    period = SEC // FPS
    events = []
    for k in range(40):
        events.append(("/js", T0 + k * period, joint_state(["j1"], [float(k)])))
        events.append(("/cmd", T0 + k * period + 2_000_000, joint_state(["a1"], [float(k)])))
    specs = [obs_spec("observation.state", ["position.j1"], "/js", fps=FPS), SPECS[2]]
    write_bag(tmp_path / "demo", events)
    learned = {
        float(f["observation.state"][0]): float(f["action"][0])
        for f in iter_bag_frames(tmp_path / "demo", EpisodePlan.of(specs, warmup_keys={"observation.state"}))
    }

    # The runner's tick: play, then observe. The state at tick k is k again.
    now = [0.0]
    scheduler = ChunkScheduler(action_interval=1 / FPS, refill_seconds=0.3, starvation_grace_s=9, clock=lambda: now[0])
    asked, first_played = None, {}
    for tick in range(30):
        now[0] = tick / FPS
        if asked is not None and tick > asked[1] + reply_ticks:
            request, seen = asked
            scheduler.deliver(request, np.array([[learned[float(seen + i)]] for i in range(8)]), 8)
            asked = None
        rows = scheduler.pop()
        if rows is not None:
            first_played.setdefault(int(rows[0][0]), tick)
        request = scheduler.request(scheduler.observe(now[0]))
        if request is not None:
            asked = (request, tick)

    # The first chunk (8 rows) plays from when it arrives: nothing was playing to line it up with.
    lined_up = {command: tick for command, tick in first_played.items() if command >= 8}
    assert len(lined_up) > 15
    assert lined_up == {command: command + 1 for command in lined_up}


def test_porter_grid_does_not_drift_when_period_is_not_whole_ns(tmp_path):
    # At 15 fps the period is 66666666.67 ns. Tick 3 is exactly T0 + 200 ms,
    # and the bag ends 5 ns before tick 15, so 15 ticks give 14 frames. A grid
    # built by adding the truncated period puts tick 3 at T0 + 199999998, so the
    # message at 200 ms lands in frame 4, and it fits a 16th tick before the end.
    fps = 15
    specs = [
        obs_spec("observation.state", ["position.j1", "position.j2"], "/obs_a", fps=fps),
        obs_spec("observation.env", ["position.e1"], "/obs_b", fps=fps),
        act_spec("action", ["position.a1"], "/cmd", fps=fps),
    ]
    events = [
        ("/obs_a", T0, joint_state(["j1", "j2"], [1.0, 2.0])),
        ("/obs_b", T0, joint_state(["e1"], [7.0])),
        ("/obs_a", T0 + 200_000_000, joint_state(["j1", "j2"], [3.0, 4.0])),  # exactly tick 3
        ("/cmd", T0 + 500_000_000, joint_state(["a1"], [9.0])),
        ("/obs_b", T0 + SEC - 5, joint_state(["e1"], [8.0])),  # 5 ns before tick 15
    ]
    d = tmp_path / "bag_15fps"
    write_bag(d, events)

    ported = list(iter_bag_frames(d, EpisodePlan.of(specs, warmup_keys=WARMUP_KEYS)))
    oracle = _oracle_frames(specs, events, WARMUP_KEYS, fps=fps)

    assert len(ported) == len(oracle) == 14
    np.testing.assert_array_equal(ported[3]["observation.state"], [3.0, 4.0])
    for i, (p, o) in enumerate(zip(ported, oracle, strict=True)):
        for key in ("observation.state", "observation.env", "action"):
            np.testing.assert_array_equal(p[key], o[key], err_msg=f"frame {i} key {key}")
        assert p["is_last"][0] == (i == len(oracle) - 1)


def test_warmup_skips_until_all_observations_present(bag_dir):
    # Grid: T0, +100, +200, +300, +400 ms. /obs_b first sample at +150ms ->
    # ticks 0 and 1 skipped; 2 frames emitted (+200, +300), the tick at +400
    # completing the second.
    ported = list(iter_bag_frames(bag_dir, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))
    assert len(ported) == 2
    # First emitted frame holds the latest data as of +200ms.
    np.testing.assert_array_equal(ported[0]["observation.state"], [3.0, 4.0])
    np.testing.assert_array_equal(ported[0]["observation.env"], [7.0])
    # Late /cmd stream did not gate warmup; it zero-fills until its message.
    np.testing.assert_array_equal(ported[0]["action"], [0.0])
    # /obs_a's [5, 6] arrives exactly at +300ms: sample(t) includes ts <= t,
    # so the +300ms frame carries it.
    np.testing.assert_array_equal(ported[1]["observation.state"], [5.0, 6.0])


def test_observation_stream_with_no_messages_raises(tmp_path):
    # /obs_b topic exists in the bag but never publishes: warmup cannot
    # complete and the porter must fail loudly instead of emitting zeros.
    events = [e for e in EVENTS if e[0] != "/obs_b"]
    d = tmp_path / "bag_stale"
    write_bag(d, events, extra_topics={"/obs_b": "sensor_msgs/msg/JointState"})
    with pytest.raises(RuntimeError, match="observation.env"):
        list(iter_bag_frames(d, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))


def test_observation_topic_absent_from_bag_raises(tmp_path):
    # /obs_b not even registered in the bag (wrong topic name in the contract):
    # must fail fast with a clear message instead of silently training on
    # 100% fabricated zeros for that stream.
    events = [e for e in EVENTS if e[0] != "/obs_b"]
    d = tmp_path / "bag_absent"
    write_bag(d, events)
    with pytest.raises(RuntimeError, match="missing from bag.*observation.env"):
        list(iter_bag_frames(d, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))


def test_a_bag_holding_fewer_messages_than_its_metadata_lists_raises(tmp_path):
    # What a reader sees of a data file cut short: metadata.yaml, written at
    # record time, lists more messages than the file holds. The grid spans the
    # recorded duration, so the missing end would port as held values.
    d = tmp_path / "bag_truncated"
    write_bag(d, EVENTS)
    meta = d / "metadata.yaml"
    text = meta.read_text()
    listed = f"\n  message_count: {len(EVENTS)}\n"  # the bag's total, not a file's or a topic's
    assert text.count(listed) == 1
    meta.write_text(text.replace(listed, f"\n  message_count: {len(EVENTS) + 2}\n"))
    with pytest.raises(RuntimeError, match=f"read {len(EVENTS)} of the {len(EVENTS) + 2} messages"):
        list(iter_bag_frames(d, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))


@pytest.mark.parametrize(("first_command_s", "level"), [(2.0, logging.WARNING), (0.3, logging.INFO)])
def test_an_action_that_starts_late_is_reported_with_its_count(tmp_path, caplog, first_command_s, level):
    # The observation runs the whole 30 s. A frame whose next tick comes before
    # the first command zero-fills the action, which teaches a policy to command
    # zeros. A 2 s lead is under a tenth of the bag and still warns.
    events = [("/obs_a", T0 + k * SEC // 10, joint_state(["j1"], [float(k)])) for k in range(301)]
    lead = round(first_command_s * 10)
    events += [("/cmd", T0 + k * SEC // 10, joint_state(["a1"], [1.0])) for k in range(lead, 301)]
    specs = [obs_spec("observation.state", ["position.j1"], "/obs_a", fps=FPS), SPECS[2]]
    d = tmp_path / "late"
    write_bag(d, events)
    plan = EpisodePlan.of(specs, warmup_keys={"observation.state"}, warn_empty_keys={"action"})

    with caplog.at_level(logging.INFO):
        frames = list(iter_bag_frames(d, plan))

    message = f"late: action zero-filled at {lead - 1} of 300 frames: no sample from /cmd at those ticks"
    assert [(r.levelno, r.getMessage()) for r in caplog.records if "zero-filled" in r.getMessage()] == [
        (level, message)
    ]
    assert [float(f["action"][0]) for f in frames] == [0.0] * (lead - 1) + [1.0] * (301 - lead)


def test_an_observation_without_a_sample_at_any_tick_is_warned_about(tmp_path, caplog):
    # Every message lands 50 ms after a tick, far outside a 1 ms asof
    # tolerance: warmup passes on the first message, then every frame is zeros.
    # The command at T0 starts the bag, so the ticks fall between messages.
    asof = obs_spec("observation.state", ["position.j1"], "/obs_a", fps=FPS, align=Align("asof", "receive", 1))
    events = [("/cmd", T0, joint_state(["a1"], [1.0]))]
    events += [("/obs_a", T0 + 50_000_000 + k * SEC // 10, joint_state(["j1"], [1.0])) for k in range(20)]
    d = tmp_path / "never"
    write_bag(d, events)

    with caplog.at_level(logging.WARNING):
        frames = list(iter_bag_frames(d, EpisodePlan.of([asof, SPECS[2]], warmup_keys={"observation.state"})))

    n = len(frames)
    assert f"never: observation.state zero-filled at {n} of {n} frames: no sample from /obs_a at those ticks" in (
        caplog.messages
    )


def test_absent_action_topic_still_ports(tmp_path, caplog):
    # Non-warmup streams (actions) may legitimately be absent: warn + zero-fill.
    events = [e for e in EVENTS if e[0] != "/cmd"]
    d = tmp_path / "bag_no_cmd"
    write_bag(d, events)
    with caplog.at_level(logging.WARNING):
        ported = list(iter_bag_frames(d, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))
    # Named, so the bag can be found among a thousand.
    assert "bag_no_cmd: topic /cmd not in bag, action will be zero-filled" in caplog.messages
    assert ported
    for frame in ported:
        np.testing.assert_array_equal(frame["action"], [0.0])


def test_an_action_topic_with_no_messages_is_warned_about(tmp_path, caplog):
    # Recorded but never published, as when the teleop node wasn't running.
    # The port still succeeds, but every action is zero, which trains a
    # policy that does nothing. The porter passes the action keys.
    events = [e for e in EVENTS if e[0] != "/cmd"]
    d = tmp_path / "bag_silent_cmd"
    write_bag(d, events, extra_topics={"/cmd": "sensor_msgs/msg/JointState"})
    with caplog.at_level(logging.WARNING):
        assert list(iter_bag_frames(d, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS, warn_empty_keys={"action"})))
    assert "bag_silent_cmd: /cmd has no messages, action is all zeros" in caplog.messages


def test_action_messages_that_were_all_dropped_are_not_reported_as_missing(tmp_path, caplog):
    # Unstamped messages on a header-aligned action are dropped by the ingest,
    # which warns about that itself. The topic did have messages.
    header_action = act_spec("action", ["position.a1"], "/cmd", fps=FPS)
    header_action = dataclasses.replace(
        header_action, source=dataclasses.replace(header_action.source, align=Align("hold", "header"))
    )
    specs = [s for s in SPECS if s.key != "action"] + [header_action]
    d = tmp_path / "bag_unstamped_cmd"
    write_bag(d, EVENTS)  # /cmd messages carry no header stamp
    with caplog.at_level(logging.WARNING):
        list(iter_bag_frames(d, EpisodePlan.of(specs, warmup_keys=WARMUP_KEYS, warn_empty_keys={"action"})))
    assert not [m for m in caplog.messages if "has no messages" in m]


def test_undecodable_spec_fails_fast(bag_dir):
    # A channel type with no registered decoder is valid live (actions are
    # never decoded there) but unportable: the porter records every spec, so it must refuse
    # up front rather than silently record an all-zero column.
    encode_only = ActionStreamSpec(
        key="action.aux",
        names=["g1"],
        fps=FPS,
        source=Source(
            channel=Channel(topic="/grip", type="test_msgs/msg/EncodeOnly"),
            align=Align("hold", "receive"),
        ),
        dtype="float64",
    )
    with pytest.raises(RuntimeError, match="cannot be decoded for porting"):
        next(iter_bag_frames(bag_dir, EpisodePlan.of([*SPECS, encode_only], warmup_keys=WARMUP_KEYS)))


def test_header_timeline_drop_and_recovery_offline(tmp_path):
    # Offline twin of the live ingest guard: an unstamped message on a
    # header-timeline stream is dropped, a stamped one recovers, and porting
    # continues instead of dying or fabricating a timestamp. The warn-once
    # itself is test_ingest_timeline's.
    spec = obs_spec("observation.h", ["position.j1"], "/obs_h", fps=FPS, align=Align("hold", "header"))
    events = [
        ("/obs_h", T0, joint_state(["j1"], [1.0])),  # zero stamp -> dropped
        ("/obs_h", T0 + 50_000_000, joint_state(["j1"], [2.0], stamp_ns=T0 + 50_000_000)),
        ("/obs_h", T0 + 150_000_000, joint_state(["j1"], [3.0], stamp_ns=T0 + 150_000_000)),
    ]
    d = tmp_path / "bag_header"
    write_bag(d, events)

    frames = list(iter_bag_frames(d, EpisodePlan.of([spec], warmup_keys={"observation.h"})))

    # Tick 0 (T0) is a warmup skip (its only message was dropped); the first
    # emitted frame carries the recovered, stamped value.
    np.testing.assert_array_equal(frames[0]["observation.h"], [2.0])
