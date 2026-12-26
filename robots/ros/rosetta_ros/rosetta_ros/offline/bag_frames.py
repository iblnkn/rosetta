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

"""
Bag frame source: frame production from rosbag2 recordings.

The offline counterpart to the live TopicBridge. It reads rosbag2 files and
feeds them through core: ``StreamIngest`` to decode on the contract's
timeline, ``StreamBuffer`` to pick each tick's sample, and the rules of an
episode in :mod:`rosetta.frames.recording` (the plan, the warmup gate, the
grid, the frame with its markers and task). What is left here is the bag:
reading it, routing its topics, and interleaving its messages with the ticks.
No dependency on any policy framework.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from rosetta.codecs import has_decoder
from rosetta.contract.specs import StreamSpec
from rosetta.frames.ingest import StreamIngest
from rosetta.frames.layout import FrameLayout
from rosetta.frames.recording import EpisodePlan, TaskSource, TickGrid, episode_frame, warmed_up
from rosetta.frames.resample import StreamBuffer
from rosetta_ros.bag_metadata import (
    BAG_CONTRACT_KEY,
    BAG_METADATA_KEY,
    read_bag_metadata,
    read_custom_field,
    read_task,
)
from rosetta_ros.timelines import get_message_timestamp_ns

# ---------- Bag discovery ----------


def find_bag_dirs(raw_dir: Path, *, num_shards: int | None = None, shard_index: int | None = None) -> list[Path]:
    """Find all bag directories (identified by metadata.yaml), optionally sharded.

    Symlinked directories are followed, so a dataset can gather setups
    recorded elsewhere. A bag reached by two paths counts once, under the
    path a walk in sorted order reaches first, and a symlink loop is walked
    once. Sharding
    (``num_shards``/``shard_index``) selects a deterministic stride subset for
    parallel or SLURM porting. Finding no bags at all is an error; a valid
    shard that happens to receive none is an empty list.
    """
    found: list[Path] = []
    visited: set[str] = set()
    for root, dirs, files in os.walk(raw_dir, followlinks=True):
        real = os.path.realpath(root)
        if real in visited:
            dirs[:] = []  # a loop, or a directory already walked by another path
            continue
        visited.add(real)
        dirs.sort()  # walk in sorted order, so which path a bag is found by never varies
        if "metadata.yaml" in files:
            found.append(Path(root))
    bag_dirs = sorted(found)
    if not bag_dirs:
        raise RuntimeError(f"No bag directories found in {raw_dir}")
    logging.info("Found %d bags in %s", len(bag_dirs), raw_dir)

    if num_shards is None:
        return bag_dirs
    if shard_index is None:
        raise ValueError("shard_index required when num_shards is specified")
    if shard_index >= num_shards:
        raise ValueError(f"shard_index ({shard_index}) >= num_shards ({num_shards})")

    shard = bag_dirs[shard_index::num_shards]
    logging.info("Shard %d/%d: processing %d bags", shard_index, num_shards, len(shard))
    return shard


def read_bag_contract_text(bag_dir: Path) -> str:
    """Read the contract embedded at record time for one bag (empty if absent)."""
    return read_custom_field(read_bag_metadata(bag_dir), BAG_CONTRACT_KEY)


# ---------- Internal helpers ----------


def _get_topic_types(reader: rosbag2_py.SequentialReader) -> dict[str, str]:
    """Get topic -> type mapping from bag."""
    return {t.name: t.type for t in reader.get_all_topics_and_types()}


def _build_buffers(
    plan: EpisodePlan,
    topic_types: dict[str, str],
    bag_name: str = "",
) -> tuple[list[tuple[StreamSpec, StreamBuffer]], dict[str, list[int]]]:
    """
    Create per-spec StreamBuffers plus a topic routing table.

    Every spec gets a buffer, in spec order, including specs whose topic is
    missing from the bag: a stream the plan zero-fills is warned about here
    (its buffer never fills, so it zero-fills at sample time, matching the
    live bridge and the declared feature shapes), and one the plan refuses is
    rejected by :func:`_open_and_validate`. ``routing`` maps each bag topic to
    the indices of all entries reading it (several specs may read one topic
    with different selectors). Raises ValueError if specs routed to one topic
    declare different msg_types (the message is deserialized once per topic).

    Returns
    -------
        (entries, routing): ordered list of (spec, buffer), and
        topic -> [entry indices].

    """
    entries: list[tuple[StreamSpec, StreamBuffer]] = []
    routing: dict[str, list[int]] = {}
    found_any = False

    for i, spec in enumerate(plan.specs):
        entries.append((spec, StreamBuffer.from_spec(spec)))

        if spec.source.channel.topic not in topic_types:
            if plan.absent(spec.key) == "zero_fill":
                logging.warning(
                    "%s: topic %s not in bag, %s will be zero-filled", bag_name, spec.source.channel.topic, spec.key
                )
            continue
        found_any = True
        routing.setdefault(spec.source.channel.topic, []).append(i)

    if not found_any:
        raise RuntimeError("No contract topics found in bag")

    # One deserialize per topic requires all routed specs to agree on the type.
    for topic, idxs in routing.items():
        types = {entries[i][0].source.channel.type for i in idxs}
        if len(types) > 1:
            raise ValueError(
                f"Topic '{topic}' is declared with conflicting msg_types "
                f"{sorted(types)} across contract specs; unify the entries."
            )

    return entries, routing


def _message_count(info: dict[str, Any]) -> int:
    """metadata.yaml's total message count, 0 when it gives none (hand-written metadata)."""
    count = info.get("message_count")
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _get_bag_time_bounds_ns(reader: rosbag2_py.SequentialReader) -> tuple[int, int]:
    """Get time bounds from bag metadata."""
    metadata = reader.get_metadata()
    start_time = metadata.starting_time
    duration = metadata.duration
    # rosbag2_py returns Time/Duration objects with .nanoseconds property
    start_ns = start_time.nanoseconds
    duration_ns = duration.nanoseconds
    return start_ns, start_ns + duration_ns


# A completed warmup is always logged once. It escalates from info to warning
# when the skipped tick count exceeds the larger of WARMUP_WARN_SECONDS worth of
# frames or WARMUP_WARN_FRACTION of the whole bag. A long warmup points at a late
# sensor, a wrong topic name, or clock skew, all worth a look. An action
# zero-filled for more than WARMUP_WARN_SECONDS of frames is warned about
# whatever the bag's length: each of those frames teaches commanding zeros.
WARMUP_WARN_SECONDS = 1.0
WARMUP_WARN_FRACTION = 0.1


@dataclass(frozen=True)
class _OpenBag:
    """An opened, validated bag plus the tick grid to sample it on."""

    reader: rosbag2_py.SequentialReader
    entries: list[tuple[StreamSpec, StreamBuffer]]
    routing: dict[str, list[int]]
    layout: FrameLayout
    warmup_idxs: list[int]
    task: str
    grid: TickGrid
    expected_messages: int  # metadata.yaml's message_count, 0 when it gives none
    end_ns: int  # the bag's end, from its metadata


def _open_and_validate(bag_dir: Path, plan: EpisodePlan) -> _OpenBag:
    """Open a bag, route its topics to per-spec buffers, and refuse bad ports.

    Split out of :func:`iter_bag_frames` so these checks read (and fail) on
    their own, leaving the generator to hold only the part that has to be read
    as a whole: the interleaving of message reads with tick emissions.

    Both checks here refuse a port that would otherwise *succeed* while writing
    fabricated data, which is worse than any crash: an undecodable stream and
    an absent observation topic both end up as silent all-zero columns.

    Raises:
        RuntimeError: a contract stream cannot be decoded, or a topic the
            plan refuses to go without (an observation) is absent from the bag.

    """
    meta = read_bag_metadata(bag_dir)
    info = meta.get(BAG_METADATA_KEY, {})
    storage_id = info.get("storage_identifier", "mcap")

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id=storage_id),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    try:
        topic_types = _get_topic_types(reader)
        entries, routing = _build_buffers(plan, topic_types, bag_dir.name)

        # Encode-only channel types are valid for live serving (actions are
        # never decoded there), but porting *records* every spec, so an
        # undecodable one would silently produce an all-zero dataset column via
        # the ingest drop path.
        undecodable = sorted(
            f"{spec.key} ({spec.source.channel.type})"
            for spec, _ in entries
            if not spec.source.channel.decoder and not has_decoder(spec.source.channel.type)
        )
        if undecodable:
            raise RuntimeError(
                f"contract streams cannot be decoded for porting: {undecodable}. "
                f"Their message types are encode-only (no registered or inline decoder), so the "
                f"port could only record zeros for them. Register a decoder or set 'decoder:' on "
                f"the channel."
            )

        # Topics the plan refuses to go without (the observations): their
        # buffers could never fill, so every frame would silently carry
        # fabricated zeros for them. The rest were warned about and zero-fill.
        absent = sorted(
            f"{spec.key} ({spec.source.channel.topic})"
            for spec, _ in entries
            if plan.absent(spec.key) == "refuse" and spec.source.channel.topic not in topic_types
        )
        if absent:
            raise RuntimeError(
                f"observation topics missing from bag: {absent}. Check the contract topic names against the recording."
            )

        start_ns, end_ns = _get_bag_time_bounds_ns(reader)
        return _OpenBag(
            reader=reader,
            entries=entries,
            routing=routing,
            layout=FrameLayout(list(plan.specs)),
            warmup_idxs=sorted({i for idxs in routing.values() for i in idxs if entries[i][0].key in plan.warmup_keys}),
            task=read_task(meta),
            grid=TickGrid.from_span(start_ns, end_ns, plan.fps),
            expected_messages=_message_count(info),
            end_ns=end_ns,
        )
    except Exception:
        reader.close()  # a refused port must not leak the bag's file handles
        raise


def iter_bag_frames(bag_dir: Path, plan: EpisodePlan) -> Iterator[dict[str, Any]]:
    """
    Yield resampled frame dicts from a single bag, by ``plan``'s rules.

    Uses StreamBuffer for resampling, identical to live inference: a message
    received exactly at a tick is included in that tick's frame (offline tick
    t covers receive times <= t, matching the live ``StreamBuffer.sample``
    semantics). The rules of the episode are core's
    (:mod:`rosetta.frames.recording`): ticks are skipped until every warmup
    stream has a sample, the grid stays anchored at the bag start, a frame
    holds the observations at its tick and every other stream at the next one
    (:meth:`~rosetta.frames.recording.EpisodePlan.ticks_after`), each frame
    carries the markers and the task, and the task is the latest string on a
    task topic, else the task recorded in the bag's metadata.

    Raises RuntimeError if a topic the plan refuses to go without is absent
    from the bag (a wrong topic name in the contract would otherwise train on
    fabricated zeros) or if warmup never completes (a present topic produced
    no samples). A stream in ``plan.warn_empty_keys`` whose topic is in the bag
    but delivered no message is warned about once the bag has been read.
    """
    bag = _open_and_validate(bag_dir, plan)
    reader, entries, routing, layout, grid = bag.reader, bag.entries, bag.routing, bag.layout, bag.grid
    # Messages routed to each entry, for warn_empty_keys. A buffer's last_ts
    # can't stand in: a clock reset clears it, and a dropped message never sets it.
    received = [0] * len(entries)
    routed = {i for idxs in routing.values() for i in idxs}
    warn_empty = [i for i in sorted(routed) if entries[i][0].key in plan.warn_empty_keys]
    warmup_idxs = bag.warmup_idxs
    warmup_buffers = [entries[i][1] for i in warmup_idxs]
    fps, step, start_ns, n_ticks = plan.fps, grid.step_ns, grid.start_ns, grid.n_ticks

    read = 0  # every message, routed or not, to compare with metadata.yaml's count
    filled = [0] * len(entries)  # frames each entry had no sample at, so assembly zero-filled it
    tick_idx = 0
    tick_ns = start_ns
    after = [plan.ticks_after(spec.key) for spec, _ in entries]
    begun: tuple[list[Any], str] | None = None  # the last tick's samples and task, a frame waiting for the next tick
    warm = warmed_up(warmup_buffers)  # no routed warmup streams: emit from tick 0
    skipped = 0
    emitted = 0
    # Same timestamp/decode/push policy as the live bridge (parity by
    # construction): decode failures drop the message with a warn-once.
    ingest = StreamIngest(warn=logging.warning, info=logging.info, stamp=get_message_timestamp_ns)

    task_topics = plan.task_topics
    task = TaskSource(bag.task, warn=lambda message: logging.warning("%s: %s", bag_dir.name, message))

    def _log_warmup() -> None:
        seconds = skipped * step / 1e9
        delays = {entries[i][0].key: (entries[i][1].last_ts or start_ns) - start_ns for i in warmup_idxs}
        detail = ", ".join(f"{k}: +{ns / 1e9:.2f}s" for k, ns in sorted(delays.items()))
        if skipped > max(int(fps * WARMUP_WARN_SECONDS), int(n_ticks * WARMUP_WARN_FRACTION)):
            logging.warning(
                "%s: skipped %d warmup ticks (%.2fs) waiting for observation "
                "streams; stream delays (latest sample at warmup): %s",
                bag_dir.name,
                skipped,
                seconds,
                detail,
            )
        else:
            logging.info("%s: skipped %d warmup ticks (%.2fs)", bag_dir.name, skipped, seconds)

    def _try_emit() -> dict[str, Any] | None:
        """The frame the current tick completes, or None: while warming up, and at the first tick after it."""
        nonlocal warm, skipped, emitted, begun
        if not warm:
            warm = warmed_up(warmup_buffers)
            if warm and skipped:
                _log_warmup()
        if not warm:
            skipped += 1
            return None
        samples = [buffer.sample(tick_ns) for _, buffer in entries]
        begins = (samples, task.task)
        # With nothing but observations, a tick completes its own frame.
        completes, begun = (begun if any(after) else begins), begins
        if completes is None:
            return None
        observed, frame_task = completes
        values = [samples[i] if later else observed[i] for i, later in enumerate(after)]
        for i, value in enumerate(values):
            if value is None:
                filled[i] += 1
        frame = episode_frame(values, layout, first=emitted == 0, last=tick_idx == n_ticks - 1, task=frame_task)
        emitted += 1
        return frame

    try:
        while reader.has_next():
            # read_next() is deprecated on Lyrical and warns once per message. The send
            # timestamp read_next_ext() also returns isn't used.
            topic, data, bag_ns, _ = reader.read_next_ext()
            read += 1

            # Emit ticks strictly before this message's receive time. The strict
            # comparison keeps a message received exactly at tick t in frame t
            # (it is pushed below, before the tick is emitted).
            while tick_idx < n_ticks and tick_ns < bag_ns:
                frame = _try_emit()
                if frame is not None:
                    yield frame
                tick_idx += 1
                tick_ns = grid.tick(tick_idx)

            if topic in task_topics:
                task.take(deserialize_message(data, get_message(task_topics[topic])), topic, task_topics[topic])

            # Route the message to every spec reading this topic (one deserialize,
            # one ingest per routed spec — selectors may differ).
            if topic in routing:
                msg = None
                for i in routing[topic]:
                    received[i] += 1
                    spec, buffer = entries[i]
                    if msg is None:
                        msg = deserialize_message(data, get_message(spec.source.channel.type))
                    ingest.ingest(msg, spec, buffer, i, receive_ns=bag_ns)

        # The grid spans metadata.yaml's duration, so a data file cut short (a
        # recorder killed mid-write) would drain its missing end as held values.
        if read < bag.expected_messages:
            raise RuntimeError(
                f"bag ends early: read {read} of the {bag.expected_messages} messages its metadata.yaml "
                f"lists, so its data file is truncated. `ros2 bag reindex` rebuilds metadata.yaml from "
                f"what the file holds."
            )

        # Drain ticks past the last message.
        while tick_idx < n_ticks:
            frame = _try_emit()
            if frame is not None:
                yield frame
            tick_idx += 1
            tick_ns = grid.tick(tick_idx)

        if emitted == 0:
            stale = [entries[i][0].key for i in warmup_idxs if entries[i][1].last_ts is None]
            if stale:
                raise RuntimeError(f"no frames emitted: observation streams never produced a sample: {stale}")
            raise RuntimeError(
                f"no frames emitted: the bag lasts {(bag.end_ns - start_ns) / 1e9:.3f} s and ends before a tick "
                f"at which every observation has a sample{', and the tick after it' if any(after) else ''}"
            )
        for i in warn_empty:
            if received[i] == 0:
                spec = entries[i][0]
                logging.warning(
                    "%s: %s has no messages, %s is all zeros", bag_dir.name, spec.source.channel.topic, spec.key
                )
        # A topic that did deliver can still leave ticks without a sample: an
        # action before its first command, or messages the decoder dropped or
        # an asof tolerance never matched. A long run of zero actions trains a
        # policy to command zeros, and a key zero at every frame is never data.
        for i in sorted(routed):
            if not received[i] or not filled[i]:
                continue
            spec = entries[i][0]
            if filled[i] == emitted or (spec.key in plan.warn_empty_keys and filled[i] > fps * WARMUP_WARN_SECONDS):
                log = logging.warning
            elif spec.key in plan.warn_empty_keys:
                log = logging.info
            else:
                continue
            log(
                "%s: %s zero-filled at %d of %d frames: no sample from %s at those ticks",
                bag_dir.name,
                spec.key,
                filled[i],
                emitted,
                spec.source.channel.topic,
            )
    finally:
        # Generator: this runs on normal completion, on an exception, and on
        # GeneratorExit when a consumer abandons the iteration early. The
        # writer side closes just as deliberately -- an unclosed reader holds
        # the bag's file handles until GC, and a port walks thousands of bags.
        reader.close()
