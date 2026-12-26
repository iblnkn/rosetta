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

"""ROS2 observation/action plumbing on the LifecycleNode that owns it.

TopicBridge is the live side of the robot interface. It owns the
observation subscriptions, lifecycle action publishers, per-stream resampling
buffers, and the safety watchdog, all created on the owning ``rclpy.lifecycle.Node``.

Ingest, timestamping, and resampling are shared with the offline bag porter, so
the same messages in the same order yield the same observations from a bag and
from a live robot. The frame dict is what every consumer of the bridge sees:

- ``sample_frame()`` returns ``{contract_key: array | str}``: numpy, except
  values that arrived in device memory (see ``buffer_backends``).
- ``publish_frame()`` consumes ``{contract_key: np.ndarray}``.

Nothing here depends on LeRobot or any policy framework. Dataset writers and
policy runners convert these frame dicts to their own shapes.
"""

from __future__ import annotations

import threading
from functools import partial
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from rclpy.lifecycle import Publisher
from rclpy.subscription import Subscription
from rclpy.timer import Timer
from rosidl_runtime_py.utilities import get_message

from rosetta.contract.schema import Channel, SafetyBehavior
from rosetta.contract.specs import ActionStreamSpec, ObservationStreamSpec
from rosetta.frames.codecs import NonFiniteActionError, encode_value, host_only_reason, takes_rows
from rosetta.frames.ingest import StreamIngest
from rosetta.frames.layout import FrameLayout
from rosetta.frames.recording import TaskSource, warmed_up
from rosetta.frames.resample import StreamBuffer, tick_ns
from rosetta.frames.safety import safety_command
from rosetta_ros.buffers import device_memory_unavailable
from rosetta_ros.lifecycle import lifecycle_state_label
from rosetta_ros.timelines import get_message_timestamp_ns
from rosetta_ros.topics import qos_profile_from_dict

__all__ = [
    "RosClock",
    "TopicBridge",
]

if TYPE_CHECKING:
    from rclpy.clock import Clock
    from rclpy.lifecycle import LifecycleNode

# Watchdog fires after this many frame periods without an action.
WATCHDOG_PERIODS = 2


class RosClock:
    """:class:`~rosetta.frames.protocols.RobotClock` over a node's clock (sim-time aware)."""

    __slots__ = ("_clock",)

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    @property
    def simulated(self) -> bool:
        """True when the node runs on ``/clock`` (``use_sim_time``)."""
        return bool(getattr(self._clock, "ros_time_is_active", False))

    def now_ns(self) -> int:
        return self._clock.now().nanoseconds


def _is_latched(spec: ObservationStreamSpec) -> bool:
    """True when the spec's channel declares transient_local (latched) durability."""
    return _latched(spec.source.channel)


def _latched(channel: Channel) -> bool:
    qos = channel.qos or {}
    return str(qos.get("durability", "")).lower().strip() == "transient_local"


class TopicBridge:
    """Own observation subscriptions, action publishers, and the watchdog on the owning node.

    This is not itself a Node. It creates ROS2 entities (subscriptions,
    lifecycle publishers, timers) on the owning LifecycleNode in setup() and
    destroys them in teardown(), so its lifetime is bounded by the owning node's.

    The owning node's lifecycle transitions activate and deactivate the lifecycle
    publishers. Each publisher's ``is_activated`` flag gates publishing, so an
    action encoded while inactive is silently dropped rather than sent.

    Args:
        observation_specs: Resolved observation stream specs (subscriptions).
        action_specs: Resolved action stream specs (publishers).
        fps: Contract rate (Hz). Sets the watchdog period on the ROS clock, so
            the timeout tracks sim time under use_sim_time.
        buffer_backends: rosidl buffer backends (e.g. ``"cuda"``) a
            subscription accepts, so a publisher's device memory arrives
            without a copy and stays on its device. Applied to a stream only
            where its decoder and operators all handle device memory and
            this process can import it; setup() logs each stream's choice.
            Empty: host memory only, as before ROS 2 Lyrical.
        task_channels: The contract's task channels. The latest string on any
            of them is the frame's ``task``, as the porter stamps it.

    """

    def __init__(
        self,
        observation_specs: list[ObservationStreamSpec],
        action_specs: list[ActionStreamSpec],
        fps: int,
        buffer_backends: Sequence[str] = (),
        task_channels: Sequence[Channel] = (),
    ):
        self._observation_specs = list(observation_specs)
        self._task_channels = list(task_channels)
        # The latest string on a task channel. The frame carries it once one
        # arrives; the runner falls back to the run's own task until then.
        self._task = TaskSource()
        self._task_from: Channel | None = None  # the channel that set it
        self._action_specs = list(action_specs)
        self._fps = int(fps)
        self._buffer_backends = tuple(buffer_backends)

        # Layouts validate the key structure once. Several specs may share a key
        # and even a topic, so buffers and publishers below are positional lists
        # kept parallel to the spec lists, not keyed by contract key.
        self._obs_layout = FrameLayout(self._observation_specs)
        self._act_layout = FrameLayout(self._action_specs)

        # Populated in setup(), cleared in teardown().
        self._obs_buffers: list[tuple[ObservationStreamSpec, StreamBuffer]] = []
        self._act_publishers: list[tuple[ActionStreamSpec, Publisher]] = []
        self._subscriptions: list[Subscription] = []
        self._watchdog_timer: Timer | None = None

        # Spec positions currently reporting no data, for edge-triggered logging.
        self._missing_streams: set[int] = set()
        # Ingest holds the timestamp/decode/push policy shared with the bag
        # porter, which is what makes bag and live frames identical. The log
        # callbacks read self._node lazily because it is None until setup(), and
        # no message can reach ingest before setup() has run anyway.
        self._ingest = StreamIngest(
            warn=lambda m: self._node.get_logger().warning(m),
            info=lambda m: self._node.get_logger().info(m),
            stamp=get_message_timestamp_ns,
        )

        # Held while a command goes out and while the state below that records it
        # changes. A run publishes on its own thread and the watchdog fires on
        # the executor's, so without it a safety command could forget an action
        # sent beside it, and leave that action on the robot with the watchdog
        # disarmed. Reentrant: the watchdog sends the safety action holding it.
        self._command_lock = threading.RLock()
        self._last_action_ns: int | None = None
        self._last_sent: list[np.ndarray | None] = []
        # Per action channel, resolved in setup(): its encoder takes rows (a trajectory).
        self._takes_rows: list[bool] = []
        # Per trajectory channel: the plan it is sending (the rows of the last
        # new chunk), the index of the row playing now, and the stamp the plan
        # was first sent with. None: no plan to continue.
        self._sent_rows: list[tuple[np.ndarray, int, int] | None] = []

        # Host node, set in setup() and cleared in teardown().
        self._node: LifecycleNode | None = None

    def setup(self, node) -> None:
        """Create subscriptions, lifecycle publishers, and watchdog on the given node.

        Subscriptions start buffering immediately, before activation, so data is
        already flowing when the policy begins. Lifecycle publishers are created
        inactive and only publish once the owning node transitions to active.

        Args:
            node: The owning rclpy.lifecycle.Node (LifecycleNode).

        Raises:
            RuntimeError: If called a second time without an intervening
                teardown(), which would leak the first set of ROS entities.

        """
        if self._node is not None:
            raise RuntimeError("TopicBridge.setup() called twice without teardown()")
        self._node = node
        self._task = TaskSource(warn=node.get_logger().warning)

        # One subscription per spec. Several specs may read the same topic with
        # different selectors; each gets its own callback and buffer.
        for index, spec in enumerate(self._observation_specs):
            buffer = StreamBuffer.from_spec(spec)
            self._obs_buffers.append((spec, buffer))
            callback = partial(self._on_observation, spec=spec, buffer=buffer, index=index)
            accepted = self._accepted_buffer_backends(spec, node.get_logger())
            sub = node.create_subscription(
                get_message(spec.source.channel.type),
                spec.source.channel.topic,
                callback,
                qos_profile_from_dict(spec.source.channel.qos),
                **({"acceptable_buffer_backends": ",".join(accepted)} if accepted else {}),
            )
            self._subscriptions.append(sub)
        for channel in self._task_channels:
            sub = node.create_subscription(
                get_message(channel.type),
                channel.topic,
                partial(self._on_task, channel=channel),
                qos_profile_from_dict(channel.qos),
            )
            self._subscriptions.append(sub)

        # Lifecycle publishers stay inactive until the owning node activates.
        for spec in self._action_specs:
            pub = node.create_lifecycle_publisher(
                get_message(spec.source.channel.type),
                spec.source.channel.topic,
                qos_profile_from_dict(spec.source.channel.qos),
            )
            self._act_publishers.append((spec, pub))
        self._last_sent = [None] * len(self._act_publishers)
        self._takes_rows = [takes_rows(spec) for spec, _ in self._act_publishers]
        self._sent_rows = [None] * len(self._act_publishers)

        # The period comes from contract fps because the timer and the timeout
        # check both run on the ROS clock, which honors use_sim_time and /clock.
        # A bag played at any wall speed still times out on its own timeline.
        if self._should_use_watchdog():
            period_sec = WATCHDOG_PERIODS / self._fps
            self._watchdog_timer = node.create_timer(period_sec, self._on_watchdog)

        node.get_logger().info(
            f"TopicBridge: {len(self._observation_specs)} obs, {len(self._action_specs)} act @ {self._fps}Hz"
        )

    def _accepted_buffer_backends(self, spec: ObservationStreamSpec, logger) -> tuple[str, ...]:
        """The configured buffer backends ``spec``'s subscription can accept, logging why."""
        if not self._buffer_backends:
            return ()
        where = f"'{spec.key}' ({spec.source.channel.topic})"
        reason = host_only_reason(spec)
        if reason is not None:
            logger.info(f"{where} takes host memory: {reason}")
            return ()
        accepted = []
        for backend in self._buffer_backends:
            unavailable = device_memory_unavailable(backend)
            if unavailable is None:
                accepted.append(backend)
            else:
                logger.warning(f"{where} won't accept {backend} memory: {unavailable}")
        if accepted:
            logger.info(f"{where} accepts {', '.join(accepted)} memory; frames keep it on its device")
        return tuple(accepted)

    def teardown(self) -> None:
        """Destroy all ROS2 resources on the host node."""
        node = self._node
        if node is None:
            return

        if self._watchdog_timer is not None:
            node.destroy_timer(self._watchdog_timer)
            self._watchdog_timer = None

        for sub in self._subscriptions:
            node.destroy_subscription(sub)
        self._subscriptions.clear()

        for _, pub in self._act_publishers:
            node.destroy_publisher(pub)
        self._act_publishers.clear()

        self._obs_buffers.clear()
        self._missing_streams.clear()
        self._ingest.reset()
        self._last_sent = []
        self._takes_rows = []
        self._sent_rows = []
        self._task, self._task_from = TaskSource(), None
        self._last_action_ns = None
        self._node = None

    @property
    def warmed_up(self) -> bool:
        """True once every observation stream has delivered at least one message (core's warmup gate)."""
        return self._node is not None and warmed_up(buffer for _, buffer in self._obs_buffers)

    def observation_receipts(self) -> dict[tuple[str, str], int | None]:
        """When each observation stream last received a message, in nanoseconds on the node clock.

        Keyed by (frame key, topic). None before the first message. Latched
        (``transient_local``) streams are left out: they publish once by
        design, so their age says nothing about the robot. The node's
        observation watchdog reads this; it never crosses to a policy runner.
        """
        return {
            (spec.key, spec.source.channel.topic): buffer.last_received
            for spec, buffer in self._obs_buffers
            if not _is_latched(spec)
        }

    @property
    def clock(self) -> RosClock:
        """Host node clock (sim-time aware). Valid only after setup()."""
        if self._node is None:
            raise RuntimeError("TopicBridge.clock accessed before setup()")
        return RosClock(self._node.get_clock())

    def send_safety_action(self) -> None:
        """Publish each active stream's declared safety command, then disarm.

        What each stream publishes is core's rule
        (:func:`rosetta.frames.safety.safety_command`): zeros for ``zeros``,
        the last sent vector for ``hold`` (nothing when nothing was sent since
        setup or the last ``reset_state``), nothing for ``none``. Inactive
        publishers are skipped. Clearing
        ``_last_action_ns`` disarms the watchdog until a real frame arms it
        again, so this fires once per stall, not every tick.

        Called from the executor thread (the watchdog) and from a run's
        thread (a runner holding, a run ending).
        """
        if self._node is None:
            return
        with self._command_lock:
            stamp_ns = self._node.get_clock().now().nanoseconds
            to_publish = []
            for i, (spec, pub) in enumerate(self._act_publishers):
                if not pub.is_activated:
                    continue
                arr = safety_command(spec, self._last_sent[i])
                if arr is None:
                    continue
                to_publish.append((pub, encode_value(arr, spec, stamp_ns)))
            for pub, msg in to_publish:
                pub.publish(msg)
            self._last_action_ns = None
            self._sent_rows = [None] * len(self._act_publishers)  # a safety command replaced any trajectory

    def reset_state(self) -> None:
        """Clear episode-specific state between policy runs, keeping ROS entities.

        Unlike teardown(), this leaves subscriptions and publishers in place so
        the next episode starts without recreating them.
        """
        # Latched (transient_local) streams keep their value: nothing will
        # republish it, so dropping it would leave the stream permanently empty.
        for spec, buffer in self._obs_buffers:
            if not _is_latched(spec):
                buffer.reset()
        if self._task_from is not None and not _latched(self._task_from):
            self._task.clear()
            self._task_from = None

        self._missing_streams.clear()
        self._ingest.reset()

        with self._command_lock:
            self._last_action_ns = None
            # Drop the hold cache too, so a new episode never holds a stale command.
            self._last_sent = [None] * len(self._act_publishers)
            self._sent_rows = [None] * len(self._act_publishers)

    # -------------------- Observation / Action --------------------

    def _on_task(self, msg: Any, *, channel: Channel) -> None:
        """Take a task-channel message's string ``data`` as the task; anything else is ignored, as the porter does."""
        if self._task.take(msg, channel.topic, channel.type):
            self._task_from = channel

    def sample_values(self) -> list[Any]:
        """Sample every observation buffer in spec order, with None for no data yet.

        The pre-assembly view of :meth:`sample_frame`, for callers that need
        per-spec values. The teleoperator uses it to omit absent streams instead
        of zero-filling them.

        Returns:
            One entry per observation spec, in declaration order.

        """
        # Valid only after setup(): self._node is non-None here by contract.
        now_ns = self._node.get_clock().now().nanoseconds

        values: list[Any] = []
        for index, (spec, buffer) in enumerate(self._obs_buffers):
            data = buffer.sample(now_ns)
            # A stream with nothing since the last reset is warming up, not
            # missing: every run starts that way. One that never arrives is
            # named by whoever waits on warmed_up.
            self._log_stream_state(index, spec, data is None and buffer.last_ts is not None)
            values.append(data)
        return values

    def sample_frame(self, *, fill_missing: bool = True) -> dict[str, Any]:
        """Sample all observation buffers into a frame dict.

        Returns:
            ``{contract_key: array | str}``, the same shape the bag porter
            emits offline, with the same bytes. An image that arrived in
            device memory stays there, as an array of the backend that
            imported it. Missing streams are zero-filled so the frame keeps a
            stable shape (or, with ``fill_missing=False``, their keys are left
            out), and logged only on a missing/recovered transition. Specs
            sharing a key are concatenated in declaration order. Once a task
            channel has delivered a string, the frame also carries it as
            ``task``, as a ported frame does.

        """
        frame = self._obs_layout.assemble(self.sample_values(), fill_missing=fill_missing)
        if self._task.current is not None:
            frame["task"] = self._task.current
        return frame

    def publish_frame(self, action_frame: dict[str, Any]) -> dict[str, Any]:
        """Encode and publish an action frame to ROS2 topics.

        The frame maps each action key to a combined vector. Each vector is
        sliced per publishing stream (by selector count, declaration order) and
        encoded to a ROS message.

        Encode and publish are two separate phases: every spec is encoded first,
        and only if all succeed does anything reach the wire. So an encode
        failure never leaves a partial frame on hardware. A non-finite command
        (NaN or Inf from the policy) drops the whole frame with a throttled
        error rather than raising. Actions simply stop flowing, the watchdog then
        applies each channel's declared ``safety`` behavior, and a recovered
        policy resumes with no extra handshaking. ``_last_sent`` (the source for
        ``safety: hold``) therefore only ever holds fully validated frames.

        Args:
            action_frame: ``{contract_key: np.ndarray}`` for this tick: one
                action, or ``(n, dim)`` rows, the action playing now and the
                ones after it. A trajectory channel publishes every row,
                each tick. While the rows continue the plan it sent, their
                stamp is the plan's first stamp plus the ticks played since,
                so each resend is the same schedule and tick jitter never
                reaches the controller. The rest publish row 0, which is
                also what ``safety: hold`` holds.

        Returns:
            The same ``action_frame`` object, unchanged, for call chaining.
            Streams whose lifecycle publisher is inactive are neither published
            nor recorded as sent.

        Raises:
            The split call raises on a key or length mismatch rather than
            silently truncating; a NonFiniteActionError is caught here.

        """
        with self._command_lock:
            # Valid only after setup(): self._node is non-None here by contract.
            stamp_ns = self._node.get_clock().now().nanoseconds
            per_spec = self._act_layout.split(action_frame)

            # A trajectory channel resends the rest of its plan every tick, so a
            # controller that subscribes late, or takes the arm back from a teleop
            # mid-chunk, has it within a tick. The plan's stamp keeps each resend
            # the same schedule. New rows (a new chunk) start a new plan, stamped now.
            plans = [self._plan(i, per_spec[i], stamp_ns) for i in range(len(per_spec))]

            # Phase 1: encode everything. A raise here leaves nothing published.
            try:
                messages = [
                    encode_value(per_spec[i], spec, stamp_ns if plans[i] is None else self._plan_stamp(plans[i], spec))
                    for i, (spec, _) in enumerate(self._act_publishers)
                ]
            except NonFiniteActionError as e:
                self._node.get_logger().error(f"Dropping action frame: {e}", throttle_duration_sec=1.0)
                return action_frame

            # Phase 2: publish. Inactive publishers are skipped explicitly because
            # their publish() is a silent no-op. That keeps the hold cache and the
            # watchdog arm reflecting only commands that actually reached the wire.
            published = False
            for i, (_, pub) in enumerate(self._act_publishers):
                if not pub.is_activated:
                    continue
                value = per_spec[i]
                pub.publish(messages[i])
                self._sent_rows[i] = plans[i]
                self._last_sent[i] = value if value.ndim == 1 else value[0]  # hold the one playing now
                published = True

            if published:
                self._last_action_ns = stamp_ns
            return action_frame

    # -------------------- Private --------------------

    def _plan(self, i: int, value: np.ndarray, stamp_ns: int) -> tuple[np.ndarray, int, int] | None:
        """The plan trajectory channel ``i`` sends ``value`` under: the last one, a tick on, if ``value`` continues it.

        Otherwise a new plan of ``value``, stamped ``stamp_ns``. None when the
        channel takes one action or ``value`` is one.
        """
        if value.ndim != 2 or not self._takes_rows[i]:
            return None
        if self._sent_rows[i] is not None:
            sent, playing, anchor_ns = self._sent_rows[i]
            rest = sent[playing + 1 :]
            if len(rest) >= len(value) and np.array_equal(value, rest[: len(value)]):
                return sent, playing + 1, anchor_ns
        return value, 0, stamp_ns

    @staticmethod
    def _plan_stamp(plan: tuple[np.ndarray, int, int], spec: ActionStreamSpec) -> int:
        """The stamp that keeps the plan's schedule: its first stamp plus the ticks played since."""
        _, playing, anchor_ns = plan
        return tick_ns(anchor_ns, playing, spec.fps)

    def _should_use_watchdog(self) -> bool:
        """True unless there is nothing to guard: no action specs, or all ``safety: none``."""
        if not self._action_specs:
            return False
        return not all(spec.source.channel.safety == SafetyBehavior.NONE for spec in self._action_specs)

    def _on_watchdog(self) -> None:
        """Send a safety action if the action stream has stalled.

        Runs on the executor thread. No-op unless the host node is active and at
        least one frame has armed the watchdog since the last stall or reset.
        """
        if lifecycle_state_label(self._node) != "active":
            return
        with self._command_lock:
            if self._last_action_ns is None:
                return

            now_ns = self._node.get_clock().now().nanoseconds

            # A last_action timestamp in the future means the sim clock jumped
            # backwards (bag loop or reset). Disarm rather than misjudge the gap.
            if self._last_action_ns > now_ns:
                self._node.get_logger().warning("Clock reset detected (last_action in future), resetting watchdog")
                self._last_action_ns = None
                return

            # Timeout is derived from contract fps because the compared timestamps
            # are ROS clock (sim) time, the same base as _last_action_ns.
            timeout_ns = int(WATCHDOG_PERIODS * 1e9 / self._fps)

            if now_ns - self._last_action_ns > timeout_ns:
                self._node.get_logger().warning("Action timeout, sending safety action")
                self.send_safety_action()  # disarms until the next published frame

    def _on_observation(self, msg, spec: ObservationStreamSpec, buffer: StreamBuffer, index: int) -> None:
        """Push one incoming message into its buffer via the shared ingest policy."""
        self._ingest.ingest(msg, spec, buffer, index, receive_ns=self._node.get_clock().now().nanoseconds)

    def _log_stream_state(self, index: int, spec: ObservationStreamSpec, is_missing: bool) -> None:
        """Log edge-triggered, only when a stream goes missing or recovers."""
        was_missing = index in self._missing_streams
        if is_missing and not was_missing:
            self._node.get_logger().warning(f"Stream '{spec.key}' ({spec.source.channel.topic}) missing")
            self._missing_streams.add(index)
        elif not is_missing and was_missing:
            self._node.get_logger().info(f"Stream '{spec.key}' ({spec.source.channel.topic}) recovered")
            self._missing_streams.discard(index)
