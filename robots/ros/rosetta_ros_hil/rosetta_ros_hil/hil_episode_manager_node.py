#!/usr/bin/env python3
# Copyright 2026 Brian Blankenau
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

r"""
HILEpisodeManagerNode: Human-in-the-Loop episode orchestrator.

Runs one episode at a time behind the ManageHILEpisode action (or the
~/start_episode service, or a start_episode button):

- Starts the episode recorder, the robot policy and the reward classifier as
  child action goals, and stops them when the episode ends.
- Hands each runner output topic to the runner or the human (takeover, see
  :mod:`rosetta_ros_hil.forwarding`): actions by who has control, rewards by
  whether a human label holds.
- Turns teleop event buttons into edges: take over, start, label, end.
- Ends the episode on a timeout, a reward threshold, a label that ends it, a
  cancel, or a deactivate.

Usage:
    ros2 launch rosetta_ros_hil hil_launch.py

    ros2 action send_goal /manage_hil_episode \\
        rosetta_interfaces/action/ManageHILEpisode \\
        "{task: 'pick up cube', max_duration_s: 90.0}" --feedback
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Callable, NamedTuple

from action_msgs.srv import CancelGoal
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionClient, ActionServer
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import Int8
from std_srvs.srv import SetBool, Trigger

from rosetta.contract.schema import load_contract
from rosetta_interfaces.action import ManageHILEpisode, RecordEpisode, RunPolicy
from rosetta_interfaces.msg import ManageHILEpisodeResult, ManageHILEpisodeStatus
from rosetta_interfaces.srv import LabelEpisode, StartHILEpisode
from rosetta_ros.goals import (
    RESULT_QOS,
    STATUS_QOS,
    TERMINATION_ERROR,
    TERMINATION_STOPPED,
    cancel_goal,
    copy_fields,
    finish_goal,
    send_goal,
)
from rosetta_ros.lifecycle import positive_rate_descriptor, spin_lifecycle_node, wait_until
from rosetta_ros.live import read_events
from rosetta_ros.rosetta_lifecycle_node import RosettaLifecycleNode
from rosetta_ros.topics import qos_profile_from_dict
from rosetta_ros_hil.forwarding import OutputForwarder
from rosetta_ros_hil.hil_episode import (
    HIL_EVENT_NAMES,
    OUTCOME_FAILURE,
    OUTCOME_SUCCESS,
    OUTCOME_UNLABELED,
    Control,
    EdgeDetector,
    EpisodeState,
    ignored_events,
    resolve_outcome,
    termination_reason,
)

#: hil_intervention keeps its last value for late subscribers.
INTERVENTION_QOS = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)

RECORDER = "Episode recorder"

RECORD_PAST_END_FRAMES = 2
"""Frames the recording runs on after an episode ends, so a tick follows what ended it."""

RECORD_PAST_END_MAX_SEC = 1.0
"""Wall-time bound on that wait, for a paused simulator whose clock stands still."""


class _Child(NamedTuple):
    """One child goal of an episode."""

    name: str
    client: Any
    goal: Any
    required: bool  # the episode fails without it
    feedback: Callable | None = None


class HILEpisodeManagerNode(RosettaLifecycleNode):
    """Lifecycle node that runs one HIL episode at a time behind ManageHILEpisode."""

    def __init__(self, **kwargs):
        super().__init__("hil_episode_manager", **kwargs)

        self.declare_parameter(
            "contract_path",
            "",
            ParameterDescriptor(description="Path to HIL contract YAML file", read_only=True),
        )
        self.declare_parameter(
            "enable_reward_classifier",
            False,
            ParameterDescriptor(
                description="Enable reward classifier policy (requires separate contract + model)",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "enable_recording",
            True,
            ParameterDescriptor(
                description="Start the episode recorder for each episode. Everything else "
                "(policy, mux, teleop events, reward labeling, intervention) runs "
                "identically when false -- nothing is written to a bag.",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "manage_policy_lifecycle",
            True,
            ParameterDescriptor(
                description="Send a RunPolicy goal to policy_runner_node at episode start and "
                "cancel it at episode end. When false, hil_episode_manager never sends or cancels a "
                "policy goal at all -- it assumes a policy is already running, started some "
                "other way, and just mux/records/labels around it.",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "default_task",
            "",
            ParameterDescriptor(
                description="Task used when a goal, service call, or the start_episode "
                "teleop event leaves task empty -- a button press carries no text input. "
                "Read at each episode start."
            ),
        )
        self.declare_parameter(
            "policy_action_name",
            "/robot_policy/run_policy",
            ParameterDescriptor(description="Action name for robot policy client", read_only=True),
        )
        self.declare_parameter(
            "reward_classifier_action_name",
            "/reward_classifier/run_policy",
            ParameterDescriptor(description="Action name for reward classifier client", read_only=True),
        )
        self.declare_parameter(
            "recorder_action_name",
            "/record_episode",
            ParameterDescriptor(description="Action name for episode recorder client", read_only=True),
        )
        self.declare_parameter(
            "policy_remap_prefix",
            "/hil/policy",
            ParameterDescriptor(description="Topic prefix for remapped policy output", read_only=True),
        )
        self.declare_parameter(
            "reward_remap_prefix",
            "/hil/reward",
            ParameterDescriptor(description="Topic prefix for remapped reward classifier output", read_only=True),
        )
        self.declare_parameter(
            "human_reward_positive",
            1.0,
            ParameterDescriptor(description="Reward value for human positive override"),
        )
        self.declare_parameter(
            "human_reward_negative",
            -1.0,
            ParameterDescriptor(
                description="Reward value for human negative override -- a distinct "
                "sentinel, not 0.0, so an explicit failure is distinguishable in the "
                "recorded reward stream from an episode nobody labeled."
            ),
        )
        self.declare_parameter(
            "feedback_rate_hz",
            30.0,
            positive_rate_descriptor("Rate for publishing ManageHILEpisode feedback"),
        )
        self.declare_parameter(
            "default_max_duration_s",
            0.0,
            ParameterDescriptor(
                description="Default max episode duration in seconds, used when the "
                "request does not specify max_duration_s "
                "(0 or negative = run until stopped, no limit)"
            ),
        )

        # One episode at a time is enforced by the base work gate, claimed in
        # on_goal, _on_start_episode and _start_episode_from_button.
        self._contract = None
        self._episode = EpisodeState()
        self._edges = EdgeDetector()
        self._warned_events: set[str] = set()  # events whose selector failed, warned about once each
        self._forwarder: OutputForwarder | None = None
        # Live recorder message count, fed by _on_recorder_feedback.
        self._recorder_messages_written = 0

        self._policy_client: ActionClient | None = None
        self._reward_client: ActionClient | None = None
        self._recorder_client: ActionClient | None = None
        self._action_server: ActionServer | None = None
        self._cancel_client = None
        self._events_sub = None
        self._intervention_pub = None
        self._status_pub = None
        self._result_pub = None
        self._episode_services: list = []

        self.get_logger().info("Node created (unconfigured)")

    # -------------------- Lifecycle --------------------

    def setup(self) -> None:
        """Load the contract, then create the clients, the forwarder, the interface and the action server.

        Every failure raises: the base logs the traceback and routes through
        on_error, which tears down whatever was partially built here.
        """
        contract_path = self.get_parameter("contract_path").value
        if not contract_path:
            raise ValueError("contract_path parameter required")
        self._contract = load_contract(contract_path)
        enable_reward = self.get_parameter("enable_reward_classifier").value

        self._policy_client = ActionClient(self, RunPolicy, self.get_parameter("policy_action_name").value)
        self._recorder_client = ActionClient(self, RecordEpisode, self.get_parameter("recorder_action_name").value)
        if enable_reward:
            self._reward_client = ActionClient(
                self, RunPolicy, self.get_parameter("reward_classifier_action_name").value
            )

        self._forwarder = OutputForwarder(
            self,
            self._contract,
            self.get_parameter("policy_remap_prefix").value,
            lambda: self._episode.control,
            reward_prefix=self.get_parameter("reward_remap_prefix").value if enable_reward else None,
            accept_reward=self._episode.accept_classifier_reward,
        )

        events = self._contract.teleop.events if self._contract.teleop else None
        if events:
            self._events_sub = self.create_subscription(
                get_message(events.channel.type),
                events.channel.topic,
                lambda msg: self._on_teleop_events(msg, events),
                qos_profile_from_dict(events.channel.qos),
            )
            self.get_logger().info(f"Teleop events: {events.channel.topic}")
            ignored = ignored_events(events.select)
            if ignored:
                self.get_logger().warning(f"Teleop events this manager doesn't act on, ignored: {ignored}")

        # A leader arm that torque-tracks the command topic (so101_ros2_node's
        # hil_teacher mode) subscribes to this, so this node needs no
        # arm-specific service call. Latched, so a subscriber that starts
        # between episodes (a leader arm, a dashboard) learns who has control
        # without waiting for a change.
        # Absolute, as the contract that records it names it (contracts/so_101_hil.yaml).
        self._intervention_pub = self.create_publisher(Int8, "/hil_intervention", INTERVENTION_QOS)
        self._publish_control()
        # Feedback and result for every episode, including service and button
        # starts, which have no action client to send them to.
        self._status_pub = self.create_publisher(ManageHILEpisodeStatus, "~/status", STATUS_QOS)
        self._result_pub = self.create_publisher(ManageHILEpisodeResult, "~/result", RESULT_QOS)

        # Services for callers that cannot use actions. Node-private (~/)
        # names, matching the episode recorder.
        self._episode_services = [
            self.create_service(StartHILEpisode, "~/start_episode", self._on_start_episode),
            self.create_service(LabelEpisode, "~/label_episode", self._on_label_episode),
            self.create_service(Trigger, "~/cancel_episode", self._on_cancel_episode),
            self.create_service(SetBool, "~/set_intervention", self._on_set_intervention),
        ]

        self._action_server = self.create_work_action_server(ManageHILEpisode, "manage_hil_episode", self._execute)
        # Client to this server's own cancel service, so ~/cancel_episode can
        # perform a real cancel. Relative name, so it expands through the same
        # node-namespace rules as the action name above.
        self._cancel_client = self.create_client(CancelGoal, "manage_hil_episode/_action/cancel_goal")

        self.get_logger().info(
            f"Configured: robot_type={self._contract.robot_type}, "
            f"reward_classifier={'enabled' if enable_reward else 'disabled'}, "
            f"actions={len(self._contract.actions)}, "
            f"teleop={'yes' if self._contract.teleop else 'no'}"
        )

    def teardown(self) -> None:
        """Destroy everything setup() created. Tolerates partial state."""
        self._warned_events.clear()  # a reconfigure may load a fixed contract
        if self._forwarder is not None:
            self._forwarder.destroy()
            self._forwarder = None
        if self._events_sub is not None:
            self.destroy_subscription(self._events_sub)
            self._events_sub = None
        for attr in ("_policy_client", "_reward_client", "_recorder_client", "_action_server"):
            entity = getattr(self, attr)
            if entity is not None:
                entity.destroy()
                setattr(self, attr, None)
        for attr in ("_intervention_pub", "_status_pub", "_result_pub"):
            publisher = getattr(self, attr)
            if publisher is not None:
                self.destroy_publisher(publisher)
                setattr(self, attr, None)
        if self._cancel_client is not None:
            self.destroy_client(self._cancel_client)
            self._cancel_client = None
        for service in self._episode_services:
            self.destroy_service(service)
        self._episode_services = []
        self._contract = None

    # -------------------- The acts: control, label, start --------------------

    def _set_control(self, control: Control) -> None:
        """Hand the action topics to ``control`` and announce it on ``hil_intervention``."""
        self._episode.set_control(control)
        self._publish_control()

    def _publish_control(self) -> None:
        """Publish who has control: 0 policy, 1 human."""
        self.publish_output(self._intervention_pub, Int8(data=0 if self._episode.control == Control.POLICY else 1))

    def _label(self, outcome: str, end: bool) -> tuple[bool, str]:
        """Latch the human's verdict on the running episode, and with ``end`` end it.

        The label and the reward are one act with two representations: the
        numeric value goes into the recorded reward stream for training, and the
        outcome into the result, so a caller can ask "was that take good?"
        without knowing what ``human_reward_positive``/``negative`` are set to.
        ``unlabeled`` retracts the verdict, and classifier rewards flow again.
        An end is a labelled, deliberate end, not a cancel: the goal succeeds
        with ``termination_reason`` ``stopped``.

        Returns:
            Whether it was done, and the message for the caller or the log.

        """
        if not self.busy:
            return False, "No active episode"
        if outcome == OUTCOME_UNLABELED:
            self._episode.clear_label()
            self._forwarder.publish_reward(0.0)  # the recording stops carrying the human's reward
            message = "Label cleared"
        elif outcome in (OUTCOME_SUCCESS, OUTCOME_FAILURE):
            success = outcome == OUTCOME_SUCCESS
            reward = self.get_parameter("human_reward_positive" if success else "human_reward_negative").value
            self._episode.label(success, reward)
            self._forwarder.publish_reward(reward)
            message = f"Labeled {outcome} (reward {reward})"
        else:
            return False, f"Unknown outcome {outcome!r}: expected success, failure or unlabeled"
        if end:
            self.signal_stop(TERMINATION_STOPPED)
            message += ", episode ending"
        self.get_logger().info(message)
        return True, message

    def _start_episode_from_button(self) -> None:
        """Start an episode from the start_episode button.

        Same claim and thread as the ~/start_episode service. With no caller
        to answer, a failed claim only logs.
        """
        reason = self.try_claim_work()
        if reason is not None:
            self.get_logger().warning(f"Episode button ignored: {reason}")
            return
        # Empty task: _run_episode falls back to default_task.
        threading.Thread(target=self._run_episode_detached, args=("", 0.0, 0.0), daemon=True).start()
        self.get_logger().info("Episode started via button")

    # -------------------- Teleop events --------------------

    def _on_teleop_events(self, msg, events_spec) -> None:
        """Act on press and release edges of the teleop event buttons.

        Events, as named in the contract's ``select``:
          is_intervention    teleop has control while held
          start_episode      start an episode with default_task; ignored if
                             one is running
          success / failure  label the episode without ending it; the label
                             holds until the other button, an unlabeled
                             ~/label_episode, or the next episode
          end_success        end the episode, outcome success
          end_failure        end the episode, outcome failure

        The four label events are ignored when no episode is running, and
        names outside HIL_EVENT_NAMES always are.

        Edge-triggered because each message reports every button's level, and
        acting on levels would let unpressed buttons undo pressed ones.
        """
        select = {name: path for name, path in events_spec.select.items() if name in HIL_EVENT_NAMES}
        errors: dict[str, Exception] = {}
        levels = read_events({}, msg, select, errors=errors)
        # A selector that fails is a contract error and fails on every message; say so once.
        for name in sorted(errors.keys() - self._warned_events):
            self._warned_events.add(name)
            self.get_logger().warning(
                f"Teleop event '{name}': selector '{select[name]}' did not resolve: {errors[name]} (not repeated)"
            )
        for name, pressed in self._edges.update(levels):
            if pressed:
                self._on_event_press(name)
            elif name == "is_intervention":
                self._set_control(Control.POLICY)
                self.get_logger().info("Control: human -> policy (intervention released)")

    def _on_event_press(self, name: str) -> None:
        if name == "is_intervention":
            self._set_control(Control.TELEOP)
            self.get_logger().info("Control: policy -> human (intervention)")
        elif name == "start_episode":
            self._start_episode_from_button()
        else:
            outcome = OUTCOME_SUCCESS if name in ("success", "end_success") else OUTCOME_FAILURE
            done, message = self._label(outcome, end=name.startswith("end_"))
            if not done:
                self.get_logger().info(f"{name} ignored: {message}")

    # -------------------- Interface --------------------

    # on_goal and on_cancel come from the base.

    def _execute(self, goal_handle) -> ManageHILEpisode.Result:
        """Execute a full HIL episode via the action interface."""
        request = goal_handle.request
        with self.goal_work(goal_handle) as stop_event:
            episode = self._run_episode(
                request.task or "",
                request.max_duration_s,
                request.success_reward_threshold,
                stop_event,
                goal_handle=goal_handle,
            )
            result = copy_fields(episode, ManageHILEpisode.Result())
            # finish_goal re-checks is_cancel_requested, so a cancel that
            # arrives after the feedback loop exits still ends CANCELED, not
            # SUCCEEDED (rcl allows succeed() from CANCELING).
            finish_goal(goal_handle, result)
            return result

    def _on_start_episode(
        self, request: StartHILEpisode.Request, response: StartHILEpisode.Response
    ) -> StartHILEpisode.Response:
        """Service: start an episode on a background thread and return immediately.

        End it with ~/label_episode or ~/cancel_episode. The result goes to
        ~/result and the node log.
        """
        # The base claims the slot before returning, so a concurrent start
        # (service or action goal) is rejected; the episode thread releases it.
        return self.handle_start_service(
            response,
            self._run_episode_detached,
            (request.task or "", request.max_duration_s, request.success_reward_threshold),
            what="episode",
        )

    def _run_episode_detached(self, task: str, max_duration: float, reward_threshold: float) -> None:
        """Thread target for the service/button path: run under the work guard."""
        # No goal handle: stop comes from ~/label_episode, ~/cancel_episode, an
        # end_* button, or deactivate.
        with self.goal_work(None) as stop_event:
            self._run_episode(task, max_duration, reward_threshold, stop_event)

    def _on_label_episode(
        self, request: LabelEpisode.Request, response: LabelEpisode.Response
    ) -> LabelEpisode.Response:
        """Service: label the running episode, and with ``end_episode`` end it (see :meth:`_label`)."""
        response.accepted, response.message = self._label(request.outcome, request.end_episode)
        return response

    def _on_cancel_episode(self, _request, response: Trigger.Response) -> Trigger.Response:
        """Service: abandon the active episode.

        Ends an action goal CANCELED, as a `ros2 action` cancel would (see
        :meth:`RosettaLifecycleNode.cancel_current_work`). ``outcome`` keeps
        whatever label was latched.
        """
        return self.handle_cancel_service(response, self._cancel_client, what="episode")

    def _on_set_intervention(self, request: SetBool.Request, response: SetBool.Response) -> SetBool.Response:
        """Service: hand control to teleop (True) or the policy (False).

        Works between episodes too, so a person can drive the robot to a start
        pose. An episode starts with the policy in control unless the
        is_intervention button is still held.
        """
        self._set_control(Control.TELEOP if request.data else Control.POLICY)
        response.success = True
        response.message = f"Control source: {'teleop' if request.data else 'policy'}"
        self.get_logger().info(response.message)
        return response

    # -------------------- The episode --------------------

    def _children(self, task: str) -> list[_Child]:
        """The child goals this episode starts, in start order. The recorder goes first and stops last."""
        children = []
        if self.get_parameter("enable_recording").value:
            goal = RecordEpisode.Goal(task=task)
            children.append(
                _Child(RECORDER, self._recorder_client, goal, required=True, feedback=self._on_recorder_feedback)
            )
        else:
            self.get_logger().info("Recording disabled (enable_recording=false) -- nothing will be saved")
        if self.get_parameter("manage_policy_lifecycle").value:
            children.append(_Child("Robot policy", self._policy_client, RunPolicy.Goal(task=task), required=True))
        else:
            self.get_logger().info(
                "manage_policy_lifecycle=false -- assuming a policy is already running "
                "externally; not sending or canceling a policy goal"
            )
        if self.get_parameter("enable_reward_classifier").value:
            children.append(_Child("Reward classifier", self._reward_client, RunPolicy.Goal(task=task), required=False))
        return children

    def _run_episode(
        self,
        task: str,
        max_duration: float,
        reward_threshold: float,
        stop_event: threading.Event,
        goal_handle=None,
    ) -> ManageHILEpisodeResult:
        """
        Run one episode; shared by the action, service, and button paths.

        ``stop_event`` comes from the ``goal_work`` block that owns the claim.
        ``goal_handle`` is the ManageHILEpisode goal on the action path (it
        enables feedback) and None otherwise.

        Returns:
            The result, also published on ~/result, including
            ``termination_reason`` (how the episode ended) and ``outcome``
            (whether the robot did the task).

        """
        # Resolved here so every entry point falls back the same way.
        task = task or self.get_parameter("default_task").value
        if max_duration <= 0.0:
            max_duration = self.get_parameter("default_max_duration_s").value
        self.get_logger().info(
            f"Starting episode: task={task!r}, max_duration={max_duration}s, reward_threshold={reward_threshold}"
        )

        # A human still holding intervention keeps control: the held button
        # is not a new press, so no edge would hand it back.
        self._episode.reset(Control.TELEOP if self._edges.is_pressed("is_intervention") else Control.POLICY)
        self._publish_control()
        self._recorder_messages_written = 0

        # Every early return below is a failure to start, so default to error.
        result = ManageHILEpisodeResult(termination_reason=TERMINATION_ERROR, outcome=OUTCOME_UNLABELED)
        started: list[tuple[str, Any]] = []
        try:
            for child in self._children(task):
                if stop_event.is_set():
                    break
                handle = self._send_child_goal(child.client, child.goal, child.name, feedback_callback=child.feedback)
                if handle is not None:
                    started.append((child.name, handle))
                elif child.required:
                    result.message = f"Failed to start {child.name.lower()}"
                    return result
                else:
                    self.get_logger().warning(f"Failed to start {child.name.lower()}, continuing without it")
            if stop_event.is_set():
                # A deactivate holds the one executor thread, so a child's
                # send_goal can return after it already secured the robot.
                # Nothing more starts, and the episode doesn't run.
                result.termination_reason = self.stop_reason or TERMINATION_STOPPED
                result.message = "Stopped while the episode was starting"
                return result

            reason = self._feedback_loop(goal_handle, max_duration, reward_threshold, stop_event)
            self.get_logger().info(f"Episode ending: {reason}")
            recorded = self._stop_children(started)

            _, result.final_reward, outcome = self._episode.snapshot()
            result.termination_reason = reason
            result.outcome = resolve_outcome(outcome, reason)
            # termination_reason and outcome say what happened. message carries
            # the recorder's own, such as policy topics that recorded nothing.
            if recorded is not None:
                result.bag_path = recorded.bag_path
                result.messages_written = recorded.messages_written
                if recorded.message:
                    # Prefixed: it is the recording's detail, next to HIL's own termination_reason.
                    result.message = f"recorder: {recorded.message}"
        except Exception as e:
            self.get_logger().error(f"Episode error: {e}")
            result.termination_reason = TERMINATION_ERROR
            result.message = str(e)
        finally:
            # On every exit, the children still running are canceled (no-op
            # when _stop_children already took them), and ~/result hears.
            self._stop_children(started)
            self.publish_output(self._result_pub, result)

        self.get_logger().info(
            f"Episode finished ({result.termination_reason}, outcome {result.outcome}): {result.message} "
            f"bag={result.bag_path!r} reward={result.final_reward} msgs={result.messages_written}"
        )
        return result

    def _feedback_loop(
        self,
        goal_handle,
        max_duration: float,
        reward_threshold: float,
        stop_event: threading.Event,
    ) -> str:
        """
        Run the episode feedback loop until a termination condition is met.

        ``stop_event`` is set by an action cancel (including one forwarded by
        ~/cancel_episode), a label that ends the episode, or deactivate.
        Waiting on it instead of sleeping makes a stop take effect at once
        rather than up to one interval late.

        Returns:
            Termination reason string.

        """
        interval = 1.0 / self.get_parameter("feedback_rate_hz").value
        # monotonic: an NTP step must not stretch or cut the episode timeout.
        start = time.monotonic()

        while not stop_event.wait(interval):
            elapsed = time.monotonic() - start
            source, reward, outcome = self._episode.snapshot()
            reason = termination_reason(elapsed, max_duration, reward, reward_threshold)
            if reason is not None:
                return reason

            # Also at the feedback rate during an episode, so a recorded
            # intervention stream has samples throughout.
            self._publish_control()

            # outcome is the label so far. A reward-threshold end promotes an
            # unlabeled episode to success only after the loop returns, so that
            # never shows here.
            status = ManageHILEpisodeStatus(
                elapsed_s=elapsed,
                current_reward=reward,
                control_source=source,
                outcome=outcome,
                messages_written=self._recorder_messages_written,
            )
            self.publish_output(self._status_pub, status)
            if goal_handle is not None:
                goal_handle.publish_feedback(copy_fields(status, ManageHILEpisode.Feedback()))

        # Whoever set the stop event recorded why in stop_reason.
        return self.stop_reason or TERMINATION_STOPPED

    def _stop_children(self, started: list[tuple[str, Any]]):
        """Cancel the started children, last started first, and return the recorder's result.

        The recorder stops last, so it records the policy to the end, and
        :data:`RECORD_PAST_END_FRAMES` frames later, so the bag has a tick
        after the label or reward that ended the episode. Its
        ``termination_reason`` is always ``canceled``, whatever ended the
        episode; the real reason is on the ManageHILEpisode result. Empties
        ``started``, so a second call does nothing.
        """
        recorded = None
        while started:
            name, handle = started.pop()
            if name == RECORDER:
                self._record_past_end()
            result = self._cancel_child(handle, name)
            if name == RECORDER and result is not None:
                recorded = result
                self.get_logger().info(f"Recorder stopped: {result.messages_written} messages -> {result.bag_path}")
        return recorded

    def _record_past_end(self) -> None:
        """Let the recording run :data:`RECORD_PAST_END_FRAMES` frames on the node's clock (sim time included).

        The porter's frames stop at the last tick before the bag ends, so a
        label or reward that ends the episode lands in a frame only if a tick
        follows it. Skipped once a deactivate starts, like the wait in
        :meth:`_cancel_child`.
        """
        if not self.accepting_work:
            return
        clock = self.get_clock()
        end = clock.now() + Duration(seconds=RECORD_PAST_END_FRAMES / self._contract.fps)
        wait_until(lambda: clock.now() >= end or not self.accepting_work, RECORD_PAST_END_MAX_SEC, poll=0.005)

    def _send_child_goal(self, client, goal, name: str, *, feedback_callback=None):
        """Send a goal to a child action server; return the handle or None."""
        return send_goal(client, goal, name=name, logger=self.get_logger(), feedback_callback=feedback_callback)

    def _cancel_child(self, goal_handle, name: str):
        """Best-effort cancel of a child goal, returning its result when it waits for one.

        It waits so the child's goal slot is free (and the recorder's bag
        finalized) before the next episode, which usually follows at once.
        Except on deactivation: the transition holds the executor that would
        complete the wait, and no episode can start until the node is
        active again. So it doesn't wait once acceptance has closed, and a wait
        already under way ends as soon as a deactivate starts. The cancel is
        still sent.
        """

        def deactivating() -> bool:
            return not self.accepting_work

        return cancel_goal(
            goal_handle, name=name, logger=self.get_logger(), wait_result=not deactivating(), abandon=deactivating
        )

    def _on_recorder_feedback(self, fb) -> None:
        """Track the recorder's live message count for ManageHILEpisode feedback."""
        # Single int write: GIL-atomic, no lock needed.
        self._recorder_messages_written = fb.feedback.messages_written


def main(args=None):
    """Run the human-in-the-loop manager node."""
    return spin_lifecycle_node(HILEpisodeManagerNode, args=args)


if __name__ == "__main__":
    sys.exit(main())
