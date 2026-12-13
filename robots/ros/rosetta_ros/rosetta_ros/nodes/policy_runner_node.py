#!/usr/bin/env python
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
PolicyRunnerNode: framework-agnostic ROS2 action server for policy inference.

The node owns the contract, the :class:`TopicBridge` (observation/action ROS2
plumbing), and the ``run_policy`` action lifecycle. The actual policy execution
is delegated to a :class:`~rosetta.policies.protocols.PolicyRunner` resolved by
name from the ``runner`` parameter. The default, ``chunk``, is core's
:class:`~rosetta.policies.chunk_runner.ChunkPolicyRunner`, which plays action chunks from
whichever model ``inference_node`` serves, so the robot side needs no
policy framework installed. The node imports none.

Lifecycle transitions come from :class:`RosettaLifecycleNode`; this class
fills in its hooks and the action callbacks.

The action is served under the relative name ``run_policy``. The launch-file
namespace sets the fully qualified name. The default launch gives
``/run_policy``. A launch that runs a policy and a reward classifier side by
side puts each in its own namespace, e.g. ``/robot_policy/run_policy`` and
``/reward_classifier/run_policy``.

Usage:
    ros2 launch rosetta_ros policy_runner_launch.py

    ros2 action send_goal /run_policy \
        rosetta_interfaces/action/RunPolicy "{task: 'pick up cube'}" --feedback
"""

from __future__ import annotations

import sys
import threading
import traceback

from action_msgs.srv import CancelGoal
from diagnostic_msgs.msg import KeyValue
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionServer
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from rosetta.contract.schema import load_contract
from rosetta.contract.sidecar import CONTRACT_SIDECAR_FILENAME, checkpoint_contract
from rosetta.contract.specs import (
    iter_action_specs,
    iter_observation_specs,
    iter_reward_as_action_specs,
)
from rosetta.policies.protocols import AnswersQueries, PolicyRunner, RunnerResult
from rosetta.policies.registry import load_policy_runner
from rosetta_interfaces.action import RunPolicy
from rosetta_interfaces.msg import PolicyAnswer, PolicyQuery, RunPolicyResult, RunPolicyStatus
from rosetta_interfaces.srv import StartPolicy
from rosetta_ros.goals import (
    RESULT_QOS,
    STATUS_QOS,
    TERMINATION_COMPLETED,
    TERMINATION_ERROR,
    copy_fields,
    finish_goal,
)
from rosetta_ros.lifecycle import positive_rate_descriptor, spin_lifecycle_node
from rosetta_ros.rosetta_lifecycle_node import RosettaLifecycleNode
from rosetta_ros.runner_host import RosRunnerHost
from rosetta_ros.topic_bridge import WATCHDOG_PERIODS, TopicBridge

QUERY_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
"""``~/query`` and ``~/answer``: reliable, so no question or answer is lost, and volatile,
so a question asked before this node started, or an answer to one, is never delivered late."""


class PolicyRunnerNode(RosettaLifecycleNode):
    """Framework-agnostic lifecycle action server for policy inference."""

    def __init__(self, **kwargs):
        """Declare the shared (framework-agnostic) parameters."""
        super().__init__("policy_runner", **kwargs)

        self.declare_parameter(
            "contract_path",
            "",
            ParameterDescriptor(
                description=f"Path to contract YAML file. Empty: the {CONTRACT_SIDECAR_FILENAME} in the "
                "pretrained_name_or_path directory",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "pretrained_name_or_path",
            "",
            ParameterDescriptor(
                description="Path or HF repo ID of the trained policy. With contract_path empty, the "
                "directory its rosetta_contract.yaml is read from. inference_node loads the model.",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "runner",
            "chunk",
            ParameterDescriptor(
                description="Policy runner, by its rosetta.policy_runners name. chunk (core's) plays action "
                "chunks from inference_node, whatever framework the model is; classifier publishes one "
                "reward per tick on the contract's rewards channels",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "buffer_backends",
            "",
            ParameterDescriptor(
                description="Comma-separated rosidl buffer backends subscriptions accept (e.g. 'cuda'), so "
                "a publisher's device memory is decoded and resized without leaving its device. Applies to streams "
                "whose decoder and operators handle device memory; configure logs each stream's choice. "
                "Empty = host memory only.",
                read_only=True,
            ),
        )
        self.declare_parameter(
            "feedback_rate_hz",
            2.0,
            positive_rate_descriptor("Rate for publishing action feedback"),
        )
        self.declare_parameter(
            "default_task",
            "",
            ParameterDescriptor(
                description="Task used when a goal or service call leaves task empty. "
                "Read at each run start. For a language-conditioned policy this should match the "
                "task its episodes were recorded with."
            ),
        )
        self.declare_parameter(
            "default_max_duration_s",
            0.0,
            ParameterDescriptor(
                description="Maximum policy run duration in seconds (0 or negative = run until stopped, no limit). "
                "Read at each run start, and used only when the goal does not set max_duration_s."
            ),
        )
        self.declare_parameter(
            "observation_timeout_s",
            5.0,
            ParameterDescriptor(
                description="Seconds an observation stream may go without a new message during a run before "
                "the run ends with termination_reason 'error'. Counted from the run start or the stream's last "
                "message, whichever is later, on the node clock. Latched streams are exempt. 0 or negative "
                "disables it. Read at each run start."
            ),
        )

        # State (resources created in setup)
        self._contract = None
        self._bridge: TopicBridge | None = None
        self._runner: PolicyRunner | None = None
        self._host: RosRunnerHost | None = None
        self._action_server: ActionServer | None = None
        self._cancel_client = None
        self._start_service = None
        self._cancel_service = None
        self._status_pub = None
        self._result_pub = None
        self._answer_pub = None
        self._query_sub = None
        self._observation_watchdog = None
        # Set at each run start; read by the observation watchdog on the executor thread.
        self._run_started_ns = 0
        self._observation_timeout_s = 0.0

        self.get_logger().info("Node created (unconfigured)")

    # -------------------- Lifecycle hooks --------------------

    def setup(self) -> None:
        """Load the contract, build the bridge, resolve the policy runner.

        Any failure raises. The base logs the traceback and routes through
        on_error, which tears down whatever this method partially built.
        """
        contract_path = self.get_parameter("contract_path").value
        pretrained = self.get_parameter("pretrained_name_or_path").value
        if not contract_path:
            # Before loading the runner, whose import can be heavy.
            found = checkpoint_contract(pretrained)
            if found is None:
                where = (
                    f": no {CONTRACT_SIDECAR_FILENAME} in pretrained_name_or_path={pretrained!r}" if pretrained else ""
                )
                raise ValueError(f"contract_path parameter required{where}")
            contract_path = str(found)
            self.get_logger().info(f"Using the contract found in the checkpoint: {contract_path}")

        runner_name = self.get_parameter("runner").value
        runner = load_policy_runner(runner_name)

        self._contract = load_contract(contract_path)

        obs_specs = list(iter_observation_specs(self._contract))
        # The runner says which contract section it publishes (see PolicyRunner).
        if getattr(runner, "output", "actions") == "rewards":
            act_specs = list(iter_reward_as_action_specs(self._contract))
        else:
            act_specs = list(iter_action_specs(self._contract))

        buffer_backends = [b.strip() for b in self.get_parameter("buffer_backends").value.split(",") if b.strip()]
        self._bridge = TopicBridge(
            obs_specs,
            act_specs,
            self._contract.fps,
            buffer_backends=buffer_backends,
            task_channels=[t.channel for t in self._contract.tasks],
        )
        self._bridge.setup(self)
        # The mirror of the bridge's action watchdog: same period, same clock.
        self._observation_watchdog = self.create_timer(
            WATCHDOG_PERIODS / self._contract.fps, self._on_observation_watchdog
        )

        # Assign self._runner before calling setup() on it: a setup() that
        # raises partway leaves a half-initialized runner that on_error's
        # teardown() must still reach in order to release it.
        self._runner = runner
        self._host = RosRunnerHost(self)
        self._runner.setup(self._host, self._contract)

        self._action_server = self.create_work_action_server(RunPolicy, "run_policy", self._execute)

        # Client to this server's own cancel service, so ~/cancel_policy can
        # perform a real cancel. Relative name, so it expands through the same
        # node-namespace rules as the action name above.
        self._cancel_client = self.create_client(
            CancelGoal,
            "run_policy/_action/cancel_goal",
        )

        # Service wrappers for callers that can call services but not actions
        # (Foxglove). Node-private (~/) names, matching the recorder's
        # convention.
        self._start_service = self.create_service(
            StartPolicy,
            "~/start_policy",
            self._on_start_service,
        )
        self._cancel_service = self.create_service(
            Trigger,
            "~/cancel_policy",
            self._on_cancel_service,
        )
        # Feedback and result for every run, including service starts.
        self._status_pub = self.create_publisher(RunPolicyStatus, "~/status", STATUS_QOS)
        self._result_pub = self.create_publisher(RunPolicyResult, "~/result", RESULT_QOS)
        # Questions for the model, answered on ~/answer. Topics, not a service:
        # the answer arrives on this node's one executor thread, which a
        # service callback waiting for it would block.
        self._answer_pub = self.create_publisher(PolicyAnswer, "~/answer", QUERY_QOS)
        self._query_sub = self.create_subscription(PolicyQuery, "~/query", self._on_query, QUERY_QOS)

        self.get_logger().info(f"Configured: contract={contract_path}, runner={runner_name}")

    def teardown(self) -> None:
        """Destroy everything setup() created. Tolerates partial state."""
        if self._action_server is not None:
            self._action_server.destroy()
            self._action_server = None
        if self._cancel_client is not None:
            self.destroy_client(self._cancel_client)
            self._cancel_client = None
        for attr in ("_start_service", "_cancel_service"):
            service = getattr(self, attr)
            if service is not None:
                self.destroy_service(service)
                setattr(self, attr, None)
        for attr in ("_status_pub", "_result_pub", "_answer_pub"):
            publisher = getattr(self, attr)
            if publisher is not None:
                self.destroy_publisher(publisher)
                setattr(self, attr, None)
        if self._query_sub is not None:
            self.destroy_subscription(self._query_sub)
            self._query_sub = None
        self._teardown_runner()
        if self._observation_watchdog is not None:
            self.destroy_timer(self._observation_watchdog)
            self._observation_watchdog = None
        if self._bridge is not None:
            self._bridge.teardown()
            self._bridge = None
        self._contract = None

    def unblock_stop(self) -> None:
        """Also call the runner's ``request_stop()`` after the stop event is set.

        The event is the cooperative signal every control loop polls;
        ``request_stop()`` unblocks a run stuck in I/O so it observes the event
        promptly. See :meth:`PolicyRunner.request_stop`. Safe to call with no
        goal active.
        """
        runner = self._runner
        if runner is not None:
            runner.request_stop()

    def send_safety_action(self) -> None:
        bridge = self._bridge
        if bridge is not None:
            bridge.send_safety_action()

    def _teardown_runner(self) -> None:
        # Null self._runner first so a second call is a clean no-op even when
        # teardown() raises. The exception then propagates to the base's
        # guarded transition handler. A framework resource that failed to
        # release is a real leak, so let it
        # surface instead of swallowing it here.
        runner, self._runner = self._runner, None
        host, self._host = self._host, None
        try:
            if runner is not None:
                runner.teardown()
        finally:
            # The runner is gone, so the links it reached its model through go too.
            if host is not None:
                host.close()

    # -------------------- Action callbacks --------------------
    # Goal/cancel callbacks come from the base: claim-or-reject, goal-id-routed cancel.

    def _on_start_service(self, request, response):
        """Start policy inference without the ROS2 action protocol.

        For Foxglove extensions and other clients that cannot route to the
        hidden _action/* services. The run happens on a background thread, so
        this returns immediately -- a service that blocked for the length of a
        policy run would hold an executor thread indefinitely.

        Returns:
            The response with accepted False and a reason when the slot is
            already claimed, else True with "Policy started".

        """
        return self.handle_start_service(response, self._run, (request.task or "",), what="policy run")

    def _on_query(self, msg: PolicyQuery) -> None:
        """Hand a question to the runner; its answer is published on ``~/answer`` when it comes."""
        runner = self._runner
        if not isinstance(runner, AnswersQueries):
            runner_name = self.get_parameter("runner").value
            self._publish_answer(msg.query_id, "", f"The {runner_name!r} runner answers no questions")
            return
        runner.ask(msg.query_id, msg.kind, msg.text, self._publish_answer)

    def _publish_answer(self, query_id: str, answer: str, error: str) -> None:
        self.publish_output(self._answer_pub, PolicyAnswer(query_id=query_id, answer=answer, error=error))

    def _on_cancel_service(self, _request, response: Trigger.Response) -> Trigger.Response:
        """Cancel the active policy run from a plain Trigger service call.

        Forwards to this server's own cancel service so the goal ends CANCELED,
        exactly as a `ros2 action` cancel would. See
        :meth:`RosettaLifecycleNode.cancel_current_work`.
        """
        return self.handle_cancel_service(response, self._cancel_client, what="policy run")

    def _execute(self, goal_handle) -> RunPolicy.Result:
        """Action-goal wrapper around the shared run loop."""
        return self._run(
            goal_handle.request.task or "",
            goal_handle,
            max_duration=goal_handle.request.max_duration_s,
        )

    def _run(self, task: str, goal_handle=None, max_duration: float = 0.0) -> RunPolicy.Result:
        """The one run loop, shared by both start paths.

        ``goal_handle=None`` marks a service start. That path skips action
        feedback (``~/status`` covers it) and the terminal goal transition; the
        run itself, the stop handling, and the reason mapping are identical.

        Args:
            task: Task the policy is conditioned on. Empty falls back to
                the ``default_task`` parameter.
            goal_handle: Action goal handle, or None for a service start.
            max_duration: Stop the run after this many seconds. 0 or negative
                falls back to the ``default_max_duration_s`` parameter.

        Returns:
            The populated RunPolicy.Result.

        """
        task = task or self.get_parameter("default_task").value

        result = RunPolicy.Result()
        source = "action" if goal_handle is not None else "service"
        self.get_logger().info(f"Starting ({source}): task={task!r} runner={self.get_parameter('runner').value}")

        with self.goal_work(goal_handle) as stop_event:
            self._observation_timeout_s = float(self.get_parameter("observation_timeout_s").value)
            self._run_started_ns = self.get_clock().now().nanoseconds
            # A run starts from fresh observations, an empty hold cache and a
            # disarmed action watchdog, as a ported episode starts after warmup.
            self._bridge.reset_state()
            feedback_stop = threading.Event()
            feedback_thread = threading.Thread(
                target=self._feedback_loop,
                args=(goal_handle, feedback_stop),
                daemon=True,
            )
            feedback_thread.start()

            # The run itself is one blocking call into the framework, so the
            # deadline is a signalled stop rather than a loop check: it names
            # the reason and, via unblock_stop, asks the runner to stop -- the
            # same path a cancel takes.
            if max_duration <= 0.0:
                max_duration = float(self.get_parameter("default_max_duration_s").value)
            self.arm_deadline(max_duration)

            try:
                run_result: RunnerResult = self._runner.run(self._bridge, task=task, stop_event=stop_event)
                if run_result.success:
                    # The runner ran clean. Whether that was a stop somebody
                    # asked for or the control loop finishing on its own is the
                    # node's to say -- the runner only knows it was told to
                    # stop, not by whom. Its message ("Stopped", "Completed")
                    # only restates that, so it does not travel; the detail the
                    # stop recorded (a silent stream) does.
                    result.termination_reason = self.stop_reason or TERMINATION_COMPLETED
                    result.message = self.stop_detail
                else:
                    result.termination_reason = TERMINATION_ERROR
                    result.message = run_result.message
            except Exception as e:
                self.get_logger().error(f"Policy run failed:\n{traceback.format_exc()}")
                result.termination_reason = TERMINATION_ERROR
                result.message = f"{type(e).__name__}: {e}"
            finally:
                # However the run ended, its last action is not left playing:
                # the robot gets each stream's safety command now, not when
                # the watchdog next notices the silence.
                self.send_safety_action()
                feedback_stop.set()
                feedback_thread.join(timeout=1.0)
                # The feedback's count, so a client can tell a run that drove
                # the robot from one that ended before the model answered.
                try:
                    result.published_actions = self._runner.feedback().published_actions
                except Exception:
                    self.get_logger().error(f"Reading the run's action count failed:\n{traceback.format_exc()}")

            self.publish_output(self._result_pub, copy_fields(result, RunPolicyResult()))
            if goal_handle is not None:
                finish_goal(goal_handle, result)
            self.get_logger().info(
                f"Finished ({result.termination_reason})" + (f": {result.message}" if result.message else "")
            )
            return result

    def _on_observation_watchdog(self) -> None:
        """End the run when an observation stream has gone silent for ``observation_timeout_s``.

        Runs on the executor thread at the action watchdog's period. A stream
        counts as silent from the run start or its last message, whichever is
        later, so a stream that was already quiet before the run gets the
        same grace as one that stops during it. The first silent stream
        names the reason; the action watchdog then secures the robot once
        the runner stops publishing.
        """
        timeout = self._observation_timeout_s
        if timeout <= 0.0 or self._bridge is None or not self.busy or self.stop_reason is not None:
            return
        now_ns = self.get_clock().now().nanoseconds
        started_ns = self._run_started_ns
        for (key, topic), received_ns in self._bridge.observation_receipts().items():
            age = (now_ns - max(received_ns or 0, started_ns)) / 1e9
            if age > timeout:
                self.signal_stop(
                    TERMINATION_ERROR,
                    f"Observation {key} ({topic}) has had no new data for {age:.1f} s; "
                    f"observation_timeout_s is {timeout:g} s",
                )
                return

    def _feedback_loop(self, goal_handle, stop_event: threading.Event) -> None:
        """Publish ``~/status`` at the configured rate, and action feedback when there is a goal."""
        interval = 1.0 / self.get_parameter("feedback_rate_hz").value
        while not stop_event.wait(interval):
            if goal_handle is not None and goal_handle.is_cancel_requested:
                break
            try:
                snap = self._runner.feedback()
                status = RunPolicyStatus(
                    queue_depth=snap.queue_depth,
                    published_actions=snap.published_actions,
                    inference_s=float(snap.inference_s),
                    language=[KeyValue(key=style, value=text) for style, text in snap.language.items()],
                )
                self.publish_output(self._status_pub, status)
                if goal_handle is not None:
                    goal_handle.publish_feedback(copy_fields(status, RunPolicy.Feedback()))
            except Exception:
                # A silent death of this daemon thread would end feedback
                # while the goal runs on. Log loudly, then stop publishing.
                self.get_logger().error(f"Feedback loop stopped:\n{traceback.format_exc()}")
                break


def main(args=None):
    """Run the policy runner node."""
    return spin_lifecycle_node(PolicyRunnerNode, args=args)


if __name__ == "__main__":
    sys.exit(main())
