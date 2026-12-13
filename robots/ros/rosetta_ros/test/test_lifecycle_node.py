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

"""RosettaLifecycleNode/BridgeLifecycleNode: transition discipline and safety ordering.

The deactivate test pins the one line whose order is load-bearing:
send_safety_action() runs BEFORE super().on_deactivate() disables the
lifecycle publishers. Swapped, the safety publish becomes a silent no-op and
nothing else fails.

The error-path tests pin on_configure's fail-loud contract (rclpy swallows
callback exceptions with no log, so the callback must catch, log, and return
ERROR itself) and on_error's honesty: recovery to unconfigured only when
teardown actually cleaned up; FAILURE (finalized) when it could not.

The base-level tests pin the work gate: shutdown-from-active stops work and
secures BEFORE teardown, cleanup refuses while work runs, and a claim always
leaves behind a stop event that _stop_and_secure() sets.

The stop-reason tests pin the other half of that gate: every stop signal names
itself, the name has exactly the same lifetime as the stop event, and the first
writer wins. Work loops report the recorded reason instead of re-deriving the
cause, which is what stopped a deactivate from being reported as a human stop.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from bridge_helpers import FakeLogger, spin_until
from node_helpers import FakeGoalHandle, claim
from rclpy.action import CancelResponse, GoalResponse
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from rosetta.contract.schema import Align, Channel, SafetyBehavior, Source
from rosetta.contract.specs import ActionStreamSpec
from rosetta_ros import rosetta_lifecycle_node as rln
from rosetta_ros.goals import (
    TERMINATION_CANCELED,
    TERMINATION_ERROR,
    TERMINATION_NODE_DEACTIVATED,
    TERMINATION_TIMEOUT,
)
from rosetta_ros.lifecycle import lifecycle_state_label
from rosetta_ros.rosetta_lifecycle_node import BridgeLifecycleNode, RosettaLifecycleNode


def _act_spec(topic: str, names: list[str], safety: SafetyBehavior) -> ActionStreamSpec:
    return ActionStreamSpec(
        key="action",
        names=list(names),
        fps=1,
        source=Source(
            channel=Channel(topic=topic, type="sensor_msgs/msg/JointState", safety=safety),
            align=Align("hold", "receive"),
        ),
        dtype="float64",
    )


@pytest.fixture
def node():
    # fps=1 keeps the watchdog period at 2s, far beyond the test's runtime,
    # so any safety frame observed here can only come from on_deactivate.
    n = BridgeLifecycleNode(
        "lifecycle_node_under_test",
        observation_specs=[],
        action_specs=[_act_spec("/lifecycle_cmd", ["position.j1", "position.j2"], SafetyBehavior.ZEROS)],
        fps=1,
    )
    yield n
    n.destroy_node()


def test_deactivate_publishes_safety_action(rclpy_ctx, node):
    sub_node = rclpy.create_node("lifecycle_fixture_sub")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(sub_node)
    received: list[list[float]] = []
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert node.is_active

        sub_node.create_subscription(JointState, "/lifecycle_cmd", lambda m: received.append(list(m.position)), 10)

        # Re-publish while polling: proves the wire is up (subscription
        # matched) before deactivating, without sleeping on discovery.
        def policy_frame_received():
            node.bridge.publish_frame({"action": np.array([1.0, 2.0])})
            return [1.0, 2.0] in received

        assert spin_until(executor, policy_frame_received)

        assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS

        # The zeros frame was published during on_deactivate, while the
        # lifecycle publisher was still active; it must reach the wire.
        assert spin_until(executor, lambda: [0.0, 0.0] in received), f"safety frame never arrived; received: {received}"
    finally:
        executor.remove_node(node)
        executor.remove_node(sub_node)
        sub_node.destroy_node()


def test_configure_failure_recovers_to_unconfigured_after_teardown(rclpy_ctx, node):
    """A partially-built bridge is torn down (via on_error) and reconfigurable."""

    def boom():
        raise RuntimeError("boom")

    # Raises at the END of bridge.setup(): subscriptions/publishers already
    # exist, so recovery genuinely depends on on_error tearing them down
    # (setup() itself refuses to run twice without a teardown).
    node.bridge._should_use_watchdog = boom
    assert node.trigger_configure() != TransitionCallbackReturn.SUCCESS
    assert lifecycle_state_label(node) == "unconfigured"
    assert not node.is_configured

    del node.bridge._should_use_watchdog
    # Succeeds only if on_error tore the partial setup down.
    assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
    assert node.is_configured
    assert node.trigger_cleanup() == TransitionCallbackReturn.SUCCESS


def test_configure_failure_with_broken_teardown_finalizes(rclpy_ctx, node):
    """When error-handling teardown itself fails, the node must not claim recovery."""

    def setup_boom(_node):
        raise RuntimeError("setup boom")

    def teardown_boom():
        raise RuntimeError("teardown boom")

    node.bridge.setup = setup_boom
    node.bridge.teardown = teardown_boom
    assert node.trigger_configure() != TransitionCallbackReturn.SUCCESS
    assert lifecycle_state_label(node) == "finalized"


# -------------------- Base work-gate semantics --------------------


class _RecordingNode(RosettaLifecycleNode):
    """Minimal subclass recording hook calls, for base-transition tests."""

    def __init__(self, name):
        super().__init__(name)
        self.calls: list[str] = []

    def setup(self):
        self.calls.append("setup")

    def teardown(self):
        self.calls.append("teardown")

    def unblock_stop(self):
        self.calls.append("unblock_stop")
        super().unblock_stop()

    def send_safety_action(self):
        self.calls.append("safety")


@pytest.fixture
def base_node(rclpy_ctx):
    n = _RecordingNode("base_node_under_test")
    yield n
    n.destroy_node()


def test_start_service_claims_then_runs_the_work_on_a_thread(base_node):
    base_node._accepting_work = True
    ran = threading.Event()
    response = base_node.handle_start_service(SimpleNamespace(), ran.set, (), what="work")
    assert (response.accepted, response.message) == (True, "Work started")
    assert ran.wait(5.0)
    assert base_node.busy  # released by the work itself (goal_work), not by the service
    base_node._busy = False


def _work_server_execute(node, monkeypatch, execute):
    """Build a work action server and return the execute callback it hands the ActionServer."""
    built = {}
    monkeypatch.setattr(rln, "ActionServer", lambda *args, **kwargs: built.update(kwargs) or "server")
    assert node.create_work_action_server(object, "probe", execute) == "server"
    assert (built["goal_callback"], built["cancel_callback"]) == (node.on_goal, node.on_cancel)
    return built["execute_callback"]


def _drive(coro):
    """Step a coroutine the way an executor does, until it returns."""
    while True:
        try:
            coro.send(None)
        except StopIteration as stop:
            return stop.value
        time.sleep(0.01)


def test_work_action_server_runs_each_goal_off_the_executor_thread(base_node, monkeypatch):
    """The action server awaits the goal instead of running it, so the one
    executor thread keeps delivering messages and cancels while a goal runs."""
    ran_on = []
    execute = _work_server_execute(base_node, monkeypatch, lambda h: ran_on.append(threading.current_thread()) or h)

    assert _drive(execute("goal")) == "goal"
    assert ran_on and ran_on[0] is not threading.current_thread()


def test_work_action_server_reraises_in_the_awaiting_callback(base_node, monkeypatch):
    def broken(_goal_handle):
        raise RuntimeError("broken")

    execute = _work_server_execute(base_node, monkeypatch, broken)

    with pytest.raises(RuntimeError, match="broken"):
        _drive(execute("goal"))


@pytest.mark.parametrize(
    ("accepting", "busy", "reason"), [(False, False, "node not active"), (True, True, "already busy")]
)
def test_start_service_rejects_without_starting_or_claiming(base_node, accepting, busy, reason):
    base_node._accepting_work, base_node._busy = accepting, busy
    ran = []
    response = base_node.handle_start_service(SimpleNamespace(), ran.append, (1,), what="work")
    assert (response.accepted, response.message) == (False, f"Rejected: {reason}")
    assert ran == []
    assert base_node.busy is busy
    base_node._busy = False


def test_cleanup_refused_while_work_in_progress(base_node):
    base_node._busy = True
    assert base_node.on_cleanup(None) == TransitionCallbackReturn.FAILURE
    assert "teardown" not in base_node.calls  # resources untouched under live work
    base_node._busy = False
    assert base_node.on_cleanup(None) == TransitionCallbackReturn.SUCCESS


def test_shutdown_from_active_stops_and_secures_before_teardown(base_node):
    assert base_node.trigger_configure() == TransitionCallbackReturn.SUCCESS
    assert base_node.trigger_activate() == TransitionCallbackReturn.SUCCESS
    assert base_node.try_claim_work() is None
    # Work ends when told to stop, as a well-behaved goal would.
    stop_event = base_node._stop_event
    base_node.calls.clear()

    def signal_and_release():
        base_node.calls.append("unblock_stop")
        stop_event.set()
        base_node._busy = False

    base_node.unblock_stop = signal_and_release
    assert base_node.trigger_shutdown() == TransitionCallbackReturn.SUCCESS
    assert base_node.calls == ["unblock_stop", "safety", "teardown"]


def test_shutdown_teardown_runs_even_when_safety_send_raises(base_node):
    """Found live: a broken safety encoder skipped teardown on shutdown and
    orphaned the policy-server subprocess. The two steps must fail
    independently — the process is dying and teardown must still run."""

    def safety_boom():
        base_node.calls.append("safety")
        raise RuntimeError("encoder broke")

    base_node.send_safety_action = safety_boom
    assert base_node.on_shutdown(None) == TransitionCallbackReturn.ERROR  # failure surfaced
    assert "teardown" in base_node.calls  # ...but resources still released


def test_goal_rejected_until_activated(base_node):
    assert base_node.on_goal(None) == GoalResponse.REJECT
    assert not base_node.busy  # a rejected goal claims nothing


def test_goal_work_releases_and_unbinds_on_exception(base_node):
    claim(base_node)
    crashed = FakeGoalHandle()
    with pytest.raises(RuntimeError, match="boom"):
        with base_node.goal_work(crashed):
            raise RuntimeError("boom")
    # A crashed execution can't brick the node: the next claim succeeds...
    assert base_node.try_claim_work() is None
    # ...and a late cancel for the crashed goal no longer routes to anything.
    base_node.on_cancel(crashed)
    assert base_node.stop_reason is None


def test_deactivate_with_wedged_work_secures_the_robot_and_closes_acceptance(base_node):
    claim(base_node)
    claimed_event = base_node._stop_event
    assert claimed_event is not None and not claimed_event.is_set()

    base_node._stop_and_secure(wait_timeout=0.1)  # work is wedged; bounded wait

    # The claim's event was set (the goal WILL see the stop) and names the
    # deactivate, and the robot is secured even though the work never ended.
    assert claimed_event.is_set()
    assert base_node.stop_reason == TERMINATION_NODE_DEACTIVATED
    assert base_node.calls == ["unblock_stop", "safety"]
    # Acceptance is closed: no new work can be claimed after deactivation began.
    assert base_node.try_claim_work() is not None
    base_node._busy = False
    assert base_node.try_claim_work() is not None  # still inactive


def test_a_fresh_claim_clears_the_previous_stop_reason(base_node):
    claim(base_node)
    base_node.signal_stop(TERMINATION_CANCELED, "user asked")
    assert base_node.stop_reason == TERMINATION_CANCELED
    assert base_node.stop_detail == "user asked"

    base_node._busy = False  # work finished
    assert base_node.try_claim_work() is None
    # A reason latched against the previous claim must never be read as the
    # reason THIS claim ended.
    assert base_node.stop_reason is None
    assert base_node.stop_detail == ""


def test_first_stop_reason_wins(base_node):
    # The thing that actually decided the outcome is what gets reported, not
    # the last thing to notice. A failed bag write followed by the deactivate
    # it triggers must still read as an error.
    claim(base_node)
    base_node.signal_stop(TERMINATION_ERROR, "Write failed on /scan: boom")
    base_node.signal_stop(TERMINATION_NODE_DEACTIVATED)
    assert base_node.stop_reason == TERMINATION_ERROR
    assert base_node.stop_detail == "Write failed on /scan: boom"


def test_a_deadline_ends_the_work_with_timeout(base_node):
    claim(base_node)
    with base_node.goal_work(None) as stop_event:
        base_node.arm_deadline(0.02)
        assert stop_event.wait(5.0), "the deadline never stopped the work"
    assert base_node.stop_reason == TERMINATION_TIMEOUT
    assert not base_node.busy


def test_no_deadline_is_armed_for_zero_or_less(base_node):
    claim(base_node)
    with base_node.goal_work(None):
        base_node.arm_deadline(0.0)
        assert base_node._deadline is None


def test_a_deadline_that_fires_after_its_work_ended_stops_nothing(base_node, monkeypatch):
    # Timer.cancel can't stop a callback that is already running, so a deadline
    # can fire after its work released the slot, when other work may hold it.
    fires = []
    monkeypatch.setattr(
        rln.threading,
        "Timer",
        lambda _seconds, fire: fires.append(fire) or SimpleNamespace(start=lambda: None, cancel=lambda: None),
    )
    claim(base_node)
    with base_node.goal_work(None):
        base_node.arm_deadline(60.0)
    (late,) = fires

    late()  # between pieces of work
    claim(base_node)  # the next work
    late()
    assert base_node.stop_reason is None
    assert not base_node._stop_event.is_set()


def test_routed_cancel_records_canceled_and_a_stale_one_records_nothing(base_node):
    claim(base_node)
    live, stale = FakeGoalHandle(), FakeGoalHandle()
    with base_node.goal_work(live) as stop_event:
        # A cancel for a goal that already finished must not stop, or name,
        # the goal that replaced it.
        base_node.on_cancel(stale)
        assert not stop_event.is_set()
        assert base_node.stop_reason is None
        base_node.on_cancel(live)
        assert stop_event.is_set()
        assert base_node.stop_reason == TERMINATION_CANCELED


def test_cancel_in_accept_to_execute_window_is_not_lost(base_node):
    """A cancel accepted before goal_work binds the goal finds nothing to route
    to and signals nothing; goal_work must honor it by re-checking
    is_cancel_requested once bound."""
    base_node._accepting_work = True
    assert base_node.on_goal(None) == GoalResponse.ACCEPT
    handle = FakeGoalHandle(cancel_requested=True)

    assert base_node.on_cancel(handle) == CancelResponse.ACCEPT
    assert not base_node._stop_event.is_set()  # unrouted: no bound goal yet

    with base_node.goal_work(handle) as stop_event:
        assert stop_event.is_set()
        assert base_node.stop_reason == TERMINATION_CANCELED
    assert base_node.calls == ["unblock_stop"]


def test_service_cancel_without_a_goal_signals_directly(base_node):
    """Service-started work has no goal handle for a cancel request to match, so
    cancel_current_work signals the reason itself instead of forwarding."""
    claim(base_node)
    with base_node.goal_work(None) as stop_event:
        base_node.cancel_current_work(cancel_client=None)  # never touched
        assert stop_event.is_set()
        assert base_node.stop_reason == TERMINATION_CANCELED


def test_unblock_stop_runs_outside_the_work_gate(base_node):
    """The gate is not reentrant and unblock_stop overrides call into foreign
    frameworks (runner.request_stop()). Holding the gate across one would stall
    every other claim on a framework's I/O."""
    observed: list[bool] = []

    def probe():
        acquired = base_node._work_gate.acquire(blocking=False)
        observed.append(acquired)
        if acquired:
            base_node._work_gate.release()

    base_node.unblock_stop = probe
    claim(base_node)

    base_node.signal_stop(TERMINATION_CANCELED)
    base_node._stop_and_secure(wait_timeout=0.1)
    assert observed and all(observed)


def test_output_after_teardown_is_logged_not_raised(rclpy_ctx, node, monkeypatch):
    """A work thread outliving shutdown's bounded wait must not crash on its torn-down publishers."""
    logged = []
    logger = SimpleNamespace(warning=lambda msg, **_: logged.append(msg))
    monkeypatch.setattr(node, "get_logger", lambda: logger)
    publisher = node.create_publisher(String, "/lifecycle_out", 1)
    node.destroy_publisher(publisher)
    node.publish_output(publisher, String(data="destroyed"))
    node.publish_output(None, String(data="never created"))
    assert len(logged) == 2
    assert "destroyed" in logged[0]
    assert "never created" in logged[1]


class _DeclaresOneParameter(RosettaLifecycleNode):
    def setup(self):
        self.declare_parameter("refill_seconds", 0.5)

    def teardown(self):
        pass


def test_configure_names_parameters_the_node_never_declared(rclpy_ctx, monkeypatch):
    # rclpy drops an override nothing declares, so a key from an older params
    # file, or a misspelled one, would look applied without this warning.
    n = _DeclaresOneParameter(
        "undeclared_params_node",
        parameter_overrides=[Parameter("refill_seconds", value=1.0), Parameter("policy_device", value="cpu")],
    )
    logger = FakeLogger()
    monkeypatch.setattr(n, "get_logger", lambda: logger)
    try:
        assert n.trigger_configure() == TransitionCallbackReturn.SUCCESS
    finally:
        n.destroy_node()

    assert logger.warnings == ["Ignoring parameters this node doesn't declare: policy_device"]
