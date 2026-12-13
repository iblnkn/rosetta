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

"""_execute: terminal transitions, reason mapping, and the busy-release guarantee.

A leaked busy claim rejects every subsequent goal until node restart, so the
release-on-every-exit-path behavior is the invariant these tests pin: happy
path and runner crash (traceback logged, non-empty client message). That the
release survives an exception anywhere in the work is pinned on the base's
goal_work in test_lifecycle_node.py.

They also pin the RunnerResult -> termination_reason mapping. RunnerResult.success
means only "the run ended without error", and a runner that was told to stop
returns success=True on purpose -- it knows it was stopped, not by whom. Naming
the cause is the node's job, and it reads the reason the stop recorded.
"""

from types import SimpleNamespace

import pytest
from node_helpers import FakeGoalHandle, FakePublisher, FakeRunner, claim
from rclpy.parameter import Parameter

from rosetta.policies.protocols import PolicyRunner, RunnerFeedback, RunnerResult
from rosetta_interfaces.msg import PolicyQuery
from rosetta_ros.goals import (
    TERMINATION_CANCELED,
    TERMINATION_COMPLETED,
    TERMINATION_ERROR,
    TERMINATION_NODE_DEACTIVATED,
    TERMINATION_TIMEOUT,
)
from rosetta_ros.lifecycle import wait_until
from rosetta_ros.nodes.policy_runner_node import PolicyRunnerNode


class FakeBridge(SimpleNamespace):
    """The bridge as _run uses it: reset per run, a safety action at its end, and whatever a test adds (receipts)."""

    def __init__(self, **members):
        super().__init__(resets=0, safety_actions=0, **members)

    def reset_state(self):
        self.resets += 1

    def send_safety_action(self):
        self.safety_actions += 1


@pytest.fixture
def node(rclpy_ctx):
    n = PolicyRunnerNode()
    # The topics setup() would create, without loading a contract.
    n._status_pub, n._result_pub, n._answer_pub = FakePublisher(), FakePublisher(), FakePublisher()
    n._bridge = FakeBridge()
    yield n
    n.destroy_node()


def _handle(max_duration_s=0.0, cancel_requested=False):
    request = SimpleNamespace(task="pick up cube", max_duration_s=max_duration_s)
    return FakeGoalHandle(request=request, cancel_requested=cancel_requested)


def test_fake_runner_implements_the_policy_runner_protocol():
    # A method added to or renamed in PolicyRunner fails here, not silently in the fake.
    assert isinstance(FakeRunner(), PolicyRunner)


def test_execute_success_finishes_goal_and_releases_busy(node):
    node._runner = FakeRunner()
    claim(node)
    handle = _handle()

    result = node._execute(handle)

    # Nobody asked it to stop, so the control loop finishing on its own is a
    # completion. The runner's own message only restates that, so it does not
    # travel -- a non-empty message means something went wrong.
    assert result.termination_reason == TERMINATION_COMPLETED
    assert result.message == ""
    assert handle.calls == ["succeed"]
    assert not node.busy


def test_execute_runner_crash_aborts_with_typed_message(node):
    def boom(_task):
        raise RuntimeError("boom")

    node._runner = FakeRunner(run=boom)
    claim(node)
    handle = _handle()

    result = node._execute(handle)

    assert result.termination_reason == TERMINATION_ERROR
    assert result.message == "RuntimeError: boom"  # never an empty client message
    assert handle.calls == ["abort"]
    assert not node.busy


def test_execute_reports_a_failed_run_as_an_error(node):
    node._runner = FakeRunner(run=lambda _t: RunnerResult(success=False, message="connect refused"))
    claim(node)
    handle = _handle()

    result = node._execute(handle)

    assert result.termination_reason == TERMINATION_ERROR
    assert result.message == "connect refused"
    assert handle.calls == ["abort"]


def _raise(_task):
    raise RuntimeError("boom")


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(None, id="completed"),
        pytest.param(lambda _t: RunnerResult(success=False, message="connect refused"), id="failed"),
        pytest.param(_raise, id="crashed"),
    ],
)
def test_the_safety_action_goes_out_when_a_run_ends_however_it_ends(node, run):
    calls: list[str] = []
    node._bridge = FakeBridge(send_safety_action=lambda: calls.append("safety"))
    node._runner = FakeRunner(run=lambda t: (calls.append("run"), run(t) if run else RunnerResult(True))[1])
    claim(node)

    node._execute(_handle())

    assert calls == ["run", "safety"]


@pytest.mark.parametrize(
    ("signalled", "terminal"),
    [
        (TERMINATION_CANCELED, "canceled"),
        (TERMINATION_NODE_DEACTIVATED, "abort"),
    ],
)
def test_execute_reports_the_recorded_stop_reason_over_the_runners_view(node, signalled, terminal):
    """The runner returns success=True for any stop it was asked to make. The
    node names which stop it was, so "canceled" never gets reported as a
    completion."""

    def stopped(_task):
        return RunnerResult(success=True, message="Stopped")

    node._runner = FakeRunner(run=stopped)
    claim(node)
    node.signal_stop(signalled)
    handle = _handle(cancel_requested=signalled == TERMINATION_CANCELED)

    result = node._execute(handle)

    assert result.termination_reason == signalled
    assert handle.calls == [terminal]


def test_goal_max_duration_stops_the_run_and_reports_timeout(node):
    """A policy run is one blocking call into the framework, so the deadline is
    a timer rather than a loop check. It must name its reason like any other
    stop, and reach the runner through request_stop()."""

    def run_until_stopped(_task):
        assert node._runner.stopped.wait(5.0), "deadline never asked the runner to stop"
        return RunnerResult(success=True, message="Stopped")

    node._runner = FakeRunner(run=run_until_stopped)
    claim(node)

    result = node._execute(_handle(max_duration_s=0.05))

    assert result.termination_reason == TERMINATION_TIMEOUT
    assert not node.busy


def test_the_deadline_does_not_fire_on_a_run_that_finishes_first(node):
    """A deadline left armed past its run would stop whichever claim holds the slot when it fires."""
    node._runner = FakeRunner()
    claim(node)
    result = node._execute(_handle(max_duration_s=0.05))
    assert result.termination_reason == TERMINATION_COMPLETED

    claim(node)  # the next run
    assert not wait_until(lambda: node.stop_reason is not None, timeout=0.3)


@pytest.mark.parametrize("via_action", [False, True], ids=["service", "action"])
@pytest.mark.parametrize(
    "run_result",
    [RunnerResult(success=True, message="done"), RunnerResult(success=False, message="boom")],
    ids=["clean", "failed"],
)
def test_every_run_publishes_the_result_it_returns(node, via_action, run_result):
    """~/result is how a client that did not send the goal (or started by service) learns how a run ended."""
    node._runner = FakeRunner(run=lambda _task: run_result)
    claim(node)
    result = node._execute(_handle()) if via_action else node._run("pick up cube")
    (published,) = node._result_pub.published
    assert (published.termination_reason, published.message) == (result.termination_reason, result.message)


@pytest.mark.parametrize("via_action", [False, True], ids=["service", "action"])
@pytest.mark.parametrize("count", [0, 37])
def test_the_result_says_how_many_actions_the_run_published(node, via_action, count):
    # Without it a run that ended before the model answered and one that
    # drove the robot both end `timeout` with no message.
    class Publishing(FakeRunner):
        def feedback(self):
            return RunnerFeedback(published_actions=count)

    node._runner = Publishing()
    claim(node)
    result = node._execute(_handle()) if via_action else node._run("pick up cube")
    (published,) = node._result_pub.published
    assert result.published_actions == published.published_actions == count


def test_a_run_whose_feedback_raises_still_finishes_with_its_result(node, monkeypatch):
    """The result reads the count from feedback() after the run. A runner bug
    there is logged, and the goal still ends with the run's reason."""

    class BrokenFeedback(FakeRunner):
        def feedback(self):
            raise RuntimeError("runner bug")

    errors: list[str] = []
    monkeypatch.setattr(node, "get_logger", lambda: SimpleNamespace(error=errors.append, info=lambda *_: None))
    node._runner = BrokenFeedback()
    claim(node)
    result = node._execute(_handle())
    assert (result.termination_reason, result.published_actions) == ("completed", 0)
    assert any("Reading the run's action count failed" in e and "runner bug" in e for e in errors)


def test_every_run_starts_from_fresh_bridge_state(node):
    """Held observations and the hold cache of the last run never leak into the next one."""
    seen = []
    node._runner = FakeRunner(run=lambda _task: seen.append(node._bridge.resets) or RunnerResult(True, "done"))
    claim(node)
    node._execute(_handle())
    claim(node)
    node._execute(_handle())

    assert seen == [1, 2]  # reset before each run, not after


def test_status_is_published_without_a_goal(node):
    """The status thread runs for service starts too, publishing no action feedback."""
    from rclpy.parameter import Parameter

    node.set_parameters([Parameter("feedback_rate_hz", value=200.0)])

    def run(_task):
        assert wait_until(lambda: node._status_pub.published, timeout=2.0, poll=0.005)
        return RunnerResult(success=True, message="done")

    node._runner = FakeRunner(run=run)
    claim(node)
    node._run("pick up cube")
    assert node._status_pub.published


def test_the_text_the_model_predicted_reaches_status(node):
    """What a runner reports the model saying (its subtask, say) is on ~/status, keyed by style."""
    from rclpy.parameter import Parameter

    node.set_parameters([Parameter("feedback_rate_hz", value=200.0)])

    class Speaking(FakeRunner):
        def feedback(self):
            return RunnerFeedback(language={"subtask": "grasp the cube"})

    def run(_task):
        assert wait_until(lambda: node._status_pub.published, timeout=2.0, poll=0.005)
        return RunnerResult(success=True, message="done")

    node._runner = Speaking(run=run)
    claim(node)
    node._run("pick up cube")
    status = node._status_pub.published[0]
    assert [(kv.key, kv.value) for kv in status.language] == [("subtask", "grasp the cube")]


def test_a_question_on_query_reaches_the_runner_and_its_answer_is_published(node):
    class Answering(FakeRunner):
        def ask(self, query_id, kind, text, answer):
            answer(query_id, f"{kind}: three cubes", "")

    node._runner = Answering()
    node._on_query(PolicyQuery(query_id="q1", kind="vqa", text="how many cubes are left?"))
    (answer,) = node._answer_pub.published
    assert (answer.query_id, answer.answer, answer.error) == ("q1", "vqa: three cubes", "")


def test_a_runner_that_answers_no_questions_says_so(node):
    node._runner = FakeRunner()
    node._on_query(PolicyQuery(query_id="q1", kind="vqa", text="how many cubes are left?"))
    (answer,) = node._answer_pub.published
    assert (answer.query_id, answer.answer) == ("q1", "")
    assert "answers no questions" in answer.error


# --- The observation watchdog ----------------------------------------------------


def _silent_run(node, wait_s=0.1):
    """A run body that lets ``wait_s`` pass with nothing arriving, then runs the watchdog once."""

    def run(_task):
        node._runner.stopped.wait(wait_s)
        node._on_observation_watchdog()
        return RunnerResult(success=True, message="Stopped")

    return run


def _receipts(node, **by_key):
    """A bridge stand-in whose observation_receipts() returns ``by_key`` as {(key, topic): ns}."""
    return FakeBridge(observation_receipts=lambda: {(key, f"/{key}"): ns for key, ns in by_key.items()})


@pytest.mark.parametrize("quiet_since", [None, 10.0], ids=["never-delivered", "quiet-before-the-run"])
def test_a_silent_observation_stream_ends_the_run_naming_it(node, quiet_since):
    """A dead camera under `hold` keeps serving its last image and looks current to the
    policy. The node ends the run instead, and the result says which stream and for how long."""
    received = None if quiet_since is None else node.get_clock().now().nanoseconds - int(quiet_since * 1e9)
    node._bridge = _receipts(node, **{"observation.images.top": received})
    node.set_parameters([Parameter("observation_timeout_s", value=0.05)])
    node._runner = FakeRunner(run=_silent_run(node))
    claim(node)

    result = node._execute(_handle())

    assert result.termination_reason == TERMINATION_ERROR
    assert node._runner.stopped.is_set(), "the watchdog never asked the runner to stop"
    assert result.message.startswith(
        "Observation observation.images.top (/observation.images.top) has had no new data for 0."
    )
    assert result.message.endswith("s; observation_timeout_s is 0.05 s")
    (published,) = node._result_pub.published
    assert published.message == result.message


def test_a_stream_that_keeps_delivering_does_not_end_the_run(node):
    node._bridge = FakeBridge(
        observation_receipts=lambda: {("observation.state", "/js"): node.get_clock().now().nanoseconds}
    )
    node.set_parameters([Parameter("observation_timeout_s", value=0.05)])
    node._runner = FakeRunner(run=_silent_run(node))
    claim(node)

    result = node._execute(_handle())

    assert (result.termination_reason, result.message) == (TERMINATION_COMPLETED, "")


def test_observation_timeout_zero_disables_the_watchdog(node):
    node._bridge = _receipts(node, **{"observation.state": None})
    node.set_parameters([Parameter("observation_timeout_s", value=0.0)])
    node._runner = FakeRunner(run=_silent_run(node))
    claim(node)

    result = node._execute(_handle())

    assert (result.termination_reason, result.message) == (TERMINATION_COMPLETED, "")


def test_the_observation_watchdog_is_idle_between_runs(node):
    """Its timer runs whenever the node is configured; between runs it must latch nothing,
    or the next claim would start already stopped."""
    node._bridge = _receipts(node, **{"observation.state": None})
    node.set_parameters([Parameter("observation_timeout_s", value=0.05)])
    node._runner = FakeRunner()
    claim(node)
    node._execute(_handle())

    node._on_observation_watchdog()
    claim(node)  # the next run

    assert node.stop_reason is None
