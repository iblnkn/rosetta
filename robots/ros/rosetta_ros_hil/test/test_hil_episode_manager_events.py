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

"""HIL manager: teleop events, labels, services, and the episode it runs and reports.

Events must be edge-triggered. Every Joy message reports every button's level,
so acting on levels lets an unpressed `failure` button clear the label a
`success` press just set, and an unpressed `is_intervention` button
force the mux back to policy on every message (making set_intervention
unusable while a joystick publishes).
"""

import threading
from types import SimpleNamespace

import pytest
from rclpy.parameter import Parameter
from std_srvs.srv import SetBool

from rosetta_interfaces.action import RecordEpisode
from rosetta_interfaces.srv import LabelEpisode
from rosetta_ros.goals import (
    TERMINATION_CANCELED,
    TERMINATION_ERROR,
    TERMINATION_NODE_DEACTIVATED,
    TERMINATION_STOPPED,
)
from rosetta_ros.lifecycle import wait_until
from rosetta_ros_hil import hil_episode_manager_node as hmn
from rosetta_ros_hil.hil_episode import (
    OUTCOME_FAILURE,
    OUTCOME_SUCCESS,
    OUTCOME_UNLABELED,
    TERMINATION_REWARD_THRESHOLD,
    TERMINATION_TIMEOUT,
)

# events_spec.select maps event name -> Joy selector. Button layout:
# 0=is_intervention, 1=end_success, 2=end_failure, 3=success, 4=failure, 5=start_episode.
EVENTS_SPEC = SimpleNamespace(
    select={
        "is_intervention": "buttons.0",
        "end_success": "buttons.1",
        "end_failure": "buttons.2",
        "success": "buttons.3",
        "failure": "buttons.4",
        "start_episode": "buttons.5",
    }
)


def _joy(intervention=0, end_success=0, end_failure=0, success=0, failure=0, start_episode=0):
    return SimpleNamespace(buttons=[intervention, end_success, end_failure, success, failure, start_episode])


def _label(node, outcome, end_episode=False):
    """Call ~/label_episode."""
    return node._on_label_episode(
        LabelEpisode.Request(outcome=outcome, end_episode=end_episode), LabelEpisode.Response()
    )


def _announced(node):
    return [msg.data for msg in node._intervention_pub.published]


@pytest.fixture
def episode(node):
    """An episode in progress: the work slot claimed as an accepted goal claims it."""
    _claimed(node)
    yield
    node._busy = False


def test_the_lifecycle_services_survive_construction(node):
    """The node answers configure only while rclpy still holds its change_state service.

    rclpy keeps a node's services in Node._services; a subclass attribute of
    that name drops them, and the node then never answers a transition.
    """
    assert "/hil_episode_manager/change_state" in {service.srv_name for service in node.services}


def test_events_channel_need_not_be_joy(node, episode):
    """The events channel type comes from the contract; a message without `buttons` must still dispatch."""
    spec = SimpleNamespace(select={"success": "data"})
    node._on_teleop_events(SimpleNamespace(data=True), spec)
    assert node._episode.labeled is True


def test_events_outside_hil_vocabulary_are_never_read(node, episode, monkeypatch):
    """Another consumer's event, even with a broken selector, neither dispatches nor warns."""
    logged = []
    logger = SimpleNamespace(warning=logged.append, info=lambda *_: None)
    monkeypatch.setattr(node, "get_logger", lambda: logger)
    spec = SimpleNamespace(select={"rerecord_episode": "buttons.99", "success": "buttons.3"})
    node._on_teleop_events(_joy(success=1), spec)
    assert node._episode.labeled is True
    assert logged == []


@pytest.mark.parametrize(
    ("select", "warnings"),
    [({"success": "buttons.99"}, 1), ({"success": "buttons.98", "failure": "buttons.99"}, 2)],
)
def test_a_bad_selector_is_warned_about_once(node, monkeypatch, select, warnings):
    logged = []
    logger = SimpleNamespace(warning=logged.append, info=lambda *_: None)
    monkeypatch.setattr(node, "get_logger", lambda: logger)
    for _ in range(3):
        node._on_teleop_events(_joy(), SimpleNamespace(select=select))
    assert len(logged) == warnings
    assert all("did not resolve: " in m and "out of range" in m for m in logged), logged  # says why


def test_override_latches_after_release(node, episode):
    node._on_teleop_events(_joy(success=1), EVENTS_SPEC)
    node._on_teleop_events(_joy(), EVENTS_SPEC)  # release
    assert node._episode.labeled is True  # latched
    assert node._episode.reward == node.get_parameter("human_reward_positive").value


def test_failure_press_overrides_with_negative_reward(node, episode):
    node._on_teleop_events(_joy(success=1), EVENTS_SPEC)
    node._on_teleop_events(_joy(failure=1), EVENTS_SPEC)
    assert node._episode.reward == node.get_parameter("human_reward_negative").value
    assert node._episode.labeled is True


def test_every_control_change_is_announced_even_between_episodes(node):
    """Press takes over, holding changes nothing, release hands back.

    A leader arm following hil_intervention must hear each change, even one
    made with no episode running.
    """
    assert not node.busy
    node._on_teleop_events(_joy(intervention=1), EVENTS_SPEC)
    node._on_teleop_events(_joy(intervention=1), EVENTS_SPEC)  # held: no change
    node._on_teleop_events(_joy(), EVENTS_SPEC)  # release edge
    node._on_set_intervention(SetBool.Request(data=True), SetBool.Response())
    assert _announced(node) == [1, 0, 1]


def test_service_intervention_not_fought_by_unpressed_joystick(node):
    # set_intervention(True) with the joystick button unpressed: subsequent
    # Joy messages (no edge) must not force the mux back to policy.
    node._on_teleop_events(_joy(), EVENTS_SPEC)  # establish unpressed state
    node._on_set_intervention(SetBool.Request(data=True), SetBool.Response())
    node._on_teleop_events(_joy(), EVENTS_SPEC)
    node._on_teleop_events(_joy(), EVENTS_SPEC)
    assert _announced(node) == [1]


def test_start_episode_button_starts_when_idle(node, child_tasks):
    # The button carries no text, so the episode runs with default_task.
    node.set_parameters(
        [Parameter("default_task", value="pick up the cube"), Parameter("default_max_duration_s", value=0.05)]
    )
    node._accepting_work = True

    node._on_teleop_events(_joy(start_episode=1), EVENTS_SPEC)

    # The episode runs on its own thread and releases the work slot when done.
    assert wait_until(lambda: not node.busy, timeout=5.0, poll=0.01)
    (result,) = node._result_pub.published
    assert (result.termination_reason, set(child_tasks)) == (TERMINATION_TIMEOUT, {"pick up the cube"})


@pytest.mark.parametrize(("accepting", "busy"), [(True, True), (False, False)], ids=["busy", "inactive"])
def test_start_episode_button_is_ignored_when_work_cannot_be_claimed(node, monkeypatch, accepting, busy):
    started = []
    monkeypatch.setattr(node, "_run_episode_detached", lambda *a: started.append(a))
    node._accepting_work, node._busy = accepting, busy

    node._on_teleop_events(_joy(start_episode=1), EVENTS_SPEC)

    assert started == []
    assert node.busy is busy
    node._busy = False


@pytest.mark.parametrize(
    ("overrides", "drives_policy"),
    [([], True), ([Parameter("manage_policy_lifecycle", value=False)], False)],
    ids=["default", "manage_policy_lifecycle=false"],
)
def test_manage_policy_lifecycle_decides_whether_the_policy_is_sent_and_canceled(
    make_node, monkeypatch, overrides, drives_policy
):
    node = make_node(parameter_overrides=overrides)
    calls = []
    monkeypatch.setattr(
        node,
        "_send_child_goal",
        lambda client, goal, name, **k: calls.append(("send", name)) or SimpleNamespace(accepted=True),
    )
    monkeypatch.setattr(node, "_feedback_loop", lambda *a, **k: TERMINATION_STOPPED)
    monkeypatch.setattr(node, "_cancel_child", lambda handle, name, **k: calls.append(("cancel", name)))

    node._run_episode("t", 0.0, 0.0, threading.Event())

    assert (("send", "Robot policy") in calls, ("cancel", "Robot policy") in calls) == (
        drives_policy,
        drives_policy,
    )
    assert ("send", "Episode recorder") in calls  # unaffected: enable_recording defaults true


def test_the_recorders_message_reaches_the_episode_result(node, monkeypatch):
    # A recording that missed a policy topic says so, and a HIL episode must
    # pass that on rather than report a clean episode.
    monkeypatch.setattr(node, "_send_child_goal", lambda *a, **k: SimpleNamespace(accepted=True))
    monkeypatch.setattr(node, "_feedback_loop", lambda *a, **k: TERMINATION_STOPPED)
    recorded = RecordEpisode.Result(message="no messages on: /joint_states", bag_path="bags/1", messages_written=3)
    monkeypatch.setattr(node, "_cancel_child", lambda handle, name: recorded if name == "Episode recorder" else None)

    result = node._run_episode("t", 0.0, 0.0, threading.Event())

    assert (result.message, result.bag_path) == ("recorder: no messages on: /joint_states", "bags/1")


@pytest.mark.parametrize(
    ("accepting", "records_past_end"), [(True, True), (False, False)], ids=["active", "deactivating"]
)
def test_the_recording_runs_two_frames_past_the_end(node, monkeypatch, accepting, records_past_end):
    # The porter's frames stop at the last tick before the bag ends, so the
    # label or reward that ended the episode needs a tick after it.
    fps = 20
    node._contract = SimpleNamespace(fps=fps)
    node._accepting_work = accepting
    stamps = {}

    def end(*_args, **_kwargs):
        stamps["end"] = node.get_clock().now()
        return TERMINATION_STOPPED

    def cancel(_handle, name):
        stamps[name] = node.get_clock().now()

    monkeypatch.setattr(node, "_send_child_goal", lambda *a, **k: SimpleNamespace(accepted=True))
    monkeypatch.setattr(node, "_feedback_loop", end)
    monkeypatch.setattr(node, "_cancel_child", cancel)

    node._run_episode("t", 0.0, 0.0, threading.Event())

    recorded_past_end = (stamps[hmn.RECORDER] - stamps["end"]).nanoseconds / 1e9
    assert stamps["Robot policy"] < stamps[hmn.RECORDER]
    assert (recorded_past_end >= 2 / fps) is records_past_end


# -------------------- Termination reason: reported, not guessed --------------------


def _claimed(node):
    """Claim the work slot the way an accepted goal does, and hand back its event."""
    node._accepting_work = True
    assert node.try_claim_work() is None
    return node._stop_event


@pytest.mark.parametrize(
    "reason",
    [TERMINATION_CANCELED, TERMINATION_NODE_DEACTIVATED, TERMINATION_STOPPED],
)
def test_feedback_loop_reports_the_recorded_stop_reason(node, reason):
    stop_event = _claimed(node)
    node.signal_stop(reason)
    assert node._feedback_loop(None, 0.0, 0.0, stop_event) == reason


@pytest.mark.parametrize(("accepting", "waits"), [(True, True), (False, False)], ids=["active", "deactivating"])
def test_children_are_waited_for_until_a_deactivate_starts(node, monkeypatch, accepting, waits):
    """A deactivate holds the executor that completes the wait: no wait once it starts, and a wait under way ends."""
    calls = []
    monkeypatch.setattr(
        hmn,
        "cancel_goal",
        lambda handle, *, name, logger, wait_result, abandon: calls.append((wait_result, abandon)),
    )
    _claimed(node)
    node.signal_stop(TERMINATION_STOPPED)  # the user ended the episode first, so this reason stays latched
    node._accepting_work = accepting

    node._cancel_child(SimpleNamespace(), "Robot policy")

    ((wait, abandon),) = calls
    assert wait is waits
    assert abandon() is not accepting
    node._accepting_work = False  # a deactivate starts while the episode thread waits
    assert abandon() is True


# -------------------- Outcome: did the robot do the task? --------------------


@pytest.mark.parametrize(
    ("button", "outcome", "reward_param", "stops"),
    [
        ("success", OUTCOME_SUCCESS, "human_reward_positive", False),
        ("failure", OUTCOME_FAILURE, "human_reward_negative", False),
        ("end_success", OUTCOME_SUCCESS, "human_reward_positive", True),
        ("end_failure", OUTCOME_FAILURE, "human_reward_negative", True),
    ],
)
def test_buttons_label_the_episode(node, episode, button, outcome, reward_param, stops):
    """Each press labels the episode; the end_* buttons also stop it. Every other button is unpressed."""
    node._on_teleop_events(_joy(**{button: 1}), EVENTS_SPEC)
    reward = node.get_parameter(reward_param).value
    assert (node._episode.outcome, node._episode.reward, node._stop_event.is_set()) == (outcome, reward, stops)


@pytest.mark.parametrize(
    ("outcome", "reward_param"),
    [(OUTCOME_FAILURE, "human_reward_negative"), (OUTCOME_SUCCESS, "human_reward_positive")],
)
def test_the_label_service_labels_like_the_button(node, episode, outcome, reward_param):
    reward = node.get_parameter(reward_param).value
    assert _label(node, outcome).accepted is True
    assert (node._episode.outcome, node._forwarder.rewards, node._stop_event.is_set()) == (outcome, [reward], False)


def test_an_unlabeled_label_retracts_the_verdict(node, episode):
    node._on_teleop_events(_joy(success=1), EVENTS_SPEC)
    assert node._episode.outcome == OUTCOME_SUCCESS
    _label(node, OUTCOME_UNLABELED)
    # Not "failure" -- retracting a claim is not making the opposite one.
    assert node._episode.outcome == OUTCOME_UNLABELED
    # Nor does the recording keep the human's reward.
    assert (node._episode.reward, node._forwarder.rewards[-1]) == (0.0, 0.0)


@pytest.mark.parametrize("outcome", [OUTCOME_FAILURE, OUTCOME_UNLABELED])
def test_ending_with_a_label_or_none_is_a_deliberate_stop(node, outcome):
    """end_episode ends the episode `stopped`, with the verdict given, or none: a clean stop, not a cancel."""
    _claimed(node)
    assert _label(node, outcome, end_episode=True).accepted is True
    assert (node._episode.outcome, node.stop_reason) == (outcome, TERMINATION_STOPPED)


def test_an_unknown_outcome_is_refused(node, episode):
    response = _label(node, "maybe", end_episode=True)
    assert response.accepted is False
    assert "Unknown outcome 'maybe'" in response.message
    assert (node._episode.outcome, node._stop_event.is_set()) == (OUTCOME_UNLABELED, False)


@pytest.mark.parametrize("button", ["success", "failure", "end_success", "end_failure"])
def test_label_buttons_are_ignored_when_idle(node, button):
    node._on_teleop_events(_joy(**{button: 1}), EVENTS_SPEC)
    assert node._episode.labeled is False
    assert node._forwarder.rewards == []


@pytest.mark.parametrize("end_episode", [False, True])
@pytest.mark.parametrize("outcome", [OUTCOME_SUCCESS, OUTCOME_UNLABELED])
def test_the_label_service_refuses_when_idle(node, outcome, end_episode):
    response = _label(node, outcome, end_episode)
    assert (response.accepted, response.message) == (False, "No active episode")


def _run_episode_with(node, monkeypatch, reason, reward_threshold=0.0, during=None):
    """Run an episode whose feedback loop immediately ends with ``reason``.

    ``during`` runs inside the loop, standing in for whatever a human did while
    the episode was live -- it must happen there, since _run_episode resets the
    episode's label on the way in.
    """

    def feedback_loop(*_a, **_k):
        if during is not None:
            during()
        return reason

    monkeypatch.setattr(node, "_send_child_goal", lambda *a, **k: SimpleNamespace(accepted=True))
    monkeypatch.setattr(node, "_feedback_loop", feedback_loop)
    monkeypatch.setattr(node, "_cancel_child", lambda *a, **k: None)
    return node._run_episode("t", 0.0, reward_threshold, threading.Event())


@pytest.mark.parametrize(("held", "control"), [(True, "teleop"), (False, "policy")])
def test_an_episode_starts_with_whoever_holds_intervention(node, monkeypatch, held, control):
    """A human still holding intervention at the start keeps the arm: holding is not a new press."""
    node._on_teleop_events(_joy(intervention=1), EVENTS_SPEC)
    if not held:
        node._on_teleop_events(_joy(), EVENTS_SPEC)
    seen = []
    _run_episode_with(node, monkeypatch, TERMINATION_STOPPED, during=lambda: seen.append(node._episode.control))
    assert seen == [control]


def test_reward_threshold_promotes_an_unlabeled_episode_to_success(node, monkeypatch):
    # Crossing the threshold the caller specified IS the success criterion, so
    # nobody has to also press a button to say so.
    result = _run_episode_with(node, monkeypatch, TERMINATION_REWARD_THRESHOLD, reward_threshold=1.0)
    assert (result.termination_reason, result.outcome) == (TERMINATION_REWARD_THRESHOLD, OUTCOME_SUCCESS)


def test_a_human_label_reaches_the_result(node, episode, monkeypatch):
    result = _run_episode_with(
        node,
        monkeypatch,
        TERMINATION_STOPPED,
        during=lambda: node._on_teleop_events(_joy(end_failure=1), EVENTS_SPEC),
    )
    assert (result.termination_reason, result.outcome) == (TERMINATION_STOPPED, OUTCOME_FAILURE)
    assert result.final_reward == node.get_parameter("human_reward_negative").value


def test_a_child_that_fails_to_start_reports_and_publishes_an_error(node, monkeypatch):
    """The result defaults to `error` so no early return can forget to say
    the episode never really began, and ~/result still hears about it."""
    monkeypatch.setattr(node, "_send_child_goal", lambda *a, **k: None)
    monkeypatch.setattr(node, "_cancel_child", lambda *a, **k: None)
    result = node._run_episode("t", 0.0, 0.0, threading.Event())
    assert result.termination_reason == TERMINATION_ERROR
    assert result.message == "Failed to start episode recorder"
    (published,) = node._result_pub.published
    assert published.termination_reason == TERMINATION_ERROR


@pytest.mark.parametrize(
    ("task", "sent"),
    [("", "pick up the cube"), ("open the drawer", "open the drawer")],
    ids=["empty-falls-back", "explicit-wins"],
)
def test_the_task_or_the_node_default_reaches_the_children(node, child_tasks, monkeypatch, task, sent):
    """A caller with no task to give -- a button, a bare `{}` goal, a
    dashboard with no text box -- gets the node's configured one."""
    node.set_parameters([Parameter("default_task", value="pick up the cube")])
    monkeypatch.setattr(node, "_feedback_loop", lambda *a, **k: TERMINATION_STOPPED)
    node._run_episode(task, 0.0, 0.0, threading.Event())
    assert child_tasks and set(child_tasks) == {sent}


# -------------------- ~/status and ~/result: visible without an action client --------------------


def test_an_episode_publishes_the_result_it_returns(node, monkeypatch):
    result = _run_episode_with(node, monkeypatch, TERMINATION_REWARD_THRESHOLD, reward_threshold=1.0)
    (published,) = node._result_pub.published
    assert published is result


def test_status_is_published_without_a_goal(node):
    node.set_parameters([Parameter("feedback_rate_hz", value=200.0)])
    assert node._feedback_loop(None, 0.05, 0.0, threading.Event()) == "timeout"
    assert node._status_pub.published
    assert all(s.control_source == "policy" for s in node._status_pub.published)


@pytest.mark.parametrize(
    ("stopped_during", "sent"),
    [("Episode recorder", ["Episode recorder"]), ("Robot policy", ["Episode recorder", "Robot policy"])],
)
def test_a_deactivate_while_children_start_sends_no_further_child_goals(node, monkeypatch, stopped_during, sent):
    # A deactivate holds the executor thread, so the child's send_goal returns
    # after the robot was secured. Sending the policy then would move it again.
    stop_event = _claimed(node)
    calls = []

    def send(client, goal, name, **kwargs):
        calls.append(("send", name))
        if name == stopped_during:
            node.signal_stop(TERMINATION_NODE_DEACTIVATED)
        return SimpleNamespace(accepted=True)

    monkeypatch.setattr(node, "_send_child_goal", send)
    monkeypatch.setattr(node, "_cancel_child", lambda handle, name, **k: calls.append(("cancel", name)))
    monkeypatch.setattr(node, "_feedback_loop", lambda *a, **k: pytest.fail("the episode ran after the stop"))

    result = node._run_episode("t", 0.0, 0.0, stop_event)

    assert [name for kind, name in calls if kind == "send"] == sent
    assert ("cancel", "Episode recorder") in calls
    assert result.termination_reason == TERMINATION_NODE_DEACTIVATED
