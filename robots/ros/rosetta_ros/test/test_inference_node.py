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

"""inference_node and the link a runner reaches it through, over real topics.

A runner-side node holds a RosInferenceLink, and an InferenceNode serves a
fake PolicyModel, both spinning in this process. What a runner sends must
reach the model intact, and the model's actions must come back to it.
"""

import dataclasses
import threading
import time

import numpy as np
import pytest
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.node import Node
from rclpy.parameter import Parameter

import rosetta_ros.nodes.inference_node as node_mod
from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities, Plan
from rosetta_ros.inference_link import RosInferenceLink
from rosetta_ros.inference_msgs import request_to_msg
from rosetta_ros.nodes.inference_node import InferenceNode

TIMEOUT = 10.0
CONTRACT = """
robot_type: test
robot_interface: ros2
fps: 30
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
actions:
  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
"""


class FakeModel:
    """Replies with ``request.features["observation.state"]`` repeated over three steps.

    ``gate``, when set, holds each predict until the test releases it.
    """

    def __init__(self):
        self.requests: list[InferenceRequest] = []
        self.resets = 0
        self.gate: threading.Event | None = None
        self.started = threading.Event()
        self.fail_with: Exception | None = None
        self.flat = False  # reply with 1-D actions, which no reply message can carry
        self.reply_id: str | None = None  # reply under this id instead of the request's

    def setup(self, host):
        pass

    def predict(self, request):
        self.requests.append(request)
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(TIMEOUT)
        if self.fail_with is not None:
            raise self.fail_with
        state = np.asarray(request.features["observation.state"], dtype=np.float32)
        if self.flat:
            return InferenceReply(request_id=request.request_id, actions=state, execution_steps=1)
        return InferenceReply(
            request_id=self.reply_id or request.request_id,
            actions=np.tile(state, (3, 1)),
            execution_steps=2,
            language={"subtask": "grasp the cube"},
        )

    def reset(self):
        self.resets += 1

    def capabilities(self):
        return ModelCapabilities(execution_steps=2, description="state x 3")

    def teardown(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(node_mod, "load_policy_model", lambda name: model)
    server = InferenceNode()
    client = Node("runner_side")
    executor = SingleThreadedExecutor()
    executor.add_node(server)
    executor.add_node(client)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    assert server.trigger_configure() == TransitionCallbackReturn.SUCCESS
    assert server.trigger_activate() == TransitionCallbackReturn.SUCCESS
    link = RosInferenceLink(client, "/inference", timeout=lambda: TIMEOUT)
    _wait_for_match(link, server)
    yield model, link, server
    if model.gate is not None:
        model.gate.set()
    link.close()
    server.trigger_shutdown()
    executor.shutdown()
    spinner.join(timeout=TIMEOUT)
    server.destroy_node()
    client.destroy_node()


def _wait_for_match(link, server):
    """Until both topics have discovered their peer, so no request is lost."""
    done = threading.Event()
    timer = server.create_timer(0.01, lambda: done.set() if _matched(link) else None)
    try:
        assert done.wait(TIMEOUT), "the link and inference_node never matched"
    finally:
        server.destroy_timer(timer)


def _matched(link):
    return link._pub.get_subscription_count() > 0 and link._sub.get_publisher_count() > 0


def _request(request_id, session="s1", state=(1.0, 2.0), image=None, plan=None):
    features = {"observation.state": np.asarray(state, np.float32)}
    if image is not None:
        features["observation.images.top"] = image
    return InferenceRequest(session_id=session, request_id=request_id, task="pick", features=features, plan=plan)


def test_a_request_reaches_the_model_intact_and_its_actions_come_back(rig):
    model, link, _ = rig
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    plan = Plan("r0", 3, np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), 1)

    reply = link.infer(_request("r1", state=(0.5, -1.5), image=image, plan=plan))

    (seen,) = model.requests
    np.testing.assert_array_equal(seen.features["observation.images.top"], image)
    np.testing.assert_array_equal(seen.features["observation.state"], [0.5, -1.5])
    assert seen.task == "pick"
    assert (seen.plan.reply_id, seen.plan.played, seen.plan.delay) == ("r0", 3, 1)
    np.testing.assert_array_equal(seen.plan.remaining, plan.remaining)
    assert reply.error == ""
    assert reply.execution_steps == 2
    np.testing.assert_array_equal(reply.actions, [[0.5, -1.5]] * 3)


def test_a_reply_under_another_id_reaches_the_request_whole(rig):
    # The node puts the request's id on the reply; nothing else of it may be lost.
    model, link, _ = rig
    model.reply_id = "the-models-own-id"
    reply = link.infer(_request("r1"))
    assert (reply.request_id, reply.execution_steps, reply.language) == ("r1", 2, {"subtask": "grasp the cube"})


def test_a_runner_that_starts_after_the_model_loaded_reads_what_it_is(rig):
    _, link, _ = rig  # the link subscribed after configure published
    caps = link.capabilities()
    assert caps.execution_steps == 2
    assert caps.description == "lerobot: state x 3"
    assert caps.contract == ""  # the model reports none


class HubModel(FakeModel):
    """A model whose checkpoint is a Hub id: it reports the contract from the snapshot it resolved."""

    def capabilities(self):
        return dataclasses.replace(super().capabilities(), contract=CONTRACT)


def test_the_capabilities_carry_the_contract_the_model_reports(monkeypatch, tmp_path):
    # The node reads no contract itself: one beside the checkpoint that the model didn't report isn't sent.
    (tmp_path / "rosetta_contract.yaml").write_text("robot_type: other\n")
    monkeypatch.setattr(node_mod, "load_policy_model", lambda name: HubModel())
    server = InferenceNode(parameter_overrides=[Parameter("pretrained_name_or_path", value=str(tmp_path))])
    client = Node("late_runner")
    executor = SingleThreadedExecutor()
    executor.add_node(server)
    executor.add_node(client)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        assert server.trigger_configure() == TransitionCallbackReturn.SUCCESS
        link = RosInferenceLink(client, "/inference", timeout=lambda: TIMEOUT)
        caps = link.capabilities()
        assert caps.description == f"lerobot {tmp_path}: state x 3"
        assert caps.contract == CONTRACT
        link.close()
    finally:
        server.trigger_shutdown()
        executor.shutdown()
        spinner.join(timeout=TIMEOUT)
        server.destroy_node()
        client.destroy_node()


def test_a_new_session_resets_the_model_and_the_same_session_does_not(rig):
    model, link, _ = rig
    link.infer(_request("r1", session="run-1"))
    link.infer(_request("r2", session="run-1"))
    assert model.resets == 1
    link.infer(_request("r3", session="run-2"))
    assert model.resets == 2


def test_a_failed_request_comes_back_as_an_error_and_the_node_keeps_serving(rig):
    model, link, _ = rig
    model.fail_with = ValueError("Observation feature names differ from the serving contract.")
    reply = link.infer(_request("r1"))
    assert reply.error == "ValueError: Observation feature names differ from the serving contract."

    model.fail_with = None
    assert link.infer(_request("r2")).error == ""


def test_a_reply_that_cannot_be_sent_comes_back_as_an_error_and_the_node_keeps_serving(rig):
    model, link, _ = rig
    model.flat = True
    reply = link.infer(_request("r1"))
    assert reply.error.startswith("ValueError: ")

    model.flat = False
    assert link.infer(_request("r2")).error == ""


def test_a_request_waiting_behind_a_busy_model_is_replaced_by_a_newer_one(rig):
    model, link, server = rig
    model.gate = threading.Event()
    replies = []
    first = threading.Thread(target=lambda: replies.append(link.infer(_request("r1"))), daemon=True)
    first.start()
    assert model.started.wait(TIMEOUT)
    # Two more arrive while r1 is being predicted. Only the newest is served.
    server._on_request(_msg("r2"))
    server._on_request(_msg("r3"))
    model.gate.set()
    first.join(TIMEOUT)
    # r1's reply still reaches its waiter, though r3's follows right behind it.
    assert [r.request_id for r in replies] == ["r1"]

    reply = link.infer(_request("r4"))

    assert reply.error == ""
    assert [r.request_id for r in model.requests] == ["r1", "r3", "r4"]


def test_the_request_a_newer_one_replaces_is_answered_at_once_with_an_error(rig):
    model, link, server = rig
    model.gate = threading.Event()
    busy = threading.Thread(target=lambda: link.infer(_request("r1")), daemon=True)
    busy.start()
    assert model.started.wait(TIMEOUT)
    replies = []
    waiting = threading.Thread(target=lambda: replies.append(link.infer(_request("r2"))), daemon=True)
    waiting.start()
    _wait_until(lambda: server._next is not None and server._next.request_id == "r2")

    server._on_request(_msg("r3"))

    waiting.join(TIMEOUT)  # answered while r1 still holds the model
    assert not model.gate.is_set()
    (reply,) = replies
    assert reply.error == "superseded by request r3 before the model took it"
    model.gate.set()
    busy.join(TIMEOUT)


def test_a_request_to_an_inactive_node_is_answered_with_an_error_naming_its_state(rig):
    model, link, server = rig
    assert server.trigger_deactivate() == TransitionCallbackReturn.SUCCESS

    reply = link.infer(_request("r1"))

    assert reply.error == "the inference node is inactive, not active"
    assert model.requests == []


def test_a_node_deactivated_mid_predict_answers_with_an_error_not_actions(rig):
    model, link, server = rig
    model.gate = threading.Event()
    replies = []
    first = threading.Thread(target=lambda: replies.append(link.infer(_request("r1"))), daemon=True)
    first.start()
    assert model.started.wait(TIMEOUT)

    assert server.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
    model.gate.set()
    first.join(TIMEOUT)

    (reply,) = replies
    assert reply.error == "the inference node is inactive, not active"
    assert reply.actions.size == 0


def test_a_model_slower_than_the_runners_timeout_ends_the_wait_naming_the_node(rig):
    model, _, server = rig
    model.gate = threading.Event()  # never released until teardown
    client = Node("impatient_runner")
    executor = SingleThreadedExecutor()
    executor.add_node(client)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    link = RosInferenceLink(client, "/inference", timeout=lambda: 0.5)
    try:
        _wait_for_match(link, server)
        with pytest.raises(TimeoutError, match="No reply from /inference within 0.5 s"):
            link.infer(_request("r1"))
    finally:
        model.gate.set()
        link.close()
        executor.shutdown()
        spinner.join(TIMEOUT)
        client.destroy_node()


def test_a_failure_outside_the_model_is_logged_and_the_node_keeps_serving(rig, monkeypatch):
    _, link, server = rig
    publish = server._publish
    calls = []

    def first_publish_fails(msg, reply):
        calls.append(msg.request_id)
        if len(calls) == 1:
            raise RuntimeError("publisher gone")
        publish(msg, reply)

    monkeypatch.setattr(server, "_publish", first_publish_fails)
    server._on_request(_msg("r1"))  # its reply is lost
    _wait_until(lambda: calls == ["r1"])

    assert link.infer(_request("r2")).error == ""


def _wait_until(condition):
    deadline = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_a_runner_and_an_inference_node_in_one_namespace_meet_through_the_relative_name(monkeypatch):
    # What a launch file under PushRosNamespace gives (test_inference_launch.py): both nodes in /robot1.
    model = FakeModel()
    monkeypatch.setattr(node_mod, "load_policy_model", lambda name: model)
    server = InferenceNode(namespace="/robot1")
    client = Node("runner_side", namespace="/robot1")
    executor = SingleThreadedExecutor()
    executor.add_node(server)
    executor.add_node(client)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        assert server.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert server.trigger_activate() == TransitionCallbackReturn.SUCCESS
        link = RosInferenceLink(client, "inference", timeout=lambda: TIMEOUT)
        assert (link._pub.topic_name, link._sub.topic_name) == ("/robot1/inference/request", "/robot1/inference/reply")
        _wait_for_match(link, server)
        assert link.infer(_request("r1")).error == ""
        link.close()
    finally:
        server.trigger_shutdown()
        executor.shutdown()
        spinner.join(timeout=TIMEOUT)
        server.destroy_node()
        client.destroy_node()


def test_no_inference_node_times_out_naming_it():
    client = Node("lonely_runner")
    link = RosInferenceLink(client, "/nobody", timeout=lambda: 0.2)
    try:
        with pytest.raises(TimeoutError, match="No inference node is listening on /nobody/request"):
            link.infer(_request("r1"))
    finally:
        link.close()
        client.destroy_node()


def test_a_canceled_session_ends_its_waiting_request_and_refuses_later_ones():
    # Whether cancel lands before infer registers or while it waits, the
    # request raises at once instead of waiting out its 10 s timeout.
    client = Node("canceled_runner")
    link = RosInferenceLink(client, "/nobody", timeout=lambda: 10.0)
    raised = []

    def infer():
        try:
            link.infer(_request("r1", session="s1"))
        except InterruptedError as e:
            raised.append(e)

    waiting = threading.Thread(target=infer)
    try:
        waiting.start()
        link.cancel("s1")
        waiting.join(2.0)
        assert not waiting.is_alive(), "infer still waits after its session was canceled"
        with pytest.raises(InterruptedError, match="Session s1 was canceled while waiting for /nobody"):
            link.infer(_request("r2", session="s1"))
        assert len(raised) == 1
    finally:
        link.close()
        client.destroy_node()


def test_canceling_one_session_leaves_the_next_one_alone():
    client = Node("next_runner")
    link = RosInferenceLink(client, "/nobody", timeout=lambda: 0.2)
    try:
        link.cancel("old")
        with pytest.raises(TimeoutError, match="No inference node is listening on /nobody/request"):
            link.infer(_request("r1", session="new"))
    finally:
        link.close()
        client.destroy_node()


def _msg(request_id):
    return request_to_msg(_request(request_id))
