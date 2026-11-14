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
        )

    def reset(self):
        self.resets += 1

    def capabilities(self):
        return ModelCapabilities(prediction_steps=3, execution_steps=2, description="state x 3")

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


def test_a_runner_that_starts_after_the_model_loaded_reads_what_it_is(rig):
    _, link, _ = rig  # the link subscribed after configure published
    caps = link.capabilities()
    assert (caps.framework, caps.prediction_steps, caps.execution_steps) == ("lerobot", 3, 2)
    assert caps.description == "lerobot: state x 3"
    assert caps.contract == ""  # no checkpoint directory, so no contract to send


class HubModel(FakeModel):
    """A model whose checkpoint is a Hub id: it reports the contract from the snapshot it resolved."""

    def capabilities(self):
        return dataclasses.replace(super().capabilities(), contract=CONTRACT)


def test_the_contract_a_model_reports_is_sent_for_a_hub_checkpoint(monkeypatch):
    monkeypatch.setattr(node_mod, "load_policy_model", lambda name: HubModel())
    server = InferenceNode(parameter_overrides=[Parameter("pretrained_name_or_path", value="user/repo")])
    try:
        assert server.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert server._capabilities("lerobot").contract == CONTRACT
    finally:
        server.trigger_shutdown()


def test_the_capabilities_carry_the_checkpoints_contract(monkeypatch, tmp_path):
    (tmp_path / "rosetta_contract.yaml").write_text(CONTRACT)
    monkeypatch.setattr(node_mod, "load_policy_model", lambda name: FakeModel())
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
        assert caps.checkpoint == str(tmp_path)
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


def test_no_inference_node_times_out_naming_it():
    client = Node("lonely_runner")
    link = RosInferenceLink(client, "/nobody", timeout=lambda: 0.2)
    try:
        with pytest.raises(TimeoutError, match="No inference node is listening on /nobody/request"):
            link.infer(_request("r1"))
    finally:
        link.close()
        client.destroy_node()


def _msg(request_id):
    return request_to_msg(_request(request_id))
