# Copyright 2026 Isaac Blankenau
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

"""StarVLAPolicyModel against a fake starVLA policy server.

What inference_node relies on: the model connects at setup and reports the
server's chunk size, sends each request as one starVLA example (images in
the checkpoint's order, the task, the state when asked), returns the
server's chunk in robot units, and raises with the server's reason when it
can't answer.
"""

import subprocess
import sys
import time

import numpy as np
import pytest

# The model's client needs websockets, which pixi installs and rosdep can't
# (see package.xml): docs/installation.md installs it with apt.
pytest.importorskip("websockets", reason="starvla_rosetta needs websockets")

from fake_server import FakeServer

from rosetta.policies.inference import InferenceRequest
from rosetta.policies.protocols import PolicyModel
from starvla_rosetta.model import StarVLAPolicyModel


class Host:
    def __init__(self, **values):
        self.values = values
        self.logged = []
        self.logger = self

    def declare(self, name, default, description="", read_only=False):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]

    def info(self, msg):
        self.logged.append(msg)

    warning = error = info


@pytest.fixture
def server():
    server = FakeServer()
    yield server
    server.close()


@pytest.fixture
def connect(server):
    models = []

    def make(**settings):
        model = StarVLAPolicyModel()
        model.setup(Host(**{"server.port": server.port, **settings}))
        models.append(model)
        return model

    yield make
    for model in models:
        model.teardown()


def _request(imu=None, features=None, **extra):
    base = {
        "observation.images.wrist": np.full((8, 8, 3), 1, np.uint8),
        "observation.images.static": np.full((8, 8, 3), 2, np.uint8),
        "observation.state": np.array([0.5, -0.5], np.float32),
    }
    if imu is not None:
        base["observation.imu"] = imu
    return InferenceRequest("s", "r1", "put the cube in the bowl", {**base, **(features or {})}, **extra)


def test_the_model_is_a_policy_model():
    assert isinstance(StarVLAPolicyModel(), PolicyModel)


def test_the_model_reports_the_servers_chunk_size(connect):
    caps = connect().capabilities()
    assert (caps.observation_frames, caps.execution_steps, caps.contract) == (1, 4, "")
    assert "/ckpt/libero" in caps.description


ROSETTA_METADATA = {
    "action_chunk_size": 4,
    "rosetta_contract": "fps: 10\n",
    "rosetta_image_keys": ["observation.images.static", "observation.images.wrist"],
    "rosetta_state_keys": ["observation.state", "observation.imu"],
    "rosetta_state_dim": 3,
}


def test_a_rosetta_server_says_what_to_send_and_the_contract_to_check(connect, server):
    server.metadata = ROSETTA_METADATA
    model = connect()
    assert model.capabilities().contract == "fps: 10\n"
    model.predict(_request(imu=np.array([7.0], np.float32)))
    (example,) = server.requests[0]["examples"]
    assert [int(image[0, 0, 0]) for image in example["image"]] == [2, 1]
    np.testing.assert_array_equal(example["state"], [[0.5, -0.5, 7.0]])


def test_a_state_of_another_width_than_the_checkpoints_is_refused(connect, server):
    server.metadata = {**ROSETTA_METADATA, "rosetta_state_keys": ["observation.state"]}
    with pytest.raises(ValueError, match="observation.state give 2 values; the checkpoint takes a state of 3"):
        connect().predict(_request())


def test_a_request_goes_as_one_example_and_the_chunk_comes_back(connect, server):
    reply = connect().predict(_request())
    (sent,) = server.requests
    (example,) = sent["examples"]
    assert [int(image[0, 0, 0]) for image in example["image"]] == [1, 2]  # the request's order
    assert example["lang"] == "put the cube in the bowl"
    assert "state" not in example
    assert sent["unnorm_key"] is None
    assert (reply.request_id, reply.execution_steps, reply.actions.dtype) == ("r1", 4, np.float32)
    np.testing.assert_array_equal(reply.actions, np.ones((4, 2)))


def test_images_go_in_the_checkpoints_order_and_the_state_when_asked(connect, server):
    model = connect(
        **{
            "model.image_keys": "observation.images.static, observation.images.wrist",
            "model.state_keys": "observation.state",
        }
    )
    model.predict(_request())
    (example,) = server.requests[0]["examples"]
    assert [int(image[0, 0, 0]) for image in example["image"]] == [2, 1]
    np.testing.assert_array_equal(example["state"], [[0.5, -0.5]])


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param({"status": "error", "error": {"message": "CUDA out of memory"}}, "CUDA out of memory", id="error"),
        pytest.param("Traceback (most recent call last): boom", "handler failed", id="traceback"),
        pytest.param(
            {"status": "ok", "data": {"actions": np.ones((4, 2))}}, r"\(batch, steps, action_dim\)", id="shape"
        ),
    ],
)
def test_a_reply_without_a_chunk_raises_with_the_servers_reason(connect, server, answer, reason):
    server.reply = lambda request: answer
    with pytest.raises((ValueError, RuntimeError), match=reason):
        connect().predict(_request())


def test_a_question_is_refused():
    with pytest.raises(ValueError, match="answers no questions"):
        StarVLAPolicyModel().predict(_request(query_kind="vqa", query_text="how many?"))


def test_no_server_fails_setup_naming_where_it_looked():
    model = StarVLAPolicyModel()
    with pytest.raises(TimeoutError, match=r"ws://127.0.0.1:9 within 0.5 s"):
        model.setup(Host(**{"server.port": 9, "server.connect_timeout_s": 0.5}))


def test_the_model_imports_neither_starvla_nor_torch_nor_ros():
    code = "import sys, starvla_rosetta.model; print(sorted({'torch', 'starVLA', 'rclpy'} & set(sys.modules)))"
    assert (
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
    )


def test_a_depth_image_is_refused(connect):
    with pytest.raises(ValueError, match=r"starVLA takes RGB images, and observation.images.depth is float32"):
        connect(**{"model.image_keys": "observation.images.depth"}).predict(
            _request(features={"observation.images.depth": np.zeros((8, 8, 1), np.float32)})
        )


def test_a_server_that_closed_the_connection_is_asked_again_on_a_new_one(connect, server):
    # starVLA's server closes the connection after a handler failure.
    answers = iter(["Traceback (most recent call last): boom"])
    server.reply = lambda request: next(answers, {"status": "ok", "data": {"actions": np.ones((1, 4, 2))}})
    model = connect()
    with pytest.raises(RuntimeError, match="handler failed"):
        model.predict(_request())
    model.predict(_request())
    assert server.connections == 2


def test_a_reply_that_comes_after_its_timeout_never_answers_the_next_request(connect, server):
    # Each reply carries the number of its request. The first arrives late:
    # read on the same connection, it would be taken as the second's.
    def numbered(request):
        if not server.requests[1:]:
            time.sleep(0.45)
        return {"status": "ok", "data": {"actions": np.full((1, 4, 2), len(server.requests))}}

    server.reply = numbered
    model = connect(**{"server.reply_timeout_s": 0.3})
    with pytest.raises(TimeoutError):
        model.predict(_request())
    np.testing.assert_array_equal(model.predict(_request()).actions, np.full((4, 2), 2))
