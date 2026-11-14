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

"""The transport carries the runner's arrays unchanged, and a reply's actions and predicted text.

No codec sits between the runner and the model: a 3-D uint8 array of 1, 3 or
4 channels comes back as it went, a 1-D array comes back as float32, and
anything else is refused with its shape named.
"""

import numpy as np
import pytest

from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities
from rosetta_ros.inference_msgs import (
    capabilities_from_msg,
    capabilities_to_msg,
    reply_from_msg,
    reply_to_msg,
    request_from_msg,
    request_to_msg,
)


def _round_trip(features):
    return request_from_msg(request_to_msg(InferenceRequest("s", "r1", "pick", features))).features


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_a_uint8_image_round_trips_at_its_channel_count(channels):
    rng = np.random.default_rng(channels)
    image = rng.integers(0, 256, (4, 5, channels), dtype=np.uint8)
    (back,) = _round_trip({"observation.images.cam": image}).values()
    assert back.dtype == np.uint8 and back.shape == (4, 5, channels)
    np.testing.assert_array_equal(back, image)


def test_a_float32_depth_map_round_trips_as_32fc1():
    depth = np.linspace(0.2, 4.0, 20, dtype=np.float32).reshape(4, 5, 1)
    msg = request_to_msg(InferenceRequest("s", "r1", "", {"observation.images.depth": depth}))
    assert msg.images[0].encoding == "32FC1"
    (back,) = _round_trip({"observation.images.depth": depth}).values()
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, depth)


def test_a_vector_round_trips_as_float32():
    back = _round_trip({"observation.state": np.array([1.0, -2.5, 3.25], dtype=np.float64)})
    assert back["observation.state"].dtype == np.float32
    assert back["observation.state"].tolist() == [1.0, -2.5, 3.25]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.zeros((2, 3), np.float32), id="2-D float32"),
        pytest.param(np.zeros((4, 5, 2), np.float32), id="2-channel float32"),
        pytest.param(np.zeros((4, 5, 2), np.uint8), id="2-channel uint8"),
    ],
)
def test_an_array_the_transport_does_not_carry_is_refused_by_name(value):
    with pytest.raises(ValueError, match="observation.odd"):
        request_to_msg(InferenceRequest("s", "r1", "", {"observation.odd": value}))


@pytest.mark.parametrize("language", [{}, {"subtask": "grasp the cube", "plan": "grasp, lift, place"}])
def test_a_reply_round_trips_its_actions_and_predicted_text_by_style(language):
    actions = np.arange(6, dtype=np.float32).reshape(3, 2)
    reply = reply_from_msg(reply_to_msg(InferenceReply("r1", actions, 2, language=language)))
    np.testing.assert_array_equal(reply.actions, actions)
    assert (reply.execution_steps, reply.language) == (2, language)


def test_a_question_round_trips_with_its_kind_and_text():
    request = InferenceRequest("s", "r1", "pick", {}, query_kind="vqa", query_text="how many cubes are left?")
    back = request_from_msg(request_to_msg(request))
    assert (back.query_kind, back.query_text) == ("vqa", "how many cubes are left?")


def test_the_query_kinds_are_lerobots():
    query_kind = pytest.importorskip("lerobot.inference.contracts").QueryKind
    from rosetta_interfaces.msg import InferenceRequest as RequestMsg
    from rosetta_interfaces.msg import PolicyQuery

    lerobot = {kind.value for kind in query_kind}
    for message in (RequestMsg, PolicyQuery):
        assert {getattr(message, n) for n in dir(message) if n.startswith("QUERY_")} == lerobot


def test_capabilities_round_trip_whole():
    caps = ModelCapabilities(
        observation_frames=1,
        execution_steps=50,
        language=True,
        query_kinds=("vqa", "next_subtask"),
        contract="robot_type: test\n",
        description="lerobot org/model: 50 steps per chunk",
    )
    assert capabilities_from_msg(capabilities_to_msg(caps)) == caps
