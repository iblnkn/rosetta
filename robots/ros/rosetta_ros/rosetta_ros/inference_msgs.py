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

"""Core's inference request and reply to and from their ROS 2 messages.

The transport carries what the runner sends, without a codec. The chunk
runner sends every numeric feature as a 1-D float32 vector and every image as
a 3-D array (:mod:`rosetta.policies.link_io`), so a 3-D array is an image and
travels as ``sensor_msgs/Image`` with the encoding its dtype and channel
count give (``mono8``, ``rgb8`` or ``rgba8`` for uint8, ``32FC1`` for a
float32 depth map), and a 1-D array travels in the request's vectors. The model gets back exactly the arrays the runner
sent. Anything else is refused here. Device arrays are copied to the host;
nothing crosses the topics in device memory yet.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from diagnostic_msgs.msg import KeyValue
from sensor_msgs.msg import Image

from rosetta.arrays import to_host
from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities, Plan
from rosetta_interfaces.msg import InferenceCapabilities as InferenceCapabilitiesMsg
from rosetta_interfaces.msg import InferenceReply as InferenceReplyMsg
from rosetta_interfaces.msg import InferenceRequest as InferenceRequestMsg

IMAGE_ENCODINGS: dict[tuple[str, int], str] = {
    ("uint8", 1): "mono8",
    ("uint8", 3): "rgb8",
    ("uint8", 4): "rgba8",
    ("float32", 1): "32FC1",
}
"""The ``sensor_msgs/Image`` encoding of an image, by its dtype and channel count."""
_ARRAY_FORM = {encoding: form for form, encoding in IMAGE_ENCODINGS.items()}


def _image_msg(key: str, array: np.ndarray) -> Image:
    h, w, c = array.shape
    encoding = IMAGE_ENCODINGS.get((array.dtype.name, c))
    if encoding is None:
        raise ValueError(
            f"Feature {key} is a {c}-channel {array.dtype} image; the request carries "
            f"{', '.join(f'{d} x{n}' for d, n in IMAGE_ENCODINGS)}"
        )
    return Image(
        height=h, width=w, encoding=encoding, step=w * c * array.itemsize, data=np.ascontiguousarray(array).tobytes()
    )


def _image_array(key: str, image: Image) -> np.ndarray:
    form = _ARRAY_FORM.get(image.encoding)
    if form is None:
        raise ValueError(
            f"Feature {key} arrived as a {image.encoding!r} image; the request carries {sorted(_ARRAY_FORM)}"
        )
    dtype, channels = np.dtype(form[0]), form[1]
    h, w = int(image.height), int(image.width)
    expected = h * w * channels * dtype.itemsize
    if int(image.step) != w * channels * dtype.itemsize or len(image.data) != expected:
        raise ValueError(f"Feature {key}: a {h}x{w} {image.encoding} image has {expected} bytes, not {len(image.data)}")
    return np.frombuffer(bytes(image.data), dtype=dtype).reshape(h, w, channels).copy()


def request_to_msg(request: InferenceRequest) -> InferenceRequestMsg:
    """Pack ``request``, copying device arrays to the host."""
    msg = InferenceRequestMsg(
        session_id=request.session_id,
        request_id=request.request_id,
        task=request.task,
        query_kind=request.query_kind,
        query_text=request.query_text,
    )
    vectors = []
    for key, value in request.features.items():
        array = np.asarray(to_host(value))
        if array.ndim == 3:
            msg.image_keys.append(key)
            msg.images.append(_image_msg(key, array))
        elif array.ndim == 1:
            msg.vector_keys.append(key)
            msg.vector_sizes.append(array.size)
            vectors.append(np.asarray(array, dtype=np.float32).ravel())
        else:
            raise ValueError(
                f"Feature {key} is {array.dtype} with shape {array.shape}; the request carries 1-D vectors "
                f"and (height, width, channels) images"
            )
    if vectors:
        msg.vector_values = np.concatenate(vectors).tolist()
    if request.plan is not None:
        remaining = np.ascontiguousarray(to_host(request.plan.remaining), dtype=np.float32)
        msg.plan_reply_id = request.plan.reply_id
        msg.plan_played = request.plan.played
        msg.plan_rows = remaining.shape[0]
        msg.plan_remaining = remaining.ravel().tolist()
        msg.plan_delay = request.plan.delay
    return msg


def request_from_msg(msg: InferenceRequestMsg) -> InferenceRequest:
    """Unpack ``msg``: images as HWC at the dtype and channels their encoding names, vectors as 1-D float32."""
    features: dict[str, Any] = {}
    for key, image in zip(msg.image_keys, msg.images, strict=True):
        features[key] = _image_array(key, image)
    values = np.asarray(msg.vector_values, dtype=np.float32)
    if len(msg.vector_keys) != len(msg.vector_sizes) or sum(msg.vector_sizes) != values.size:
        raise ValueError(
            f"InferenceRequest vectors don't add up: {len(msg.vector_keys)} keys, {len(msg.vector_sizes)} sizes "
            f"totalling {sum(msg.vector_sizes)}, {values.size} values"
        )
    start = 0
    for key, size in zip(msg.vector_keys, msg.vector_sizes, strict=True):
        features[key] = values[start : start + size].copy()
        start += size
    plan = None
    if msg.plan_reply_id:
        remaining = np.asarray(msg.plan_remaining, dtype=np.float32).reshape(msg.plan_rows, -1)
        plan = Plan(msg.plan_reply_id, msg.plan_played, remaining, msg.plan_delay)
    return InferenceRequest(
        session_id=msg.session_id,
        request_id=msg.request_id,
        task=msg.task,
        features=features,
        plan=plan,
        query_kind=msg.query_kind,
        query_text=msg.query_text,
    )


def reply_to_msg(reply: InferenceReply) -> InferenceReplyMsg:
    """Pack ``reply``. A failed reply carries only its id and error."""
    msg = InferenceReplyMsg(request_id=reply.request_id, error=reply.error)
    if reply.error:
        return msg
    actions = np.ascontiguousarray(reply.actions, dtype=np.float32)
    msg.steps, msg.action_dim = actions.shape
    msg.execution_steps = reply.execution_steps
    msg.actions = actions.ravel().tolist()
    msg.language = [KeyValue(key=style, value=text) for style, text in reply.language.items()]
    return msg


def reply_from_msg(msg: InferenceReplyMsg) -> InferenceReply:
    """Unpack ``msg`` into ``(steps, action_dim)`` float32 actions."""
    if msg.error:
        return InferenceReply(
            request_id=msg.request_id, actions=np.zeros((0, 0), np.float32), execution_steps=0, error=msg.error
        )
    actions = np.asarray(msg.actions, dtype=np.float32).reshape(msg.steps, msg.action_dim)
    return InferenceReply(
        request_id=msg.request_id,
        actions=actions,
        execution_steps=msg.execution_steps,
        language={kv.key: kv.value for kv in msg.language},
    )


_CAPABILITY_FIELDS = ("description", "observation_frames", "execution_steps", "language", "contract")


def capabilities_to_msg(caps: ModelCapabilities) -> InferenceCapabilitiesMsg:
    """``caps`` as the message an inference node latches on ``~/capabilities``."""
    msg = InferenceCapabilitiesMsg(**{name: getattr(caps, name) for name in _CAPABILITY_FIELDS})
    msg.query_kinds = list(caps.query_kinds)
    return msg


def capabilities_from_msg(msg: InferenceCapabilitiesMsg) -> ModelCapabilities:
    """The :class:`~rosetta.policies.inference.ModelCapabilities` ``msg`` carries."""
    return ModelCapabilities(
        **{name: getattr(msg, name) for name in _CAPABILITY_FIELDS}, query_kinds=tuple(msg.query_kinds)
    )
