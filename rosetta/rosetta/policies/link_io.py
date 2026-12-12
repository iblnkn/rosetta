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

"""What a runner sends its model, and what it accepts back.

The chunk runner and the classifier runner both reach a model through an
:class:`~.inference.InferenceLink`. They send the same features and refuse
the same replies, so the rules live here once.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..arrays import to_host
from ..contract.schema import parse_contract
from ..contract.sidecar import frame_digest, frame_name_changes
from ..errors import ContractValidationError

__all__ = [
    "INFERENCE_NODE_DEFAULT",
    "check_answer",
    "check_model",
    "check_reply",
    "declare_inference_node",
    "model_features",
]

INFERENCE_NODE_DEFAULT = "inference"
"""The inference node a runner asks, unless its ``inference_node`` setting says otherwise."""


def declare_inference_node(host) -> str:
    """Declare the ``inference_node`` setting on ``host`` and return its value."""
    host.declare(
        "inference_node",
        INFERENCE_NODE_DEFAULT,
        "The inference node to ask for actions. A relative name resolves in this node's namespace",
        True,
    )
    return host.get("inference_node")


def model_features(frame: dict, categories: dict[str, str]) -> dict[str, Any]:
    """The frame as model features: images as they are, numbers as float32 vectors on the host.

    ``categories`` maps each observation key to its category. String keys
    don't travel; a checkpoint that wants one says so by name. A number in
    device memory is copied to the host first.
    """
    features = {}
    for key, category in categories.items():
        if category == "image":
            features[key] = frame[key]
        elif category == "numeric":
            features[key] = np.asarray(to_host(frame[key]), dtype=np.float32).ravel()
    return features


def check_model(caps, contract, logger) -> str:
    """Why the model whose capabilities are ``caps`` can't run on ``contract``, or empty; logs what it is.

    A model that asks for more than one observation frame is refused (Rosetta
    sends one), and so is one trained on a contract that gives other frames
    (:func:`~rosetta.contract.sidecar.frame_digest`). A model trained on a
    contract that names the values otherwise runs, with a warning per key
    (:func:`~rosetta.contract.sidecar.frame_name_changes`): another robot's
    joints are named otherwise, but so is an effort where the model learned a
    position. A model whose capabilities don't arrive in the link's timeout
    is refused with the link's reason.
    """
    logger.info(f"Running {caps.description or 'a model that describes nothing'}")
    if caps.observation_frames > 1:
        return f"The model asks for {caps.observation_frames} observation frames per request; Rosetta sends one"
    if not caps.contract:
        return ""
    try:
        # Compared, never run: its inline codec modules aren't imported here.
        trained = parse_contract(caps.contract, source="the contract the model was trained on", import_codecs=False)
    except ContractValidationError as e:
        return f"The contract the model was trained on can't be read here: {e}"
    if frame_digest(trained) != frame_digest(contract):
        return (
            "The model was trained on a contract that gives it other frames than this one: the fps, or a "
            "stream's key, dtype, shape or apply differs"
        )
    for change in frame_name_changes(trained, contract):
        logger.warning(change)
    return ""


def check_reply(reply, key: str, names: list[str]) -> str:
    """Why ``reply`` can't be played on the contract's ``key``, or empty."""
    if reply.error:
        return f"Inference failed: {reply.error}"
    width = reply.actions.shape[1] if reply.actions.ndim == 2 else None
    if width != len(names):
        return (
            f"The model's actions are {tuple(reply.actions.shape)}, but the contract's {key} has "
            f"{len(names)} components: {', '.join(names)}"
        )
    return ""


def check_answer(reply, kind: str) -> str:
    """Why ``reply`` doesn't answer a question of ``kind``, or empty."""
    if reply.error:
        return f"Inference failed: {reply.error}"
    if reply.actions.size:
        return "The model answered a question with actions"
    if not reply.language.get(kind):
        return f"The model's reply carries no '{kind}' answer"
    return ""
