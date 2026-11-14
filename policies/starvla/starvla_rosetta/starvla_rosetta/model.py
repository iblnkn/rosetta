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

"""A starVLA policy server as a rosetta :class:`~rosetta.policies.protocols.PolicyModel`.

Registered as ``starvla`` under ``rosetta.policy_models``, so
``inference_node`` loads it with ``framework: starvla``. The model is a
client: starVLA's own policy server runs the checkpoint, and this sends it
each request's images, task and (optionally) state, and returns its chunk.
Nothing here imports starVLA or torch.

Each request becomes one starVLA example: ``image``, the request's images in
``model.image_keys`` order (all of them, in the request's order, when empty),
as HWC uint8 RGB at the size the contract resized them to; ``lang``, the
task; and ``state``, the vector under ``model.state_key``, ``(1, dim)``,
when that is set. The server's actions are already in robot units (it
unnormalizes with ``server.unnorm_key``'s stats) and the whole chunk is
played.

Experimental: written against the protocol in starVLA's source and tested
against a fake server, not yet run against a real checkpoint. Unverified:
whether a checkpoint trained with state accepts it as ``(1, dim)``, the
dtype of the actions a real server returns, and ``model.use_ddim`` /
``model.num_ddim_steps``, which earlier starVLA servers read.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rosetta.arrays import to_host
from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities

from .wire import Connection, connect

__all__ = ["StarVLAPolicyModel"]

IMAGE_PREFIX = "observation.images."


class StarVLAPolicyModel:
    """Asks a starVLA policy server for each chunk."""

    def __init__(self) -> None:
        self._connection: Connection | None = None
        self._server: tuple[str, int, float] = ("", 0, 0.0)
        self._settings: dict[str, Any] = {}
        self._description = ""
        self._chunk = 0

    def setup(self, host) -> None:
        """Declare the settings, then connect to the server and read its metadata."""
        _p = host.declare
        _p("server.host", "127.0.0.1", "Host of the starVLA policy server", True)
        _p("server.port", 10093, "Port of the starVLA policy server", True)
        _p("server.connect_timeout_s", 30.0, "How long to wait for the server at configure", True)
        _p("server.reply_timeout_s", 60.0, "How long to wait for each reply", True)
        _p("server.unnorm_key", "", "The dataset stats the server unnormalizes actions with. Empty: its default", True)
        _p(
            "model.image_keys",
            "",
            "Comma-separated image keys, in the order the checkpoint takes its images. Empty: the request's order",
            True,
        )
        _p("model.state_key", "", "The request vector to send as the state. Empty: send none", True)
        _p("model.use_ddim", True, "Ask the server for DDIM sampling", True)
        _p("model.num_ddim_steps", 10, "DDIM denoising steps", True)
        self._settings = {
            name: host.get(name)
            for name in (
                "server.reply_timeout_s",
                "server.unnorm_key",
                "model.image_keys",
                "model.state_key",
                "model.use_ddim",
                "model.num_ddim_steps",
            )
        }
        address = f"{host.get('server.host')}:{host.get('server.port')}"
        self._server = (
            host.get("server.host"),
            int(host.get("server.port")),
            float(host.get("server.connect_timeout_s")),
        )
        self._connection = self._connect()
        metadata = self._connection.metadata
        self._chunk = int(metadata.get("action_chunk_size") or 0)
        self._description = f"starVLA {metadata.get('ckpt_path', '')} at {address}, chunks of {self._chunk}"
        trained_size = metadata.get("training_obs_image_size")
        if trained_size:
            host.logger.info(
                f"The checkpoint was trained on {trained_size} images; the contract's resize should give that size"
            )

    def capabilities(self) -> ModelCapabilities:
        """One observation frame, the server's chunk size, no language."""
        return ModelCapabilities(
            prediction_steps=self._chunk, execution_steps=self._chunk, description=self._description
        )

    def predict(self, request: InferenceRequest) -> InferenceReply:
        """Ask the server for a chunk from ``request``'s images, task and state."""
        if request.query_kind:
            raise ValueError("A starVLA policy answers no questions")
        settings = self._settings
        example: dict[str, Any] = {
            "image": [
                np.ascontiguousarray(to_host(request.features[key]), np.uint8) for key in self._image_keys(request)
            ],
            "lang": request.task,
        }
        if settings["model.state_key"]:
            state = to_host(request.features[settings["model.state_key"]])
            example["state"] = np.asarray(state, np.float32).reshape(1, -1)
        if self._connection is None:
            self._connection = self._connect()
        try:
            reply = self._connection.request(
                {
                    "examples": [example],
                    "unnorm_key": settings["server.unnorm_key"] or None,
                    "use_ddim": bool(settings["model.use_ddim"]),
                    "num_ddim_steps": int(settings["model.num_ddim_steps"]),
                },
                timeout=float(settings["server.reply_timeout_s"]),
            )
        except TimeoutError:
            # The reply still comes, and on this connection it would answer
            # the next request. The next request opens a new one.
            connection, self._connection = self._connection, None
            connection.close()
            raise
        data = reply.get("data")
        actions = np.asarray(data.get("actions") if isinstance(data, dict) else None)
        if actions.ndim != 3 or actions.shape[0] < 1:
            raise ValueError(f"The server's actions should be (batch, steps, action_dim), not {actions.shape}")
        chunk = np.ascontiguousarray(actions[0], np.float32)
        return InferenceReply(request_id=request.request_id, actions=chunk, execution_steps=len(chunk))

    def reset(self) -> None:
        """Nothing to clear: the server keeps no state between requests."""

    def teardown(self) -> None:
        """Close the connection."""
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def _connect(self) -> Connection:
        host, port, timeout = self._server
        return connect(host, port, timeout=timeout)

    def _image_keys(self, request: InferenceRequest) -> list[str]:
        named = [key.strip() for key in self._settings["model.image_keys"].split(",") if key.strip()]
        if named:
            missing = [key for key in named if key not in request.features]
            if missing:
                raise ValueError(f"model.image_keys names {missing}, which the request doesn't carry")
            return named
        return [key for key in request.features if key.startswith(IMAGE_PREFIX)]
