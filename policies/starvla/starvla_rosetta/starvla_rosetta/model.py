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

Each request becomes one starVLA example: ``image``, the request's RGB
images as HWC uint8 at the size the contract resized them to; ``lang``, the
task; and ``state``, the request's state vectors joined, ``(1, dim)``. The
server's actions are already in robot units (it unnormalizes with
``server.unnorm_key``'s stats) and the whole chunk is played.

Which images and which state, in which order, is what the server says when
the model connects: ``rosetta-starvla-serve`` sends the contract keys the
checkpoint was trained on, and the contract itself, which the runner checks
the frames against. ``model.image_keys`` and ``model.state_keys`` set them
for a server that says nothing (starVLA's own, serving a checkpoint trained
elsewhere): without them, every image in the request's order and no state.

A connection that drops is opened again, and the request sent once more.
A reply that times out drops the connection, since its late reply would
answer the next request. Keepalive pings are off: the server answers
nothing while it infers.

Experimental: tested against a fake server, and run once against a real
checkpoint (``starvla_dataset_rosetta``'s README says how).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from websockets.exceptions import ConnectionClosed

from rosetta.arrays import to_host
from rosetta.contract.naming import IMAGE_KEY_PREFIX
from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities

from .wire import Connection, connect

__all__ = ["StarVLAPolicyModel"]


class StarVLAPolicyModel:
    """Asks a starVLA policy server for each chunk."""

    def __init__(self) -> None:
        self._connection: Connection | None = None
        self._server: tuple[str, int, float] = ("", 0, 0.0)
        self._settings: dict[str, Any] = {}
        self._description = ""
        self._chunk = 0
        self._contract = ""
        self._image_keys: list[str] = []
        self._state_keys: list[str] = []
        self._state_dim = 0

    def setup(self, host) -> None:
        """Declare the settings, then connect to the server and read its metadata."""
        _p = host.declare
        _p("server.host", "127.0.0.1", "Host of the starVLA policy server", True)
        _p("server.port", 10093, "Port of the starVLA policy server", True)
        _p("server.connect_timeout_s", 30.0, "How long to wait for the server at configure", True)
        _p(
            "server.reply_timeout_s",
            5.0,
            "How long to wait for each reply. At most the runner's inference_timeout_s, which ends the run",
            True,
        )
        _p("server.unnorm_key", "", "The dataset stats the server unnormalizes actions with. Empty: its default", True)
        _p(
            "model.image_keys",
            "",
            "Comma-separated image keys, in the order the checkpoint takes them. Empty: the server's, else every "
            "image in the request's order",
            True,
        )
        _p(
            "model.state_keys",
            "",
            "Comma-separated vector keys joined into the state, in order. Empty: the server's, else none",
            True,
        )
        self._settings = {
            name: host.get(name)
            for name in ("server.reply_timeout_s", "server.unnorm_key", "model.image_keys", "model.state_keys")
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
        self._contract = str(metadata.get("rosetta_contract") or "")
        self._image_keys = _keys(self._settings["model.image_keys"]) or list(metadata.get("rosetta_image_keys") or [])
        self._state_keys = _keys(self._settings["model.state_keys"]) or list(metadata.get("rosetta_state_keys") or [])
        self._state_dim = int(metadata.get("rosetta_state_dim") or 0)

    def capabilities(self) -> ModelCapabilities:
        """One observation frame, the server's chunk size, and the contract the server says it was trained on."""
        return ModelCapabilities(execution_steps=self._chunk, contract=self._contract, description=self._description)

    def predict(self, request: InferenceRequest) -> InferenceReply:
        """Ask the server for a chunk from ``request``'s images, task and state."""
        if request.query_kind:
            raise ValueError("A starVLA policy answers no questions")
        settings = self._settings
        example: dict[str, Any] = {"image": self._images(request), "lang": request.task}
        if self._state_keys:
            example["state"] = self._state(request)
        payload = {"examples": [example], "unnorm_key": settings["server.unnorm_key"] or None}
        timeout = float(settings["server.reply_timeout_s"])
        try:
            reply = self._ask(payload, timeout)
        except TimeoutError:
            # Before OSError, its base. The reply still comes, and on this
            # connection it would answer the next request. The next request
            # opens a new one.
            self._drop()
            raise
        except (ConnectionClosed, OSError):
            # The server went away (restarted, or closed after a handler
            # failure): the request was never answered, so ask once more.
            self._drop()
            reply = self._ask(payload, timeout)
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
        self._drop()

    def _connect(self) -> Connection:
        host, port, timeout = self._server
        return connect(host, port, timeout=timeout)

    def _ask(self, payload: dict, timeout: float) -> dict:
        if self._connection is None:
            self._connection = self._connect()
        return self._connection.request(payload, timeout=timeout)

    def _drop(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def _images(self, request: InferenceRequest) -> list[np.ndarray]:
        keys = self._image_keys or [key for key in request.features if key.startswith(IMAGE_KEY_PREFIX)]
        _require(request, keys, "images")
        images = []
        for key in keys:
            image = to_host(request.features[key])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"starVLA takes RGB images, and {key} is {image.dtype} {tuple(image.shape)}")
            images.append(np.ascontiguousarray(image))
        return images

    def _state(self, request: InferenceRequest) -> np.ndarray:
        _require(request, self._state_keys, "state")
        state = np.concatenate(
            [np.asarray(to_host(request.features[key]), np.float32).reshape(-1) for key in self._state_keys]
        ).reshape(1, -1)
        if self._state_dim and state.shape[1] != self._state_dim:
            raise ValueError(
                f"{', '.join(self._state_keys)} give {state.shape[1]} values; the checkpoint takes a state of "
                f"{self._state_dim}"
            )
        return state


def _keys(setting: str) -> list[str]:
    return [key.strip() for key in setting.split(",") if key.strip()]


def _require(request: InferenceRequest, keys: list[str], what: str) -> None:
    missing = [key for key in keys if key not in request.features]
    if missing:
        raise ValueError(f"The checkpoint's {what} come from {', '.join(missing)}, which the request doesn't carry")
