# Copyright 2026 Isaac Blankenau
# Portions copyright (c) StarVLA Team, MIT License: the msgpack-numpy packing
# and the websocket client follow starVLA's (commit 312fac8)
# deployment/model_server/tools/msgpack_numpy.py and websocket_policy_client.py,
# whose msgpack_numpy is adapted from msgpack-numpy (copyright (c) 2013-2022,
# Lev E. Givon, BSD 3-Clause License). Both notices are in the repository's
# NOTICE file.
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

"""starVLA's policy-server protocol, without starVLA.

starVLA serves a policy on a plain websocket (openpi's protocol): binary
msgpack frames, with numpy arrays packed as maps under bytes keys
(``b"__ndarray__"``, ``b"data"``, ``b"dtype"``, ``b"shape"``). The server
sends one metadata frame when a client connects, then answers each request
frame with one reply. A reply is ``{"status": "ok", "data": {"actions":
(batch, T, action_dim)}, ...}``, or ``{"status": "error", "error":
{"message": ...}}``; a failure in the server's handler comes back as a text
frame holding its traceback.
"""

from __future__ import annotations

import contextlib
import functools
import time
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client
from websockets.exceptions import InvalidHandshake

__all__ = ["Connection", "ServerError", "connect", "packb", "unpackb"]

RETRY_SEC = 0.5
"""Pause between connection attempts while the server comes up."""


class ServerError(RuntimeError):
    """The server answered a request with an error."""


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"starVLA's protocol carries no {obj.dtype} arrays")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class Connection:
    """One open connection to a starVLA policy server, and the metadata it sent."""

    def __init__(self, ws, metadata: dict, held: contextlib.ExitStack) -> None:
        self._ws = ws
        self.metadata = metadata
        self._held = held

    def request(self, payload: dict, *, timeout: float) -> dict:
        """Send ``payload`` and return the server's reply, raising :class:`ServerError` for an error reply."""
        self._ws.send(packb(payload))
        reply = self._ws.recv(timeout=timeout)
        if isinstance(reply, str):
            raise ServerError(f"the server's handler failed:\n{reply}")
        reply = unpackb(reply)
        if not isinstance(reply, dict) or reply.get("status") == "error" or reply.get("ok") is False:
            raise ServerError(_error_message(reply))
        return reply

    def close(self) -> None:
        self._held.close()


def connect(host: str, port: int, *, timeout: float) -> Connection:
    """Connect to the server at ``host:port``, retrying until ``timeout`` seconds pass, and read its metadata."""
    uri = f"ws://{host}:{port}"
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        held = contextlib.ExitStack()
        try:
            ws = held.enter_context(
                websockets.sync.client.connect(
                    uri,
                    compression=None,
                    max_size=None,
                    open_timeout=max(left, 0.1),
                    proxy=None,
                    # The server answers no ping while it infers.
                    ping_interval=None,
                )
            )
            return Connection(ws, unpackb(ws.recv(timeout=max(deadline - time.monotonic(), 0.1))), held)
        except (OSError, TimeoutError, InvalidHandshake) as e:
            held.close()
            if time.monotonic() + RETRY_SEC >= deadline:
                raise TimeoutError(f"No starVLA policy server at {uri} within {timeout:g} s ({e})") from None
            time.sleep(RETRY_SEC)
        except BaseException:
            held.close()
            raise


def _error_message(reply: Any) -> str:
    if isinstance(reply, dict):
        error = reply.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if error:
            return str(error)
    return f"unexpected reply {reply!r}"
