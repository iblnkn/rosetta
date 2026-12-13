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

"""A :class:`~rosetta.policies.inference.InferenceLink` over an inference node's topics.

The link publishes each request on ``<name>/request`` and matches replies
from ``<name>/reply`` by request id. It reads what the model is from the
node's latched ``<name>/capabilities``. ``name`` resolves like any topic name,
so a relative one (the default, ``inference``) lands in the runner's
namespace, next to the inference node a launch file starts beside it.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities
from rosetta_interfaces.msg import InferenceCapabilities as InferenceCapabilitiesMsg
from rosetta_interfaces.msg import InferenceReply as InferenceReplyMsg
from rosetta_interfaces.msg import InferenceRequest as InferenceRequestMsg
from rosetta_ros.inference_msgs import capabilities_from_msg, reply_from_msg, request_to_msg

REQUEST_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
"""Requests: reliable, keep the latest. A runner waits only on its newest request."""

SUBSCRIBER_POLL_SEC = 0.01

REPLY_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
"""Replies: reliable, and deep enough that a reply published right behind another isn't lost."""

CAPABILITIES_QOS = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)
"""Capabilities: latched, so a runner that starts after the model loaded still reads them."""


class RosInferenceLink:
    """Requests on ``<name>/request``, replies on ``<name>/reply``. Thread-safe.

    ``timeout`` gives the seconds to wait for a reply, on wall time. It is
    read at each request, so the host's parameter applies to the next run.
    """

    def __init__(self, node: Node, name: str, *, timeout: Callable[[], float]) -> None:
        self._node = node
        self._timeout = timeout
        self._lock = threading.Lock()
        self._waiting: dict[str, tuple[threading.Event, list, str]] = {}  # request id -> (done, reply, session)
        self._canceled_session: str | None = None
        self._pub = node.create_publisher(InferenceRequestMsg, f"{name}/request", REQUEST_QOS)
        self._sub = node.create_subscription(InferenceReplyMsg, f"{name}/reply", self._on_reply, REPLY_QOS)
        self._caps: ModelCapabilities | None = None
        self._caps_known = threading.Event()
        self._caps_sub = node.create_subscription(
            InferenceCapabilitiesMsg, f"{name}/capabilities", self._on_capabilities, CAPABILITIES_QOS
        )

    def capabilities(self) -> ModelCapabilities:
        """The latest capabilities the inference node latched, waiting up to the host's timeout."""
        timeout = float(self._timeout())
        if not self._caps_known.wait(timeout):
            raise TimeoutError(
                f"No capabilities on {self._caps_sub.topic_name} within {timeout:g} s: is the model loaded?"
            )
        return self._caps

    def _on_capabilities(self, msg: InferenceCapabilitiesMsg) -> None:
        self._caps = capabilities_from_msg(msg)
        self._caps_known.set()

    def infer(self, request: InferenceRequest) -> InferenceReply:
        """Publish ``request`` and wait up to the host's timeout for its reply."""
        timeout = float(self._timeout())
        deadline = time.monotonic() + timeout
        node = self._pub.topic_name.removesuffix("/request")
        canceled = InterruptedError(f"Session {request.session_id} was canceled while waiting for {node}")
        done, slot = threading.Event(), []
        with self._lock:
            # Checked under the lock cancel() takes, so a request is either
            # refused here or woken there: none slips between the two.
            if request.session_id == self._canceled_session:
                raise canceled
            self._waiting[request.request_id] = (done, slot, request.session_id)
        try:
            # A request published before the inference node subscribes is lost,
            # so wait for it, and say so if it never comes.
            while self._pub.get_subscription_count() == 0:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No inference node is listening on {self._pub.topic_name}")
                if done.wait(SUBSCRIBER_POLL_SEC):
                    raise canceled
            msg = request_to_msg(request)
            msg.stamp = self._node.get_clock().now().to_msg()
            self._pub.publish(msg)
            if not done.wait(max(0.0, deadline - time.monotonic())):
                raise TimeoutError(f"No reply from {node} within {timeout:g} s")
            if not slot:
                raise canceled
            return slot[0]
        finally:
            with self._lock:
                self._waiting.pop(request.request_id, None)

    def _on_reply(self, msg: InferenceReplyMsg) -> None:
        # A reply nobody waits for (it timed out, or answers another runner)
        # is dropped.
        with self._lock:
            waiter = self._waiting.get(msg.request_id)
        if waiter is not None:
            done, slot, _session = waiter
            slot.append(reply_from_msg(msg))
            done.set()

    def cancel(self, session_id: str) -> None:
        """End ``session_id``: its waiting :meth:`infer` and any later one raise ``InterruptedError``.

        A link serves one run at a time, so it remembers only the latest
        canceled session.
        """
        with self._lock:
            self._canceled_session = session_id
            waiting = [done for done, _slot, session in self._waiting.values() if session == session_id]
        for done in waiting:
            done.set()

    def close(self) -> None:
        """Destroy the publisher and subscription."""
        self._node.destroy_subscription(self._caps_sub)
        self._node.destroy_subscription(self._sub)
        self._node.destroy_publisher(self._pub)
