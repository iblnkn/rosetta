#!/usr/bin/env python3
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

"""
InferenceNode: runs a trained model, one request at a time.

The node has one job. It loads a :class:`~rosetta.policies.protocols.PolicyModel` by
name from the ``framework`` parameter (e.g. ``lerobot``) at configure, then
answers each ``InferenceRequest`` on ``~/request`` with an ``InferenceReply``
on ``~/reply``. It has no contract and no robot topics: the policy runner
that sends the requests owns the robot side. The node imports no framework.

Requests are served one at a time, newest first: a request that arrives
while the model is busy replaces any request still waiting, as a runner only
ever waits on its latest, and the one it replaces is answered at once with
an error. A request from a new session resets the model before it is
served, so state never carries from one run into the next. A request the
node can't serve because it isn't active, on arrival or by the time its
prediction finishes, is answered with an error naming the node's state, so
the runner fails at once rather than at its reply timeout.

Usage:
    ros2 run rosetta_ros inference_node --ros-args -p pretrained_name_or_path:=<checkpoint>
"""

from __future__ import annotations

import dataclasses
import threading
import traceback

import numpy as np
from rcl_interfaces.msg import ParameterDescriptor

from rosetta.policies.inference import InferenceReply, ModelCapabilities
from rosetta.policies.protocols import PolicyModel
from rosetta.policies.registry import load_policy_model
from rosetta_interfaces.msg import InferenceCapabilities as InferenceCapabilitiesMsg
from rosetta_interfaces.msg import InferenceReply as InferenceReplyMsg
from rosetta_interfaces.msg import InferenceRequest as InferenceRequestMsg
from rosetta_ros.inference_link import CAPABILITIES_QOS, REPLY_QOS, REQUEST_QOS
from rosetta_ros.inference_msgs import capabilities_to_msg, reply_to_msg, request_from_msg
from rosetta_ros.lifecycle import lifecycle_state_label, spin_lifecycle_node
from rosetta_ros.rosetta_lifecycle_node import RosettaLifecycleNode
from rosetta_ros.runner_host import RosRunnerHost


class InferenceNode(RosettaLifecycleNode):
    """Serves a :class:`~rosetta.policies.protocols.PolicyModel` on ``~/request`` and ``~/reply``."""

    def __init__(self, **kwargs):
        super().__init__("inference", **kwargs)
        self.declare_parameter(
            "framework",
            "lerobot",
            ParameterDescriptor(description="Policy model to load, by its rosetta.policy_models name", read_only=True),
        )
        # Declared here, not only by the model, so a launch file can set it
        # before configure whatever the framework.
        self.declare_parameter(
            "pretrained_name_or_path",
            "",
            ParameterDescriptor(description="Checkpoint to load: a local path or a Hub repo id", read_only=True),
        )

        self._model: PolicyModel | None = None
        self._host: RosRunnerHost | None = None
        self._request_sub = None
        self._reply_pub = None
        self._caps_pub = None
        self._worker: threading.Thread | None = None
        self._pending = threading.Condition()
        self._next: InferenceRequestMsg | None = None  # guarded by _pending
        self._closing = False  # guarded by _pending
        self._session: str | None = None  # worker thread only

        self.get_logger().info("Node created (unconfigured)")

    # -------------------- Lifecycle hooks --------------------

    def setup(self) -> None:
        framework = self.get_parameter("framework").value
        model = load_policy_model(framework)
        # Assign before setup(), so on_error's teardown reaches a half-set-up model.
        self._model = model
        self._host = RosRunnerHost(self)
        model.setup(self._host)

        # Not a lifecycle publisher: an inactive node still answers, with an error naming its state.
        self._reply_pub = self.create_publisher(InferenceReplyMsg, "~/reply", REPLY_QOS)
        # Latched from configure on, so a runner reads what is loaded whenever it starts.
        self._caps_pub = self.create_publisher(InferenceCapabilitiesMsg, "~/capabilities", CAPABILITIES_QOS)
        self._caps_pub.publish(capabilities_to_msg(self._capabilities(framework)))
        self._request_sub = self.create_subscription(InferenceRequestMsg, "~/request", self._on_request, REQUEST_QOS)
        with self._pending:
            self._closing, self._next = False, None
        self._session = None
        self._worker = threading.Thread(target=self._serve, name="inference", daemon=True)
        self._worker.start()
        self.get_logger().info(f"Configured: framework={framework}, serving {self.resolve_topic_name('~/request')}")

    def teardown(self) -> None:
        """Stop serving, then release the model. Tolerates partial state."""
        with self._pending:
            self._closing = True
            self._pending.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout=self.STOP_WORK_TIMEOUT_SEC)
            if worker.is_alive():
                # Mid-predict: the model can't be released under it.
                self.get_logger().warning("Waiting for the model to finish a request before releasing it")
                worker.join()
        if self._request_sub is not None:
            self.destroy_subscription(self._request_sub)
            self._request_sub = None
        if self._reply_pub is not None:
            self.destroy_publisher(self._reply_pub)
            self._reply_pub = None
        if self._caps_pub is not None:
            self.destroy_publisher(self._caps_pub)
            self._caps_pub = None
        model, self._model = self._model, None
        host, self._host = self._host, None
        try:
            if model is not None:
                model.teardown()
        finally:
            if host is not None:
                host.close()

    def _capabilities(self, framework: str) -> ModelCapabilities:
        """The model's capabilities, its description led by the framework and checkpoint this node loaded.

        The contract is the model's to report: it resolves the checkpoint (a
        Hub id to its snapshot) and reads the contract stored with it.
        """
        pretrained = self.get_parameter("pretrained_name_or_path").value
        caps = self._model.capabilities()
        return dataclasses.replace(
            caps, description=f"{' '.join(filter(None, (framework, pretrained)))}: {caps.description}"
        )

    # -------------------- Serving --------------------

    def _on_request(self, msg: InferenceRequestMsg) -> None:
        if not self.is_active:
            self._refuse(msg.request_id, self._not_active())
            return
        with self._pending:
            # Newest wins: a runner waits only on its latest request.
            replaced, self._next = self._next, msg
            self._pending.notify()
        if replaced is not None:
            self._refuse(replaced.request_id, f"superseded by request {msg.request_id} before the model took it")

    def _not_active(self) -> str:
        return f"the inference node is {lifecycle_state_label(self)}, not active"

    def _refuse(self, request_id: str, error: str) -> None:
        """Answer ``request_id`` with ``error`` at once, without the model."""
        self.get_logger().warning(f"Inference request {request_id} refused: {error}", throttle_duration_sec=5.0)
        self._reply_pub.publish(reply_to_msg(_failed(request_id, error)))

    def _serve(self) -> None:
        while True:
            with self._pending:
                while self._next is None and not self._closing:
                    self._pending.wait()
                if self._closing:
                    return
                msg, self._next = self._next, None
            try:
                self._publish(msg, self._answer(msg))
            except Exception:
                # The worker is the node's only server: log, and keep serving.
                self.get_logger().error(
                    f"Inference request {msg.request_id} went unanswered:\n{traceback.format_exc()}"
                )

    def _publish(self, msg: InferenceRequestMsg, reply: InferenceReply) -> None:
        try:
            out = reply_to_msg(reply)
        except Exception as e:
            self.get_logger().error(f"Inference reply {msg.request_id} can't be sent: {type(e).__name__}: {e}")
            out = reply_to_msg(_failed(msg.request_id, f"{type(e).__name__}: {e}"))
        self._reply_pub.publish(out)

    def _answer(self, msg: InferenceRequestMsg) -> InferenceReply:
        """The model's reply to ``msg``, or one carrying the error that stopped it.

        A node that is no longer active by the time the model answers sends
        the error instead: a deactivated node doesn't drive a robot.
        """
        if not self.is_active:
            return _failed(msg.request_id, self._not_active())
        try:
            request = request_from_msg(msg)
            if request.session_id != self._session:
                self._model.reset()
                self._session = request.session_id
            reply = self._model.predict(request)
        except Exception as e:
            self.get_logger().error(f"Inference request {msg.request_id} failed: {type(e).__name__}: {e}")
            return _failed(msg.request_id, f"{type(e).__name__}: {e}")
        if not self.is_active:
            return _failed(msg.request_id, self._not_active())
        if reply.request_id != msg.request_id:
            # The id is the link's to match on, whatever the model put there.
            reply = dataclasses.replace(reply, request_id=msg.request_id)
        return reply


def _failed(request_id: str, error: str) -> InferenceReply:
    return InferenceReply(request_id=request_id, actions=np.zeros((0, 0), np.float32), execution_steps=0, error=error)


def main(args=None) -> int:
    return spin_lifecycle_node(InferenceNode, args=args)


if __name__ == "__main__":
    raise SystemExit(main())
