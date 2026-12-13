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

"""Inference as its own job: a policy model that turns one observation into actions.

A :class:`~.protocols.PolicyRunner` runs on the robot side. When its
framework runs the model somewhere else, it asks for actions through an
:class:`InferenceLink` the host hands it, with an :class:`InferenceRequest`,
and gets an :class:`InferenceReply` back. On the other end a host loads a
:class:`~.protocols.PolicyModel` by name and answers each request with it. The ROS 2
hosts are ``policy_runner_node`` and ``inference_node``, joined by a topic
pair, but nothing here knows that.

The request carries what a model needs and nothing about the robot: the
observation under the contract's keys, the task, and the
:class:`Plan` the robot is still playing, in robot units, for a model that
continues a plan rather than starting over (real-time chunking). The reply
carries a chunk of actions. Scheduling (when to ask, how a chunk joins the
queue, deadlines) is the runner's, so a model answers one request at a time
and keeps no clock. A model that needs its own earlier output in its own
space keeps it itself, per session, and finds its place by the plan's
``reply_id`` and ``played``.

Array values may be numpy or device arrays (anything with ``__dlpack__``),
as frame values may be. A host decides whether a device array crosses its
transport as one or is copied to the host first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

__all__ = ["InferenceLink", "InferenceReply", "InferenceRequest", "ModelCapabilities", "Plan"]


@dataclass(frozen=True)
class Plan:
    """What the robot was going to play from the moment the request's observation was taken.

    ``reply_id`` is the ``request_id`` of the reply whose actions are
    queued, ``played`` how many rows of that reply had played by the
    observation, ``remaining`` the rest of its rows, ``(n, action_dim)``
    float32 in robot units as the robot plays them, and ``delay`` how many
    of them will have played by the time the reply to this request lands.
    The reply's row 0 lines up with ``remaining[0]``: the robot skips the
    rows that played meanwhile, so a model that continues the plan keeps
    rows up to ``delay`` as they are.
    """

    reply_id: str
    played: int
    remaining: np.ndarray
    delay: int


@dataclass(frozen=True)
class InferenceRequest:
    """One observation to predict actions from.

    ``session_id`` names the run the request belongs to. A model keeps state
    across the requests of one session (an action queue, a cached state) and
    resets it when the session changes, so two runs never share it.
    ``request_id`` is echoed in the reply.

    ``features`` maps the framework's feature names to arrays. ``plan`` is
    what the robot is still playing, or ``None`` when its queue is empty; a
    model that predicts a fresh chunk ignores it.

    A request with ``query_kind`` asks the model a question about the
    observation instead of asking for actions: ``query_text`` is the
    question, the reply has no actions, and the answer is its
    ``language[query_kind]``. The kinds are the framework's (LeRobot's
    ``"vqa"`` and ``"next_subtask"``). Empty on an ordinary request.
    """

    session_id: str
    request_id: str
    task: str
    features: dict[str, Any]
    plan: Plan | None = None
    query_kind: str = ""
    query_text: str = ""


@dataclass(frozen=True)
class InferenceReply:
    """The actions predicted for one :class:`InferenceRequest`.

    ``actions`` is ``(steps, action_dim)`` float32 in robot units, in the
    order the framework names its action components. The first
    ``execution_steps`` rows are the ones to play. ``language`` is the text
    a model predicted beside the actions, by annotation style (LeRobot's
    ``subtask``, ``plan``, ``memory``), and is empty for a model that predicts
    none. ``error`` is empty unless the request failed, and then says why.
    """

    request_id: str
    actions: np.ndarray
    execution_steps: int
    language: dict[str, str] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class ModelCapabilities:
    """What a loaded model is and takes, for the runner that drives it.

    ``observation_frames`` is the frames each request should carry, the
    current one included. Rosetta sends one, so a runner refuses a model
    that asks for more. ``execution_steps`` is the rows of each chunk the
    robot plays (0 when unknown). ``query_kinds`` names the questions it
    answers, in the model's own words (LeRobot's ``vqa`` and
    ``next_subtask``); a runner refuses any other kind.
    ``contract`` is the text of the contract the model was trained on, empty
    when none was stored with it; a model that resolves its checkpoint
    reports it. A runner whose contract gives other frames refuses to run,
    and one that names the values otherwise warns. ``description`` names
    the model for the run's log: the framework, the checkpoint, whatever
    helps a person see what is running.
    """

    observation_frames: int = 1
    execution_steps: int = 0
    query_kinds: tuple[str, ...] = ()
    contract: str = ""
    description: str = ""


@runtime_checkable
class InferenceLink(Protocol):
    """How a runner reaches the model that answers its requests.

    A host builds one per model it can reach (``RunnerHost.inference_link``).
    Thread-safe: a runner calls it from its own worker thread.
    """

    def infer(self, request: InferenceRequest) -> InferenceReply:
        """Send ``request`` and block until its reply arrives.

        Raises ``TimeoutError`` when no reply arrives within the link's own
        timeout, which the host sets. A reply whose ``error`` is set is
        returned, not raised.
        """
        ...

    def capabilities(self) -> ModelCapabilities:
        """What the model behind the link is and takes, once it is loaded.

        Raises ``TimeoutError`` when none is known within the link's own
        timeout.
        """
        ...

    def cancel(self, session_id: str) -> None:
        """End a session: its ``infer`` calls waiting now, and any it sends later, raise ``InterruptedError``.

        A runner calls it from ``request_stop`` and when its run ends, so a
        request still waiting for its reply doesn't hold a stopped run open.
        Other sessions are unaffected, so a late cancel can't touch the next
        run, which has a session of its own.
        """
        ...
