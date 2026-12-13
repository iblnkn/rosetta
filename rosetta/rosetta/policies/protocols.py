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

"""The protocols a policy runner and a policy model implement.

:class:`PolicyRunner` drives a policy against a live robot, through the
:class:`RunnerHost` its node provides, and reports through the value types
here. See :mod:`rosetta.policies` for how a package registers one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import threading

    from rosetta.contract.schema import Contract

    from ..frames.protocols import FrameIO
    from .inference import InferenceLink, InferenceReply, InferenceRequest, ModelCapabilities

__all__ = ["AnswersQueries", "ModelHost", "PolicyModel", "PolicyRunner", "RunnerFeedback", "RunnerHost", "RunnerResult"]

# =============================================================================
# Runner value types
# =============================================================================


@dataclass(frozen=True, slots=True)
class RunnerFeedback:
    """Progress snapshot a :class:`PolicyRunner` emits during execution.

    Keeps the host's feedback message separate from runner internals. The
    counters must stay non-negative: hosts may carry them as unsigned fields
    (the ROS 2 host uses ``uint32``). ``inference_s`` is how long the last
    request to the model took to answer, in seconds, or 0 before the first
    reply. ``language`` is the text the model last predicted beside its
    actions, by annotation style (see :class:`~.inference.InferenceReply`),
    and empty when it predicts none.
    """

    queue_depth: int = 0
    published_actions: int = 0
    inference_s: float = 0.0
    language: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunnerResult:
    """Terminal outcome of a :meth:`PolicyRunner.run` call.

    ``success`` means the run terminated without error. A run ended by a
    host-requested stop is a *successful* run (conventional ``message``:
    ``"Stopped"``), as is one whose control loop finished naturally
    (``"Completed"``). Reserve ``success=False`` for actual failures
    (connect errors, inference errors, ...).

    The host maps this onto the action result's ``termination_reason``
    (see ``PolicyRunnerNode._run``): ``success=True`` becomes whichever stop
    reason the node recorded, or ``"completed"`` when nobody asked it to stop;
    ``success=False`` becomes ``"error"``. A runner never needs to know why it
    was stopped -- only that it was.
    """

    success: bool
    message: str = ""


# =============================================================================
# Protocols
# =============================================================================


class ModelHost(Protocol):
    """What a :class:`PolicyModel` or a :class:`PolicyRunner` gets from the process hosting it: settings and a logger.

    Each declares the settings it reads, with a default, then reads them by
    name. The host decides where values come from: the ROS 2 hosts
    (``rosetta_ros``) map them onto node parameters, so launch files and
    params files set them. A host declares the settings it owns before
    ``setup``, and the plugin reads those and declares its own.
    :meth:`declare` is a no-op for a name that exists, so a second setup
    after a cleanup is clean too. Deliberately not ``runtime_checkable``: it
    exists for type checking, not isinstance dispatch.
    """

    def declare(self, name: str, default: Any, description: str = "", read_only: bool = False) -> None:
        """Declare setting ``name`` with ``default``, unless it is already declared."""
        ...

    def get(self, name: str) -> Any:
        """The current value of declared setting ``name``."""
        ...

    @property
    def logger(self) -> Any:
        """A logger with ``debug``, ``info``, ``warning`` and ``error`` methods."""
        ...


class RunnerHost(ModelHost, Protocol):
    """What a :class:`PolicyRunner` gets from its host: a :class:`ModelHost` that also links to models.

    ``policy_runner_node`` declares ``contract_path`` and
    ``pretrained_name_or_path`` before :meth:`PolicyRunner.setup`.
    """

    def inference_link(self, name: str) -> InferenceLink:
        """A link to the model the host knows as ``name``.

        For a runner whose model runs elsewhere. The ROS 2 host takes
        ``name`` as the inference node's name and talks to it over topics.
        """
        ...


@runtime_checkable
class PolicyRunner(Protocol):
    """Drives a policy against a live robot's :class:`~rosetta.frames.protocols.FrameIO`.

    All framework specifics (server/checkpoint params, control-loop strategy)
    live here so the hosting node stays framework-agnostic. The node calls
    :meth:`setup` once (the runner declares and reads its own settings on the host),
    then :meth:`run` per goal. The node polls :meth:`feedback` on its own
    cadence. To stop a run it BOTH sets the run's ``stop_event`` AND calls
    :meth:`request_stop` — see those docstrings for why both exist.

    Threading: :meth:`feedback` and :meth:`request_stop` are called from
    other threads while :meth:`run` blocks; implementations must make those
    two safe against a concurrent ``run()``.

    Each ``run()`` owns whatever execution model the framework needs. Core's
    chunk runner schedules action chunks from a model it reaches through
    :meth:`RunnerHost.inference_link`; its classifier runner asks for one
    reward per tick; a framework's own runner may run its own loop.

    A runner publishes the contract's ``actions`` unless it says otherwise:
    one whose output is the ``rewards`` section carries a class attribute
    ``output = "rewards"``, and the host publishes those channels in place of
    the actions. Not a protocol member, so a fake needs no attribute.
    """

    def setup(self, host: RunnerHost, contract: Contract) -> None:
        """Declare and read runner settings on ``host`` and prepare to run.

        Called after the contract is loaded (e.g. in the ROS 2 node's configure
        transition). May run again after a cleanup -> configure lifecycle
        cycle; :meth:`RunnerHost.declare` is a no-op for names that exist, so
        neither a second pass nor a host-declared setting conflicts.
        """
        ...

    def run(
        self,
        frames: FrameIO,
        *,
        task: str,
        stop_event: threading.Event,
    ) -> RunnerResult:
        """Execute the policy until ``stop_event`` is set or it finishes (blocks).

        ``stop_event`` is the cooperative stop signal every control loop must
        poll; the host pairs it with :meth:`request_stop` to unblock any
        blocking I/O. A run ended this way returns a *successful*
        :class:`RunnerResult` (see its docstring).
        """
        ...

    def feedback(self) -> RunnerFeedback:
        """Current progress snapshot (the node publishes this on its own cadence)."""
        ...

    def request_stop(self) -> None:
        """Best-effort unblock of an in-progress :meth:`run`.

        Hosts call this alongside setting ``stop_event`` (never instead of
        it) so a run blocked in I/O (a socket ``recv``, a gRPC stream) still
        observes the stop promptly. May be called while no run is active
        (e.g. a late cancel); any state it latches must be cleared by
        :meth:`run` on entry, so a stray idle-time call cannot poison the
        next run.
        """
        ...

    def teardown(self) -> None:
        """Release any framework resources the runner holds."""
        ...


@runtime_checkable
class AnswersQueries(Protocol):
    """A :class:`PolicyRunner` that can put a question to its model during a run.

    A host offers this to its clients when the runner has it (LeRobot's
    ``/vqa`` and ``/autosteer`` questions, for a model with a text head).
    """

    def ask(self, query_id: str, kind: str, text: str, answer: Callable[[str, str, str], None]) -> None:
        """Put ``text`` to the model as a question of ``kind``, about the current observation.

        Returns at once. The runner calls ``answer(query_id, answer_text,
        error)`` later, from its own thread, exactly once: with the answer,
        or with an empty answer and why there is none (no run in progress, a
        newer question took its place, the model failed or can't answer).
        A question never moves the robot or its queue of actions.
        """
        ...


@runtime_checkable
class PolicyModel(Protocol):
    """A trained model that answers :class:`~.inference.InferenceRequest` s.

    A host calls :meth:`setup` once (load and warm the model), then
    :meth:`predict` per request, one at a time, and :meth:`reset` before the
    first request of a new session.
    """

    def setup(self, host: ModelHost) -> None:
        """Declare and read settings on ``host``, then load the model.

        May run again after a cleanup and configure cycle;
        ``ModelHost.declare`` is a no-op for names that exist.
        """
        ...

    def predict(self, request: InferenceRequest) -> InferenceReply:
        """Predict actions for ``request``. Raise for a request it can't serve."""
        ...

    def capabilities(self) -> ModelCapabilities:
        """What the loaded model is and takes. Valid after :meth:`setup`.

        The model says all of it, the contract stored with the checkpoint
        included: the inference node holds no contract of its own.
        """
        ...

    def reset(self) -> None:
        """Clear any state kept from earlier requests."""
        ...

    def teardown(self) -> None:
        """Release what :meth:`setup` loaded."""
        ...
