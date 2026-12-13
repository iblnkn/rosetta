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

"""The chunk policy runner: plays action chunks from a model that runs in its own process.

:class:`ChunkPolicyRunner` is the robot side of a policy run, for any
framework whose model answers an :class:`~.inference.InferenceRequest` with
a chunk of actions. It reads observation frames, asks the model for chunks
through the inference link its host provides (on ROS 2, ``inference_node``'s
topics), and publishes one action per tick at the contract's fps. It never
loads a model and imports no framework, so the robot needs only ``rosetta``.
Registered as ``chunk`` under ``rosetta.policy_runners``.

A :class:`~.chunking.ChunkScheduler` decides when to ask for the next
chunk, where a chunk joins the queue, and when a run must stop: a queue
that runs dry and stays dry past ``chunk.starvation_grace_s``. The queue's
settings are ``chunk.*`` parameters. The reply timeout is the host's: its
link raises ``TimeoutError`` when the model takes too long, and that ends
the run too.

Two threads share the work: the run thread ticks at the contract's fps,
publishes the next action and samples the observation, and a worker thread
sends requests and queues replies. The scheduler counts on the robot's
clock, the one the ticks run on, so a paused simulator pauses the refill
and the hold grace with it. Only the reply timeout is wall time: it is the
link's, and guards a hung process. A worker that fails for any other reason
ends the run with that reason.

Features go to the model under the contract's keys, which are the dataset's
feature names the checkpoint was trained on. The model checks them.

A reward classifier is the :class:`~.classifier_runner.ClassifierRunner`'s
job: one reward per tick, nothing to schedule.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Optional

from rosetta.contract.schema import Contract
from rosetta.contract.specs import iter_action_specs, iter_observation_specs
from rosetta.frames.layout import FrameLayout
from rosetta.frames.pacing import Ticks
from rosetta.frames.protocols import FrameIO, RobotClock
from rosetta.frames.recording import TaskSource

from .chunking import ChunkScheduler, Observation
from .inference import InferenceRequest
from .link_io import (
    check_answer,
    check_model,
    check_reply,
    declare_inference_node,
    model_features,
)
from .protocols import RunnerFeedback, RunnerResult

__all__ = ["ChunkPolicyRunner"]

WORKER_IDLE_SEC = 0.002
"""How long the worker sleeps when there is nothing to ask for."""
THREAD_JOIN_TIMEOUT_SEC = 2.0


class ChunkPolicyRunner:
    """PolicyRunner that plays action chunks from a model behind an inference link."""

    def __init__(self) -> None:
        self._host = None
        self._contract: Optional[Contract] = None
        self._link = None
        self._action_key = ""
        self._action_names: list[str] = []
        self._observations: dict[str, str] = {}  # observation key -> 'image' | 'numeric' | 'string'
        self._scheduler: Optional[ChunkScheduler] = None
        self._published = 0
        self._language: dict[str, str] = {}  # the text the model last predicted, this run
        self._run: Optional[_Run] = None  # the run in progress, which serves questions
        self._halt = threading.Event()

    # -------------------- Lifecycle --------------------

    def setup(self, host, contract: Contract) -> None:
        """Declare the chunking settings and open the link to the inference node."""
        self._host = host
        self._contract = contract

        layout = FrameLayout(list(iter_action_specs(contract)))
        if len(layout.keys) != 1:
            raise ValueError(
                f"A chunk policy predicts one action vector, and the contract has {len(layout.keys)} action keys: "
                f"{', '.join(layout.keys)}. Merge them into one key with several sources."
            )
        (self._action_key,) = layout.keys
        self._action_names = list(layout[self._action_key].names)
        observations = FrameLayout(list(iter_observation_specs(contract)))
        self._observations = {key: observations[key].category for key in observations.keys}

        host.declare(
            "chunk.refill_seconds",
            0.5,
            "Ask for the next chunk when this many seconds of actions are left (at least one measured round trip)",
        )
        host.declare(
            "chunk.starvation_grace_s",
            1.0,
            "How long the robot may hold, out of actions, before the run stops",
        )
        self._link = host.inference_link(declare_inference_node(host))

    def teardown(self) -> None:
        """Nothing to release: the host closes the link."""
        self._link = None

    # -------------------- Execution --------------------

    def run(self, frames: FrameIO, *, task: str, stop_event: threading.Event) -> RunnerResult:
        """Play chunks until ``stop_event`` is set or the run fails."""
        self._halt.clear()
        self._published = 0
        self._language = {}
        try:
            caps = self._link.capabilities()
        except TimeoutError as e:
            return RunnerResult(False, str(e))
        problem = check_model(caps, self._contract, self._host.logger)
        if problem:
            return RunnerResult(False, problem)
        self._warn_if_refill_outlasts_a_chunk(caps.execution_steps)
        scheduler = self._make_scheduler(frames.clock)
        self._scheduler = scheduler
        run = _Run(self, scheduler, frames, task, caps.query_kinds)
        self._run = run
        worker = threading.Thread(target=run.work, args=(self._halt,), name="chunk_inference", daemon=True)
        worker.start()
        holding = False
        failed = False
        try:
            ticks = Ticks(frames.clock, self._contract.fps, stop_event, self._halt)
            while ticks.wait():
                if scheduler.failure is not None:
                    failed = True  # before any stop: a stop that comes later doesn't hide it
                    break
                rows = scheduler.pop()  # row 0 plays now; a trajectory channel also takes the rest
                if rows is not None:
                    frames.publish_frame({self._action_key: rows})
                    self._published += 1
                if scheduler.holding and not holding:
                    frames.send_safety_action()  # out of actions: keep the robot where it is
                holding = scheduler.holding
                run.observe(frames.sample_frame())
        finally:
            self._halt.set()
            self._link.cancel(run._session)  # a request still awaiting its reply doesn't hold the run open
            worker.join(THREAD_JOIN_TIMEOUT_SEC)
            self._run = None
            run.close("The policy run ended")
        if failed:
            return RunnerResult(False, scheduler.failure)
        return RunnerResult(True, "Stopped")

    def ask(self, query_id: str, kind: str, text: str, answer: Callable[[str, str, str], None]) -> None:
        """Put a question to the model (see :class:`~.protocols.AnswersQueries`).

        Served by the run's worker between chunks, from the newest observation,
        so it never moves the robot or its queue and never overlaps a chunk
        request: the inference node keeps only the newest request waiting. A
        kind the model doesn't list in its ``query_kinds`` is refused here,
        without asking it.
        """
        run = self._run
        if run is None:
            answer(query_id, "", "No policy run is in progress")
            return
        run.ask((query_id, kind, text, answer))

    def request_stop(self) -> None:
        """End the tick loop and the worker, and the run's session on the link; ``run`` clears this on entry."""
        self._halt.set()
        run = self._run
        if run is not None:
            self._link.cancel(run._session)

    def feedback(self) -> RunnerFeedback:
        """Queued actions, actions published this run, and the text the model last predicted."""
        scheduler = self._scheduler
        if scheduler is None:
            return RunnerFeedback(0, self._published, language=dict(self._language))
        return RunnerFeedback(scheduler.qsize(), self._published, scheduler.last_turnaround, dict(self._language))

    # -------------------- Internals --------------------

    def _features(self, frame: dict) -> dict:
        return model_features(frame, self._observations)

    def _check(self, reply) -> str:
        return check_reply(reply, self._action_key, self._action_names)

    def _warn_if_refill_outlasts_a_chunk(self, steps: int) -> None:
        """A refill at or past a chunk's length (``steps`` ticks) asks for the next chunk as soon as one arrives."""
        refill = self._host.get("chunk.refill_seconds")
        if steps and refill >= steps / self._contract.fps:
            self._host.logger.warning(
                f"chunk.refill_seconds is {refill:g} s, and a chunk plays for {steps / self._contract.fps:g} s "
                f"({steps} steps at {self._contract.fps} fps): every chunk is asked for as soon as the last "
                "one arrives. Lower chunk.refill_seconds"
            )

    def _make_scheduler(self, clock: RobotClock) -> ChunkScheduler:
        get = self._host.get
        return ChunkScheduler(
            action_interval=1.0 / self._contract.fps,
            refill_seconds=get("chunk.refill_seconds"),
            starvation_grace_s=get("chunk.starvation_grace_s"),
            clock=lambda: clock.now_ns() / 1e9,
        )


class _Run:
    """One run's worker side, and the observation slot the tick loop fills.

    The tick loop samples the frame and stamps it with the actions played so
    far, in the same thread that pops actions. The worker takes the newest
    one when the scheduler wants a chunk.
    """

    def __init__(
        self,
        runner: ChunkPolicyRunner,
        scheduler: ChunkScheduler,
        frames: FrameIO,
        task: str,
        query_kinds: tuple[str, ...],
    ) -> None:
        self._runner = runner
        self._query_kinds = query_kinds
        self._scheduler = scheduler
        self._frames = frames
        # The goal's task, until a task channel brings one (the porter's rule).
        self._task = TaskSource(task)
        self._session = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._latest: tuple[Observation, dict] | None = None
        self._question: tuple[str, str, str, Callable[[str, str, str], None]] | None = None
        self._question_turn = False  # a chunk was delivered since the last question
        self._closed = False  # guarded by _lock: the run ended, and takes no more questions

    def observe(self, frame: dict) -> None:
        """Keep ``frame`` as the newest observation, dated now on the robot clock, and follow its task."""
        if "task" in frame:
            self._task.update(frame["task"])
        if not self._frames.warmed_up:
            return
        observation = self._scheduler.observe(self._scheduler.clock())
        with self._lock:
            self._latest = (observation, frame)

    def ask(self, question: tuple[str, str, str, Callable[[str, str, str], None]]) -> None:
        """Wait ``question`` for the worker; a question still waiting is superseded.

        Refused at once when the model doesn't answer its kind, or when the run
        has ended, so every question gets exactly one answer.
        """
        query_id, kind, _, answer = question
        if kind not in self._query_kinds:
            kinds = ", ".join(self._query_kinds) or "none"
            answer(query_id, "", f"The model answers no '{kind}' questions; the kinds it answers: {kinds}")
            return
        with self._lock:
            closed = self._closed
            older = None
            if not closed:
                older, self._question = self._question, question
        if closed:
            answer(query_id, "", "The policy run ended")
        elif older is not None:
            older[3](older[0], "", "Superseded by a newer question")

    def close(self, why: str) -> None:
        """Take no more questions, and answer the one still waiting with ``why``."""
        with self._lock:
            self._closed = True
            question, self._question = self._question, None
        if question is not None:
            question[3](question[0], "", why)

    def work(self, halt: threading.Event) -> None:
        """Send requests and queue replies until ``halt`` or a failure. Anything that goes wrong ends the run."""
        try:
            self._work(halt)
        except Exception as e:
            if not halt.is_set():
                self._scheduler.fail(f"The inference worker failed: {type(e).__name__}: {e}")

    def _work(self, halt: threading.Event) -> None:
        scheduler = self._scheduler
        while not halt.is_set() and scheduler.failure is None:
            wants_chunk = scheduler.wants_chunk()
            with self._lock:
                latest, self._latest = self._latest, None
                question = None
                # A question goes when no chunk is wanted, or right after a chunk
                # was delivered: it waits at most one chunk, and delays one by at
                # most one answer. Either way it is the only request in flight.
                if latest is not None and (not wants_chunk or self._question_turn):
                    question, self._question = self._question, None
            if question is not None:
                self._question_turn = False
                self._answer(question, latest[1])
                continue
            if latest is None or not wants_chunk:
                halt.wait(WORKER_IDLE_SEC)
                continue
            observation, frame = latest
            request = scheduler.request(observation)
            if request is None:
                continue
            try:
                reply = self._runner._link.infer(
                    InferenceRequest(
                        session_id=self._session,
                        request_id=request.request_id,
                        task=self._task.task,
                        features=self._runner._features(frame),
                        plan=request.plan,
                    )
                )
            except InterruptedError:
                return  # the run ended while the request waited
            except TimeoutError as e:
                if not halt.is_set():
                    scheduler.fail(str(e))
                return
            problem = self._runner._check(reply)
            if problem:
                scheduler.fail(problem)
                return
            scheduler.deliver(request, reply.actions, reply.execution_steps)
            self._question_turn = True
            if reply.language:
                self._runner._language = dict(reply.language)

    def _answer(self, question, frame: dict) -> None:
        """Put ``question`` to the model about ``frame`` and call back with its answer, whatever happens."""
        query_id, kind, text, answer = question
        try:
            reply = self._runner._link.infer(
                InferenceRequest(
                    session_id=self._session,
                    request_id=uuid.uuid4().hex,
                    task=self._task.task,
                    features=self._runner._features(frame),
                    query_kind=kind,
                    query_text=text,
                )
            )
        except Exception as e:
            answer(query_id, "", str(e) if isinstance(e, TimeoutError) else f"{type(e).__name__}: {e}")
            return
        problem = check_answer(reply, kind)
        answer(query_id, "" if problem else reply.language[kind], problem)
