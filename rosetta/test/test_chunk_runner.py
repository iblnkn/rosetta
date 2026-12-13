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

"""ChunkPolicyRunner playing chunks from a fake inference link, on the real ChunkScheduler.

The robot is a fake FrameIO on the wall clock and the model a fake link that
answers each request with a chunk. What a run promises: actions play one per
tick and the next chunk is asked for before the queue runs dry; a model that
doesn't answer, or answers with an error, ends the run with an error and the
robot held; a stop ends it cleanly; each run is its own session. The runner
is what ``policy_runner_node`` loads as ``chunk``, with no framework
installed.
"""

import sys
import threading
import time

import numpy as np
import pytest

from rosetta.contract.schema import parse_contract
from rosetta.frames.protocols import FrameIO
from rosetta.policies.chunk_runner import THREAD_JOIN_TIMEOUT_SEC, ChunkPolicyRunner
from rosetta.policies.inference import InferenceLink, InferenceReply, ModelCapabilities
from rosetta.policies.protocols import PolicyRunner

FPS = 100
CHUNK = 10
CONTRACT = f"""
robot_type: test
robot_interface: fake
fps: {FPS}
observations:
  observation.state:
    channel: {{topic: /joint_states, type: fake/Vector}}
    align: {{strategy: hold, timeline: arrival}}
    select: [j1, j2]
actions:
  action:
    channel: {{topic: /cmd, type: fake/Vector}}
    align: {{strategy: hold, timeline: arrival}}
    select: [j1, j2]
"""
REWARDS = """rewards:
  reward:
    channel: {topic: /reward, type: fake/Data, dtype: float32}
    align: {strategy: hold, timeline: arrival}
"""


class Clock:
    simulated = False

    def now_ns(self):
        return time.monotonic_ns()


class Frames:
    """A robot whose state reads [1, 2]; records what the runner sends it."""

    def __init__(self, **extra):
        self.clock = Clock()
        self.warmed_up = True
        self.published: list[np.ndarray] = []
        self.published_rows: list[np.ndarray] = []
        self.safety_actions = 0
        self.events: list[str] = []  # "act" and "hold", in order
        self.extra = extra

    def sample_frame(self, *, fill_missing=True):
        return {"observation.state": np.array([1.0, 2.0]), **self.extra}

    def publish_frame(self, action_frame):
        rows = np.atleast_2d(action_frame["action"])
        self.published.append(rows[0])  # the action played this tick
        self.published_rows.append(rows)
        self.events.append("act")
        return action_frame

    def send_safety_action(self):
        self.safety_actions += 1
        self.events.append("hold")

    def reset_state(self):
        pass


class Link:
    """Answers request n with CHUNK actions [n, step]; ``answer`` swaps the behaviour.

    Owns its reply timeout, as the host's link does.
    """

    def __init__(self, timeout=0.5):
        self.requests = []
        self.answer = self._chunk
        self.timeout = timeout
        self.in_flight = 0
        self.overlapped = False  # a request sent while another awaited its reply
        self.caps = ModelCapabilities(description="a fake model", query_kinds=("vqa", "next_subtask"))
        self.caps_asked = 0
        self.canceled = threading.Event()  # set by cancel(), for an answer that waits on it
        self.canceled_sessions = []

    def capabilities(self):
        self.caps_asked += 1
        return self.caps

    def infer(self, request):
        self.requests.append(request)
        self.in_flight += 1
        self.overlapped |= self.in_flight > 1
        try:
            if request.query_kind:
                return InferenceReply(
                    request.request_id,
                    np.zeros((0, 2), np.float32),
                    0,
                    language={request.query_kind: f"answer to {request.query_text}"},
                )
            return self.answer(request, self.timeout)
        finally:
            self.in_flight -= 1

    def cancel(self, session_id):
        self.canceled_sessions.append(session_id)
        self.canceled.set()

    def _chunk(self, request, timeout):
        n = len(self.requests)
        actions = np.stack([np.full(CHUNK, n, np.float32), np.arange(CHUNK, dtype=np.float32)], axis=1)
        return InferenceReply(request_id=request.request_id, actions=actions, execution_steps=CHUNK)


class Host:
    def __init__(self, link, **values):
        self.values = dict(values)
        self.link = link
        self.linked_to = None
        self.logged: list[str] = []

    def declare(self, name, default, description="", read_only=False):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]

    @property
    def logger(self):
        return self

    def info(self, msg):
        self.logged.append(msg)

    warning = error = info

    def inference_link(self, name):
        self.linked_to = name
        return self.link


def test_the_fakes_and_the_runner_implement_their_protocols():
    assert isinstance(Frames(), FrameIO)
    assert isinstance(Link(), InferenceLink)
    assert isinstance(ChunkPolicyRunner(), PolicyRunner)


@pytest.fixture
def rig(fake_interface):
    link = Link()
    host = Host(link, **{"chunk.starvation_grace_s": 0.2})
    runner = ChunkPolicyRunner()
    runner.setup(host, parse_contract(CONTRACT))
    return runner, link, host, Frames()


def _run_until(runner, frames, done, timeout=5.0):
    """Run in a thread until ``done()`` holds, then stop it. Returns the run's result."""
    stop = threading.Event()
    result = []
    thread = threading.Thread(target=lambda: result.append(runner.run(frames, task="pick", stop_event=stop)))
    thread.start()
    deadline = time.monotonic() + timeout
    while not done() and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.005)
    stop.set()
    runner.request_stop()
    thread.join(timeout)
    assert not thread.is_alive(), "the run did not end"
    return result[0]


def test_the_runner_reaches_the_inference_node_its_parameter_names(rig):
    _, _, host, _ = rig
    assert host.linked_to == "inference"


def test_actions_play_one_per_tick_and_the_next_chunk_comes_before_the_queue_runs_dry(rig):
    runner, link, _, frames = rig

    result = _run_until(runner, frames, lambda: len(frames.published) >= 3 * CHUNK)

    assert result.success, result.message
    # Requests carry the frame under its contract key, as float32.
    np.testing.assert_array_equal(link.requests[0].features["observation.state"], np.float32([1, 2]))
    assert link.requests[0].task == "pick"
    # No gap: the robot never held, and every chunk's first action played.
    assert frames.safety_actions == 0
    assert len(link.requests) >= 3
    played = np.stack(frames.published)
    assert {float(x) for x in played[:, 0]} >= {1.0, 2.0, 3.0}
    # Each request after the first carries the plan still playing: the previous reply, in robot units.
    assert link.requests[0].plan is None
    assert link.requests[1].plan.reply_id == link.requests[0].request_id
    assert link.requests[1].plan.remaining.shape[1] == 2


def test_each_tick_also_hands_the_robot_the_rows_planned_after_the_one_it_plays(rig):
    # A trajectory channel publishes them, so its controller plays the chunk on its own clock.
    runner, _, _, frames = rig

    result = _run_until(runner, frames, lambda: len(frames.published) >= 2 * CHUNK)

    assert result.success, result.message
    assert frames.published_rows[0].tolist() == [[1.0, float(step)] for step in range(CHUNK)]
    for rows in frames.published_rows:
        chunk, first = rows[0]
        assert rows.tolist() == [[chunk, first + i] for i in range(len(rows))]  # the rest of its chunk, in order


def test_the_run_names_the_model_it_drives(rig):
    runner, link, host, frames = rig
    link.caps = ModelCapabilities(description="act on cuda: 100 steps per chunk")
    _run_until(runner, frames, lambda: frames.published)
    assert "Running act on cuda: 100 steps per chunk" in host.logged


@pytest.mark.parametrize(
    ("caps", "refusal"),
    [
        pytest.param(ModelCapabilities(observation_frames=3), "asks for 3 observation frames", id="history"),
        pytest.param(
            ModelCapabilities(contract=CONTRACT.replace(f"fps: {FPS}", f"fps: {FPS + 1}")),
            "other frames",
            id="contract",
        ),
    ],
)
def test_a_model_the_run_cannot_serve_ends_it_before_anything_moves(rig, caps, refusal):
    runner, link, _, frames = rig
    link.caps = caps
    result = _run_until(runner, frames, lambda: False, timeout=1.0)
    assert not result.success and refusal in result.message
    assert link.requests == [] and frames.published == []


@pytest.mark.parametrize(("execution_steps", "warned"), [(5, True), (CHUNK * 10, False), (0, False)])
def test_a_refill_as_long_as_a_chunk_is_warned_about(rig, execution_steps, warned):
    # Default refill 0.5 s; at 100 fps, 5 steps play for 0.05 s and 100 for 1 s.
    runner, link, host, frames = rig
    link.caps = ModelCapabilities(execution_steps=execution_steps)
    _run_until(runner, frames, lambda: frames.published)
    assert any("Lower chunk.refill_seconds" in line for line in host.logged) is warned


def test_a_run_asks_for_the_models_capabilities_once(rig):
    # A second ask could time out, or see a model reloaded since the checks ran.
    runner, link, _, frames = rig
    link.caps = ModelCapabilities(execution_steps=CHUNK)
    _run_until(runner, frames, lambda: frames.published)
    assert link.caps_asked == 1


def test_feedback_reports_how_long_the_last_request_took(rig):
    runner, link, _, frames = rig
    slow = link.answer

    def answer(request, timeout):
        time.sleep(0.03)
        return slow(request, timeout)

    link.answer = answer
    assert runner.feedback().inference_s == 0.0
    _run_until(runner, frames, lambda: len(link.requests) >= 2 and frames.published)
    assert 0.03 <= runner.feedback().inference_s < 0.5


def test_a_model_trained_on_the_same_frames_runs(rig):
    runner, link, host, frames = rig
    link.caps = ModelCapabilities(contract=CONTRACT)
    assert _run_until(runner, frames, lambda: frames.published).success
    assert not any("trained on other values" in line for line in host.logged)


def test_a_model_trained_on_other_values_runs_with_a_warning(rig):
    # Trained on positions, running on efforts: the frames match, the values don't.
    runner, link, host, frames = rig
    link.caps = ModelCapabilities(contract=CONTRACT.replace("select: [j1, j2]", "select: [effort.j1, effort.j2]", 1))
    assert _run_until(runner, frames, lambda: frames.published).success
    assert (
        "observation.state was trained on other values than this contract gives: "
        "effort.j1 -> j1, effort.j2 -> j2" in host.logged
    )


def test_the_trained_contract_is_compared_without_importing_its_codecs(rig):
    # The contract arrives from the model's side. Loading it as a contract to
    # run would import every inline codec module it names.
    runner, link, _, frames = rig
    trained = CONTRACT.replace(
        "{topic: /joint_states, type: fake/Vector}",
        "{topic: /joint_states, type: fake/Vector, decoder: 'rosetta_never_imported:decode'}",
    )
    link.caps = ModelCapabilities(contract=trained)
    result = _run_until(runner, frames, lambda: frames.published)
    assert result.success, result.message
    assert "rosetta_never_imported" not in sys.modules


def test_a_task_on_the_frame_replaces_the_goals_and_holds_until_the_next(rig):
    """The porter's rule, live: the goal's task until a task channel speaks, then its latest string."""
    runner, link, _, frames = rig
    seen = lambda task: any(r.task == task for r in link.requests)  # noqa: E731

    def drive():
        if not link.requests:
            return False
        if "task" not in frames.extra and not seen("place"):
            frames.extra["task"] = "place"
        elif seen("place") and "task" in frames.extra:
            del frames.extra["task"]  # a frame without the key keeps the last task
            frames.dropped_at = len(link.requests)
        return getattr(frames, "dropped_at", None) is not None and len(link.requests) > frames.dropped_at + 1

    result = _run_until(runner, frames, drive)

    assert result.success, result.message
    tasks = [r.task for r in link.requests]
    assert tasks[0] == "pick"
    assert "place" in tasks
    assert tasks[tasks.index("place") :] == ["place"] * len(tasks[tasks.index("place") :])


def test_the_runs_feedback_carries_the_text_the_model_last_predicted(rig):
    runner, link, _, frames = rig
    chunk = link.answer
    link.answer = lambda request, timeout: InferenceReply(
        request.request_id, chunk(request, timeout).actions, CHUNK, language={"subtask": "grasp the cube"}
    )
    seen = []

    result = _run_until(runner, frames, lambda: seen.append(runner.feedback().language) or len(link.requests) >= 2)

    assert result.success, result.message
    assert {"subtask": "grasp the cube"} in seen


class Answers:
    """Collects ``(query_id, answer, error)`` as a runner calls back."""

    def __init__(self):
        self.got = []

    def __call__(self, query_id, answer, error):
        self.got.append((query_id, answer, error))


def test_a_question_mid_run_is_answered_between_chunks_and_the_robot_keeps_playing(rig):
    runner, link, _, frames = rig
    answers = Answers()

    asked = []

    def drive():
        if not asked and len(frames.published) > 2:
            asked.append(True)
            runner.ask("q1", "vqa", "how many cubes are left?", answers)
        return bool(answers.got) and len(frames.published) >= 2 * CHUNK

    result = _run_until(runner, frames, drive)

    assert result.success, result.message
    assert answers.got == [("q1", "answer to how many cubes are left?", "")]
    assert not link.overlapped  # one request in flight at a time: the inference node keeps only the newest
    assert frames.safety_actions == 0  # the queue kept playing


def test_a_question_without_a_run_is_answered_with_why(rig):
    runner, _, _, _ = rig
    answers = Answers()
    runner.ask("q1", "vqa", "what do you see?", answers)
    assert answers.got == [("q1", "", "No policy run is in progress")]


def test_a_question_of_a_kind_the_model_does_not_answer_is_refused_without_asking_it(rig):
    runner, link, _, frames = rig
    link.caps = ModelCapabilities(query_kinds=("vqa",))
    answers = Answers()

    def drive():
        if frames.published and not answers.got:
            runner.ask("q1", "next_subtask", "clear the table", answers)
        return bool(answers.got)

    _run_until(runner, frames, drive)

    assert answers.got == [("q1", "", "The model answers no 'next_subtask' questions; the kinds it answers: vqa")]
    assert not any(r.query_kind for r in link.requests)


def test_a_question_that_reaches_a_run_as_it_ends_is_answered(rig):
    # ask() can read the run just before run() closes it; the question must not wait forever.
    runner, _, _, frames = rig
    runs = []
    _run_until(runner, frames, lambda: runs.append(runner._run) or frames.published)
    answers = Answers()

    runs[-1].ask(("q1", "vqa", "still there?", answers))

    assert answers.got == [("q1", "", "The policy run ended")]


def test_a_newer_question_supersedes_one_still_waiting(rig):
    runner, link, _, frames = rig
    release = threading.Event()
    chunk = link.answer

    def slow_first(request, timeout):
        if len(link.requests) == 1:
            release.wait(2.0)  # hold the first chunk so both questions wait behind it
        return chunk(request, timeout)

    link.answer = slow_first
    answers = Answers()

    def drive():
        if link.requests and not release.is_set():
            runner.ask("q1", "vqa", "first?", answers)
            runner.ask("q2", "vqa", "second?", answers)
            release.set()
        return len(answers.got) >= 2

    _run_until(runner, frames, drive)

    assert answers.got == [("q1", "", "Superseded by a newer question"), ("q2", "answer to second?", "")]


def test_a_reply_that_does_not_answer_the_question_is_an_error(rig):
    runner, link, _, frames = rig
    infer = link.infer
    link.infer = lambda request: (
        InferenceReply(request.request_id, np.zeros((0, 2), np.float32), 0) if request.query_kind else infer(request)
    )
    answers = Answers()

    def drive():
        if link.requests and not answers.got and not getattr(drive, "asked", False):
            drive.asked = True
            runner.ask("q1", "next_subtask", "clear the table", answers)
        return bool(answers.got)

    _run_until(runner, frames, drive)

    assert answers.got == [("q1", "", "The model's reply carries no 'next_subtask' answer")]


def test_a_model_that_never_answers_ends_the_run_with_its_timeout(rig):
    runner, link, _, frames = rig

    def silent(request, timeout):
        raise TimeoutError(f"No reply from /inference within {timeout:g} s")

    link.answer = silent
    result = _run_until(runner, frames, lambda: False)

    assert not result.success
    assert result.message == "No reply from /inference within 0.5 s"


def test_a_request_that_fails_to_send_ends_the_run_naming_why(rig):
    # Before, the worker thread died and the run waited for a first chunk
    # until it was canceled, reporting nothing.
    runner, link, _, frames = rig

    def broken(request, timeout):
        raise ValueError("no encoding for a (8, 8, 2) uint8 image")

    link.answer = broken
    result = _run_until(runner, frames, lambda: False)

    assert not result.success
    assert result.message == "The inference worker failed: ValueError: no encoding for a (8, 8, 2) uint8 image"


def test_a_model_error_ends_the_run_naming_it(rig):
    runner, link, _, frames = rig
    link.answer = lambda request, timeout: InferenceReply(
        request_id=request.request_id,
        actions=np.zeros((0, 0), np.float32),
        execution_steps=0,
        error="ValueError: Observation feature names differ from the serving contract.",
    )
    result = _run_until(runner, frames, lambda: False)

    assert not result.success
    assert result.message == "Inference failed: ValueError: Observation feature names differ from the serving contract."


def test_a_model_that_stops_answering_mid_run_holds_the_robot_then_ends_the_run(rig):
    runner, link, _, frames = rig
    released = threading.Event()

    def first_chunk_then_stall(request, timeout):
        if len(link.requests) == 1:
            return link._chunk(request, timeout)
        released.wait(timeout)
        raise TimeoutError("No reply from /inference within 0.5 s")

    link.answer = first_chunk_then_stall
    result = _run_until(runner, frames, lambda: False)
    released.set()

    assert not result.success
    assert len(frames.published) == CHUNK  # the first chunk played out, then nothing
    assert frames.safety_actions == 1  # held once when the queue ran dry


def test_a_stop_ends_the_run_cleanly_and_each_run_is_its_own_session(rig):
    runner, link, _, frames = rig
    first = _run_until(runner, frames, lambda: len(frames.published) >= 5)
    sessions_before = {r.session_id for r in link.requests}
    second = _run_until(runner, frames, lambda: len(frames.published) >= 10)

    assert (first.success, first.message) == (True, "Stopped")
    assert second.success
    sessions_after = {r.session_id for r in link.requests} - sessions_before
    assert len(sessions_before) == 1 and len(sessions_after) == 1


def test_a_stop_ends_the_run_at_once_while_a_request_awaits_its_reply(rig):
    # Until the run ends, the host can't secure the robot, so a model slow to
    # answer must not hold a stopped run open.
    runner, link, _, frames = rig

    def first_chunk_then_wait_for_cancel(request, timeout):
        if len(link.requests) == 1:
            return link._chunk(request, timeout)
        if link.canceled.wait(10.0):
            raise InterruptedError("Canceled while waiting for /inference")
        raise TimeoutError("No reply from /inference within 10 s")

    link.answer = first_chunk_then_wait_for_cancel
    stop = threading.Event()
    result = []
    thread = threading.Thread(target=lambda: result.append(runner.run(frames, task="pick", stop_event=stop)))
    thread.start()
    deadline = time.monotonic() + 5.0
    while len(link.requests) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(link.requests) >= 2, "the second request was never sent"
    stopped_at = time.monotonic()
    stop.set()
    thread.join(5.0)

    assert time.monotonic() - stopped_at < THREAD_JOIN_TIMEOUT_SEC / 4
    assert (result[0].success, result[0].message) == (True, "Stopped")
    assert set(link.canceled_sessions) == {link.requests[0].session_id}


def test_a_contract_with_two_action_keys_is_refused_at_setup(fake_interface):
    contract = (
        CONTRACT
        + """
  gripper:
    channel: {topic: /grip, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [g]
"""
    )
    with pytest.raises(ValueError, match="one action vector, and the contract has 2 action keys: action, gripper"):
        ChunkPolicyRunner().setup(Host(Link()), parse_contract(contract))


def test_a_string_observation_key_is_left_out_of_the_request(fake_interface):
    contract = CONTRACT.replace(
        "actions:",
        """  observation.note:
    channel: {topic: /note, type: fake/Text}
    align: {strategy: hold, timeline: arrival}
actions:""",
    )
    link = Link()
    runner = ChunkPolicyRunner()
    runner.setup(Host(link), parse_contract(contract))
    frames = Frames(**{"observation.note": "gripper is sticky"})

    result = _run_until(runner, frames, lambda: len(frames.published) >= 1)

    assert result.success, result.message
    assert set(link.requests[0].features) == {"observation.state"}


def test_actions_of_another_width_end_the_run_naming_both(rig):
    runner, link, _, frames = rig
    link.answer = lambda request, timeout: InferenceReply(
        request_id=request.request_id, actions=np.zeros((CHUNK, 3), np.float32), execution_steps=CHUNK
    )
    result = _run_until(runner, frames, lambda: False)

    assert not result.success
    assert result.message == ("The model's actions are (10, 3), but the contract's action has 2 components: j1, j2")
    assert frames.published == []


def test_a_model_that_answers_late_holds_the_robot_each_time_it_runs_dry(rig):
    runner, link, _, frames = rig

    def late_every_other(request, timeout):
        if len(link.requests) % 2 == 0:
            time.sleep(0.15)  # past the queue's end, inside the grace
        return link._chunk(request, timeout)

    link.answer = late_every_other
    result = _run_until(runner, frames, lambda: frames.events.count("hold") >= 2)

    assert result.success, result.message
    # Each hold comes after actions ran out, never twice for one starvation.
    first, second = [i for i, event in enumerate(frames.events) if event == "hold"][:2]
    assert "act" in frames.events[first + 1 : second]


class JumpingClock:
    simulated = True

    def __init__(self):
        self.now = 100_000_000_000

    def now_ns(self):
        return self.now


def test_a_paused_simulator_pauses_the_runs_deadlines(fake_interface):
    # The first chunk plays out and the model stalls, so the robot holds. Then
    # 0.3 s of wall time pass while the sim clock advances 0.03 s. On the wall
    # clock the 0.2 s grace would fire.
    link = Link(timeout=1.0)
    released = threading.Event()

    def first_chunk_then_stall(request, timeout):
        if len(link.requests) == 1:
            return link._chunk(request, timeout)
        released.wait(timeout)
        raise TimeoutError("late")

    link.answer = first_chunk_then_stall
    runner = ChunkPolicyRunner()
    runner.setup(Host(link, **{"chunk.starvation_grace_s": 0.2}), parse_contract(CONTRACT))
    frames = Frames()
    frames.clock = JumpingClock()
    held_at = None

    def sim_time_crawls():
        nonlocal held_at
        if "hold" not in frames.events:
            frames.clock.now += 10_000_000  # a tick of sim per 5 ms of wall, until the queue runs dry
            return False
        if held_at is None:
            held_at = time.monotonic()
        frames.clock.now += 500_000  # then 0.5 ms of sim per 5 ms of wall
        return time.monotonic() - held_at > 0.3

    result = _run_until(runner, frames, sim_time_crawls)
    released.set()

    assert frames.safety_actions >= 1
    assert (result.success, result.message) == (True, "Stopped")
