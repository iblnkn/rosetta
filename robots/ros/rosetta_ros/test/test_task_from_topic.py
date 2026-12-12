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

"""Per-frame task labels from a task topic.

The porter stamps every frame with a task string. Precedence: the latest
message on a contract task topic at or before the tick (hold semantics —
tasks may change mid-episode) wins over the task recorded in bag
metadata, which is the fallback for frames before the first task message or
bags with none.
"""

import pytest

pytest.importorskip("rosbag2_py")

import rosbag2_py
from bridge_helpers import write_bag
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from rosetta.contract.schema import Align, Channel, Source
from rosetta.contract.specs import ObservationStreamSpec
from rosetta.frames.recording import EpisodePlan
from rosetta_ros.bag_metadata import BAG_TASK_KEY, update_custom_data
from rosetta_ros.offline import bag_frames
from rosetta_ros.offline.bag_frames import iter_bag_frames

FPS = 10
STEP_NS = int(1e9 / FPS)
T0 = 1_000_000_000

OBS_TOPIC = "/joint_states"
TASK_TOPIC = "/task"

SPECS = [
    ObservationStreamSpec(
        key="observation.state",
        names=["position.j1"],
        fps=FPS,
        source=Source(
            channel=Channel(topic=OBS_TOPIC, type="sensor_msgs/msg/JointState"),
            align=Align("hold", "receive"),
        ),
        is_image=False,
        image_resize=None,
        dtype="float64",
    )
]
WARMUP_KEYS = {"observation.state"}
TASK_TOPICS = {TASK_TOPIC: "std_msgs/msg/String"}


def _js(pos):
    msg = JointState()
    msg.name = ["j1"]
    msg.position = [float(pos)]
    return msg


def _task(text):
    msg = String()
    msg.data = text
    return msg


def _write_bag(bag_dir, events, task=""):
    """Write (topic, type, ns, msg) events to a bag, plus task metadata."""
    write_bag(bag_dir, [(topic, ns, msg) for topic, _, ns, msg in events])
    if task:
        update_custom_data(bag_dir / "metadata.yaml", {BAG_TASK_KEY: task})


def _frames(bag_dir):
    return list(iter_bag_frames(bag_dir, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS, task_topics=TASK_TOPICS)))


def _obs_events(n_ticks):
    return [(OBS_TOPIC, "sensor_msgs/msg/JointState", T0 + i * STEP_NS, _js(i)) for i in range(n_ticks)]


def test_no_task_messages_falls_back_to_the_recorded_task(tmp_path):
    bag = tmp_path / "ep0"
    _write_bag(bag, _obs_events(4), task="fold the towel")
    frames = _frames(bag)
    assert len(frames) == 4
    assert all(f["task"] == "fold the towel" for f in frames)


def test_task_topic_wins_over_the_recorded_task_after_first_message(tmp_path):
    bag = tmp_path / "ep0"
    events = [
        *_obs_events(4),
        # Arrives between tick 1 and tick 2: ticks 0-1 keep the task,
        # ticks 2-3 carry the topic task.
        (TASK_TOPIC, "std_msgs/msg/String", T0 + STEP_NS + STEP_NS // 2, _task("pick up the cube")),
    ]
    _write_bag(bag, events, task="fold the towel")
    tasks = [f["task"] for f in _frames(bag)]
    assert tasks == ["fold the towel", "fold the towel", "pick up the cube", "pick up the cube"]


def test_task_changes_mid_episode(tmp_path):
    bag = tmp_path / "ep0"
    events = [
        *_obs_events(4),
        (TASK_TOPIC, "std_msgs/msg/String", T0, _task("approach the cube")),
        # Exactly at tick 2: included in frame 2 (same boundary rule as
        # observations — a message at tick t lands in frame t).
        (TASK_TOPIC, "std_msgs/msg/String", T0 + 2 * STEP_NS, _task("grasp the cube")),
    ]
    _write_bag(bag, events, task="unused task")
    tasks = [f["task"] for f in _frames(bag)]
    assert tasks == ["approach the cube", "approach the cube", "grasp the cube", "grasp the cube"]


def test_without_task_topics_the_recorded_task_only(tmp_path):
    # A contract with no tasks section ignores task messages in the bag.
    bag = tmp_path / "ep0"
    events = [
        *_obs_events(2),
        (TASK_TOPIC, "std_msgs/msg/String", T0, _task("should be ignored")),
    ]
    _write_bag(bag, events, task="fold the towel")
    frames = list(iter_bag_frames(bag, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS)))
    assert [f["task"] for f in frames] == ["fold the towel", "fold the towel"]


# ---- Reader lifetime ----------------------------------------------------
# iter_bag_frames is a generator, so the bag stays open across yields. A port
# walks thousands of bags in one process; leaking a handle per abandoned or
# failed bag exhausts the descriptor table. The writer side closes just as
# deliberately ("don't leak an unfinalized bag").


# Bound before the monkeypatch, or the spy's own constructor would resolve
# SequentialReader to the spy and recurse.
_REAL_SEQUENTIAL_READER = rosbag2_py.SequentialReader


class _SpyReader:
    """Forwards to a real SequentialReader and records that close() happened."""

    closed: list[bool] = []

    def __init__(self):
        self._inner = _REAL_SEQUENTIAL_READER()

    def __getattr__(self, name):
        # Only reached for names not set on the instance, so _inner is always
        # present by the time this runs.
        return getattr(self._inner, name)

    def close(self):
        _SpyReader.closed.append(True)
        return self._inner.close()


@pytest.fixture
def spy_reader(monkeypatch):
    _SpyReader.closed = []
    monkeypatch.setattr(bag_frames.rosbag2_py, "SequentialReader", _SpyReader)
    return _SpyReader


def test_abandoning_the_iterator_closes_the_bag(tmp_path, spy_reader):
    """The case a plain close-at-the-end would miss: a consumer that stops
    early (a `break`, or an exception downstream) never reaches the last
    yield, so only the generator's own finally can release the handle."""
    bag = tmp_path / "ep0"
    _write_bag(bag, _obs_events(8))
    frames = iter_bag_frames(bag, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS, task_topics=TASK_TOPICS))
    next(frames)
    assert not spy_reader.closed  # still mid-iteration
    frames.close()  # what abandoning it looks like
    assert spy_reader.closed


def test_a_refused_bag_closes_the_reader(tmp_path, spy_reader):
    """The validations run after open(), so a bag the porter refuses must close
    too -- otherwise a run over a directory of mismatched bags leaks one handle
    per rejection."""
    bag = tmp_path / "ep0"
    _write_bag(bag, [(TASK_TOPIC, "std_msgs/msg/String", T0, _task("x"))])  # no contract topics
    with pytest.raises(RuntimeError, match="No contract topics found"):
        list(iter_bag_frames(bag, EpisodePlan.of(SPECS, warmup_keys=WARMUP_KEYS, task_topics=TASK_TOPICS)))
    assert spy_reader.closed
