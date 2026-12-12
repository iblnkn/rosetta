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

"""The Rosetta LeRobot Robot over a fake Connection: flattening, warmup, reset, close and sim pacing."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

import lerobot_robot_rosetta.rosetta as robot_module
from lerobot_robot_rosetta.config_rosetta import RosettaConfig
from lerobot_robot_rosetta.rosetta import Rosetta
from rosetta.contract.robot_interface import discover_codecs
from rosetta.contract.schema import load_contract
from rosetta.frames import pacing
from rosetta.frames.protocols import Connection

discover_codecs()  # register the built-in codecs

CONTRACTS = Path(get_package_share_directory("rosetta_ros")) / "contracts"


class _FakeClock:
    def __init__(self, active=True, t=0):
        self.simulated = active
        self.t = t

    def now_ns(self):
        return self.t


class _FakeConnection:
    """The Connection a robot interface opens; frame, published and the counters are test-side only."""

    def __init__(self, clock, warmed_up=True):
        self._clock = clock
        self.warmed_up = warmed_up
        self.frame = {}
        self.published = []
        self.resets = 0
        self.closed = False

    @property
    def clock(self):
        return self._clock

    def sample_frame(self, *, fill_missing=True):
        return self.frame

    def publish_frame(self, action_frame):
        self.published.append(action_frame)

    def send_safety_action(self):
        pass

    def events(self):
        return {}

    def reset_state(self):
        self.resets += 1

    def close(self):
        self.closed = True


def _robot(monkeypatch, connection, contract="so_101.yaml", **config):
    """Connect a robot to ``connection`` through a fake interface, with a frame the contract's layout can flatten."""
    monkeypatch.setattr(
        robot_module, "load_robot_interface", lambda name: SimpleNamespace(connect=lambda **kw: connection)
    )
    robot = Rosetta(RosettaConfig(config_path=str(CONTRACTS / contract), **config))
    robot.connect()
    state_names = [name for name, ft in robot.observation_features.items() if ft is float]
    connection.frame = {"observation.state": np.arange(len(state_names), dtype=np.float32) + 1.0}
    for short, shape in robot.observation_features.items():
        if shape is not float:
            connection.frame[f"observation.images.{short}"] = np.zeros(shape, dtype=np.uint8)
    return robot


def test_from_contract_derives_what_config_path_derives():
    path = CONTRACTS / "so_101.yaml"
    from_path = RosettaConfig(config_path=str(path))
    from_contract = RosettaConfig.from_contract(load_contract(path))
    assert (from_contract.fps, from_contract.id) == (from_path.fps, from_path.id)
    assert [s.key for s in from_contract.observation_specs] == [s.key for s in from_path.observation_specs]
    assert [s.key for s in from_contract.action_specs] == [s.key for s in from_path.action_specs]


def _zero_action(robot):
    return {name: 0.0 for name in robot.action_features}


def test_fake_connection_is_a_connection_and_nothing_more():
    assert isinstance(_FakeConnection(_FakeClock()), Connection)
    stand_ins = [name for name in vars(_FakeConnection) if not name.startswith("_")]
    assert [name for name in stand_ins if not hasattr(Connection, name)] == []


@pytest.mark.parametrize("contract", ["so_101.yaml", "turtlebot3.yaml"])
def test_send_action_publishes_named_floats_as_one_vector_in_order(monkeypatch, contract):
    connection = _FakeConnection(_FakeClock(active=False))
    robot = _robot(monkeypatch, connection, contract=contract)
    names = list(robot.action_features)
    vec = np.arange(len(names), dtype=np.float32) + 0.5
    robot.send_action({name: float(vec[i]) for i, name in enumerate(names)})
    assert list(connection.published[-1]) == ["action"]
    assert np.allclose(connection.published[-1]["action"], vec)


@pytest.mark.parametrize("contract", ["so_101.yaml", "turtlebot3.yaml"])
def test_get_observation_flattens_state_and_passes_images_through(monkeypatch, contract):
    connection = _FakeConnection(_FakeClock(active=False))
    robot = _robot(monkeypatch, connection, contract=contract)
    obs = robot.get_observation()

    # state floats land under their namespaced names, in order
    state_names = [name for name, ft in robot.observation_features.items() if ft is float]
    assert [obs[name] for name in state_names] == pytest.approx(list(connection.frame["observation.state"]))
    # images pass through under their short keys
    image_keys = [short for short, ft in robot.observation_features.items() if ft is not float]
    assert image_keys
    for short in image_keys:
        assert obs[short] is connection.frame[f"observation.images.{short}"]


class _DeviceImage:
    """A device array, as a CUDA frame would be: another library's array, read through DLPack."""

    def __init__(self, data):
        self.data = data

    def __dlpack__(self, **kwargs):
        return self.data.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.data.__dlpack_device__()


def test_get_observation_brings_device_images_to_the_host(monkeypatch):
    connection = _FakeConnection(_FakeClock(active=False))
    robot = _robot(monkeypatch, connection)
    for key, img in list(connection.frame.items()):
        if key.startswith("observation.images."):
            connection.frame[key] = _DeviceImage(img + 7)

    obs = robot.get_observation()

    image_keys = [short for short, ft in robot.observation_features.items() if ft is not float]
    for short in image_keys:
        assert isinstance(obs[short], np.ndarray)
        np.testing.assert_array_equal(obs[short], connection.frame[f"observation.images.{short}"].data)


# -------------------- Connect, warm up, reset, disconnect --------------------


@pytest.mark.parametrize("use_sim_time", [False, True])
def test_connect_opens_the_contracts_robot_and_disconnect_closes_it(monkeypatch, use_sim_time):
    cfg = RosettaConfig(config_path=str(CONTRACTS / "so_101.yaml"), use_sim_time=use_sim_time)
    connection = _FakeConnection(_FakeClock(active=use_sim_time))
    calls = []

    def _load(name):
        calls.append(name)
        return SimpleNamespace(connect=lambda **kwargs: calls.append(kwargs) or connection)

    monkeypatch.setattr(robot_module, "load_robot_interface", _load)
    robot = Rosetta(cfg)
    robot.connect()
    name, kwargs = calls
    assert name == "ros2"
    assert kwargs["name"] == f"rosetta_{cfg.id}"
    assert kwargs["fps"] == cfg.fps
    assert kwargs["use_sim_time"] is use_sim_time
    assert robot.is_connected

    robot.disconnect()
    assert connection.closed
    assert not robot.is_connected


def test_connect_fails_and_closes_when_the_streams_never_warm_up(monkeypatch):
    # A stream that never delivers would mean serving zero-filled frames to a
    # policy, which a ported dataset never holds. The robot's clock is wall
    # time here; each poll moves it.
    clock = _FakeClock(active=False)
    connection = _FakeConnection(clock, warmed_up=False)
    monkeypatch.setattr(
        robot_module, "load_robot_interface", lambda name: SimpleNamespace(connect=lambda **kw: connection)
    )
    monkeypatch.setattr(robot_module.time, "sleep", lambda sec: setattr(clock, "t", clock.t + int(sec * 1e9)))
    robot = Rosetta(RosettaConfig(config_path=str(CONTRACTS / "so_101.yaml"), warmup_timeout_s=0.1))

    with pytest.raises(TimeoutError, match="not all delivering after 0.1 s"):
        robot.connect()

    assert connection.closed
    assert not robot.is_connected


def test_reset_clears_the_connection_and_makes_the_next_tick_immediate(monkeypatch):
    """A new episode starts fresh and on its first frame instead of waiting out the last episode's period.

    Also pins that observations and actions pace on separate gates: a shared
    gate would make send_action wait right after get_observation.
    """
    clock = _FakeClock(active=True, t=0)
    connection = _FakeConnection(clock)
    robot = _robot(monkeypatch, connection)
    sleeps = []

    def _sleep(sec):
        sleeps.append(sec)
        clock.t += int(1e9 / robot.config.fps)

    monkeypatch.setattr(pacing.time, "sleep", _sleep)
    robot.get_observation()
    robot.send_action(_zero_action(robot))
    robot.reset()
    robot.get_observation()
    robot.send_action(_zero_action(robot))
    assert sleeps == []
    assert connection.resets == 1


class _FailingConnection(_FakeConnection):
    def close(self):
        super().close()
        raise RuntimeError("deactivate failed")


def test_a_failed_close_still_disconnects(monkeypatch):
    connection = _FailingConnection(_FakeClock(active=False))
    monkeypatch.setattr(
        robot_module, "load_robot_interface", lambda name: SimpleNamespace(connect=lambda **kw: connection)
    )
    robot = Rosetta(RosettaConfig(config_path=str(CONTRACTS / "so_101.yaml")))
    robot.connect()
    with pytest.raises(RuntimeError, match="deactivate failed"):
        robot.disconnect()
    assert connection.closed
    assert not robot.is_connected


# -------------------- Sim pacing --------------------


@pytest.mark.parametrize("step_fraction", [0.1, 0.3, 2.5])  # slow, moderate, fast sim
def test_get_observation_paces_on_sim_clock(monkeypatch, step_fraction):
    clock = _FakeClock(active=True, t=0)
    robot = _robot(monkeypatch, _FakeConnection(clock))
    period_ns = int(1e9 / robot.config.fps)
    step_ns = int(period_ns * step_fraction)
    sleeps = []

    def _sleep(sec):
        sleeps.append(sec)
        assert len(sleeps) < 1000, "gate never released"
        clock.t += step_ns

    monkeypatch.setattr(pacing.time, "sleep", _sleep)
    robot.get_observation()  # first call anchors, no wait
    assert sleeps == []
    robot.get_observation()  # second call waits one contract period of sim time
    assert period_ns <= clock.t < period_ns + step_ns  # released on the first slice past the period


def test_a_wall_clock_robot_is_not_paced_by_the_plugin(monkeypatch):
    # LeRobot's own loop paces on wall time; a second pacer would only add jitter.
    monkeypatch.setattr(pacing.time, "sleep", lambda sec: pytest.fail("the plugin paced a wall-clock robot"))
    robot = _robot(monkeypatch, _FakeConnection(_FakeClock(active=False, t=0)))
    robot.get_observation()
    robot.get_observation()


class _DyingClock(_FakeClock):
    """A frozen sim clock whose robot goes away after ``reads`` reads, as a dead connection's clock does."""

    def __init__(self, reads):
        super().__init__(active=True, t=0)
        self.reads = reads

    def now_ns(self):
        self.reads -= 1
        if self.reads < 0:
            raise RuntimeError("EmbeddedNode spin thread died")
        return self.t


def test_a_gated_call_raises_when_its_clock_dies(monkeypatch):
    robot = _robot(monkeypatch, _FakeConnection(_DyingClock(reads=4)))

    errors = []

    def _gated_calls():
        robot.get_observation()  # anchors
        try:
            robot.get_observation()  # waits on the frozen clock until it raises
        except RuntimeError as e:
            errors.append(e)

    worker = threading.Thread(target=_gated_calls, daemon=True)
    worker.start()
    worker.join(timeout=5.0)
    assert not worker.is_alive(), "a gated call kept waiting on a dead clock"
    assert "spin thread died" in str(errors[0])
