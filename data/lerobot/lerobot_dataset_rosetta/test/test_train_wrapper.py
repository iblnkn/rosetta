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

"""rosetta-lerobot-train runs lerobot-train on a frame reader, and the checkpoint carries its contract."""

import importlib.metadata
import importlib.util
import json
import types

import pytest

pytest.importorskip("rosbag2_py")

from bag_helpers import image, joint_state, write_bag
from lerobot.scripts import lerobot_train

from lerobot_dataset_rosetta.train import PATCHED, main, split_rosetta_args
from rosetta.contract.sidecar import checkpoint_contract
from rosetta.data import registry
from rosetta.data.registry import FRAME_READER_GROUP

# lerobot-train imports accelerate, which only lerobot[training] installs.
# Tests refused before training runs need only lerobot[dataset].
trains = pytest.mark.skipif(
    importlib.util.find_spec("accelerate") is None, reason="training needs lerobot[training] (accelerate)"
)

FPS = 10
STEP_NS = int(1e9 / FPS)
T0 = 1_000_000_000

CONTRACT = """
robot_type: wrapper_bot
robot_interface: ros2
fps: 10
observations:
  observation.images.cam:
    channel: {topic: /cam, type: sensor_msgs/msg/Image}
    align: {strategy: hold, timeline: receive}
    apply: [{resize: [16, 16]}]
  observation.state:
    channel: {topic: /js, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]
actions:
  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]
"""


def _write_bag(bag_dir, n):
    events = []
    for t in range(n):
        ns = T0 + t * STEP_NS
        events += [
            ("/cam", ns, image(t * 10)),
            ("/js", ns, joint_state(t, -t)),
            ("/cmd", ns, joint_state(t + 1, -t - 1)),
        ]
    write_bag(bag_dir, events)


def test_split_rosetta_args():
    options, rest = split_rosetta_args(["--rosetta.reader=rerun", "--rosetta.catalog-url=/x", "--steps=2"])
    assert options == {"reader": "rerun", "catalog_url": "/x"}
    assert rest == ["--steps=2"]


def test_the_patched_names_exist_in_this_lerobot():
    """A LeRobot that renames them breaks the wrapper; this fails first."""
    for name in PATCHED:
        assert hasattr(lerobot_train, name), name


def _register_ported_reader(monkeypatch):
    """Register memory_reader.PortedFramesReader as the frame reader ``ported``, beside the installed ones."""
    ported = importlib.metadata.EntryPoint(
        name="ported", value="memory_reader:PortedFramesReader", group=FRAME_READER_GROUP
    )

    def entry_points(group=None):
        found = list(importlib.metadata.entry_points(group=group))
        return [*found, ported] if group == FRAME_READER_GROUP else found

    monkeypatch.setattr(registry, "_ilm", types.SimpleNamespace(entry_points=entry_points))


def _train(tmp_path, monkeypatch, *extra, contract_text=CONTRACT):
    """Run rosetta-lerobot-train for two ACT steps on two recordings; returns the output directory."""
    _register_ported_reader(monkeypatch)
    raw = tmp_path / "raw"
    for episode in range(2):
        _write_bag(raw / f"ep{episode}", 8)
    contract = tmp_path / "robot.yaml"
    contract.write_text(contract_text)
    out = tmp_path / "outputs"

    main(
        [
            "--rosetta.reader=ported",
            f"--rosetta.contract={contract}",
            f"--rosetta.raw_dir={raw}",
            "--policy.type=act",
            "--policy.chunk_size=3",
            "--policy.n_action_steps=3",
            "--policy.dim_model=32",
            "--policy.dim_feedforward=64",
            "--policy.n_encoder_layers=1",
            "--policy.n_decoder_layers=1",
            "--policy.pretrained_backbone_weights=null",
            "--policy.device=cpu",
            "--policy.push_to_hub=false",
            "--steps=2",
            "--batch_size=2",
            "--save_freq=2",
            "--log_freq=1",
            "--num_workers=0",
            "--trackio.enable=false",
            f"--output_dir={out}",
            *extra,
        ]
    )
    return out


@trains
def test_trains_act_from_a_frame_reader_and_keeps_the_contract(tmp_path, monkeypatch):
    out = _train(tmp_path, monkeypatch)

    pretrained = out / "checkpoints" / "last" / "pretrained_model"
    assert (pretrained / "rosetta_contract.yaml").read_text() == CONTRACT
    train_config = json.loads((pretrained / "train_config.json").read_text())
    assert train_config["dataset"]["streaming"] is False  # read by index, under LeRobot's sampler
    assert checkpoint_contract(str(pretrained)) == pretrained / "rosetta_contract.yaml"


@trains
def test_an_ema_run_keeps_the_contract_beside_the_averaged_weights_too(tmp_path, monkeypatch):
    # LeRobot writes the EMA weights as a second pretrained_model_ema/; deploying them needs the contract as well.
    last = _train(tmp_path, monkeypatch, "--ema.type=constant") / "checkpoints" / "last"
    for pretrained in (last / "pretrained_model", last / "pretrained_model_ema"):
        assert (pretrained / "rosetta_contract.yaml").read_text() == CONTRACT


@trains
def test_holds_out_episodes_and_computes_an_eval_loss(tmp_path, monkeypatch, capfd):
    """--dataset.eval_split works as it does on a ported dataset: one of the two episodes is held out."""
    _train(tmp_path, monkeypatch, "--dataset.eval_split=0.5", "--eval_steps=1")
    assert "eval_loss=" in capfd.readouterr().err


def test_block_shuffle_streams_and_refuses_an_eval_split(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="streaming has no eval split"):
        _train(tmp_path, monkeypatch, "--rosetta.shuffle=block", "--dataset.eval_split=0.5", "--eval_steps=1")


def test_streaming_an_indexed_reader_is_refused(tmp_path, monkeypatch):
    """lerobot-train would read an indexed view in episode order: no sampler, and shuffle off when streaming."""
    with pytest.raises(SystemExit, match="only for --rosetta.shuffle=block"):
        _train(tmp_path, monkeypatch, "--dataset.streaming=true")


GROUPS_REORDERED = CONTRACT.replace(
    """  observation.state:
    channel: {topic: /js, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]""",
    """  observation.state:
    - group: arm
      channel: {topic: /js, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1]
    - group: gripper
      channel: {topic: /js, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j2]""",
).replace(
    """  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]""",
    """  action:
    - group: gripper
      channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j2]
    - group: arm
      channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1]""",
)


@trains
@pytest.mark.parametrize(
    ("contract_text", "match"),
    [
        # A state in degrees and an action in radians would train on nonsense.
        pytest.param(
            CONTRACT.replace(
                "select: [position.j1, position.j2]\n",
                "select: [position.j1, position.j2]\n    apply: [rad2deg]\n",
                1,
            ),
            r"action\[0\] \(position.j1\) has no apply that changes values but observation.state",
            id="units",
        ),
        # LeRobot subtracts state[i] from action[i], so the arm would be offset by the gripper.
        pytest.param(GROUPS_REORDERED, r"group arm is at action\[1:2\] but observation.state\[0:1\]", id="order"),
    ],
)
def test_a_relative_action_policy_on_a_contract_whose_state_and_action_dont_correspond_is_refused(
    tmp_path, monkeypatch, contract_text, match
):
    # pi0 trains on action - state. Refused at the dataset, before any weights load or data is read.
    _register_ported_reader(monkeypatch)
    raw = tmp_path / "raw"
    for episode in range(2):
        _write_bag(raw / f"ep{episode}", 8)
    contract = tmp_path / "robot.yaml"
    contract.write_text(contract_text)
    with pytest.raises(SystemExit, match=match):
        main(
            [
                "--rosetta.reader=ported",
                f"--rosetta.contract={contract}",
                f"--rosetta.raw_dir={raw}",
                "--policy.type=pi0",
                "--policy.use_relative_actions=true",
                "--policy.device=cpu",
                "--policy.push_to_hub=false",
                "--steps=1",
                "--trackio.enable=false",
                f"--output_dir={tmp_path / 'outputs'}",
            ]
        )


@trains
def test_a_contract_with_an_action_key_lerobot_drops_is_refused(tmp_path, monkeypatch):
    # LeRobot trains on action alone: a policy would never learn to drive the base.
    with_base = (
        CONTRACT
        + """  action.base:
    channel: {topic: /cmd_base, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
"""
    )
    with pytest.raises(SystemExit, match="has action.base, which LeRobot drops"):
        _train(tmp_path, monkeypatch, contract_text=with_base)


@trains
def test_an_observation_no_policy_reads_is_named(tmp_path, monkeypatch, capfd):
    extra = CONTRACT.replace(
        "actions:",
        """  observation.extra:
    channel: {topic: /js, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1]
actions:""",
    )
    _train(tmp_path, monkeypatch, contract_text=extra)
    assert "No LeRobot policy reads observation.extra" in capfd.readouterr().err


def _fine_tune(tmp_path, base, contract_text):
    """Fine-tune ``base`` for one step on the recordings _train made, under ``contract_text``."""
    contract = tmp_path / "fine_tune.yaml"
    contract.write_text(contract_text)
    main(
        [
            "--rosetta.reader=ported",
            f"--rosetta.contract={contract}",
            f"--rosetta.raw_dir={tmp_path / 'raw'}",
            f"--policy.path={base}",
            "--policy.device=cpu",
            "--policy.push_to_hub=false",
            "--steps=1",
            "--batch_size=2",
            "--num_workers=0",
            "--trackio.enable=false",
            f"--output_dir={tmp_path / 'fine_tuned'}",
        ]
    )


@pytest.fixture
def base(tmp_path, monkeypatch):
    """A checkpoint trained on CONTRACT, to fine-tune."""
    pytest.importorskip("accelerate", reason="training needs lerobot[training] (accelerate)")
    return _train(tmp_path, monkeypatch) / "checkpoints" / "last" / "pretrained_model"


def test_fine_tuning_on_a_contract_without_an_input_the_base_takes_is_refused(tmp_path, base):
    # LeRobot keeps the base's inputs and would feed the policy a blank camera.
    no_camera = CONTRACT.replace(
        CONTRACT[CONTRACT.index("  observation.images.cam:") : CONTRACT.index("  observation.state:")], ""
    )
    with pytest.raises(SystemExit, match="takes observation.images.cam, which .* doesn't give"):
        _fine_tune(tmp_path, base, no_camera)


def test_fine_tuning_on_values_named_otherwise_warns(tmp_path, base, capfd):
    # The frames match, the values don't: the state's joints are swapped.
    swapped = CONTRACT.replace("select: [position.j1, position.j2]", "select: [position.j2, position.j1]", 1)
    _fine_tune(tmp_path, base, swapped)
    assert (
        "observation.state was trained on other values than this contract gives: "
        "position.j1 -> position.j2, position.j2 -> position.j1" in capfd.readouterr().err
    )


def test_fine_tuning_on_other_frames_warns_that_the_result_deploys_only_on_the_new_contract(tmp_path, base, capfd):
    # Allowed (another robot, another rate), but the base's own contract no longer deploys the result.
    degrees = CONTRACT.replace(
        "    select: [position.j1, position.j2]\nactions:",
        "    select: [position.j1, position.j2]\n    apply: [rad2deg]\nactions:",
    )
    assert degrees != CONTRACT
    _fine_tune(tmp_path, base, degrees)
    assert "was trained on other frames than" in capfd.readouterr().err


def test_fine_tuning_a_base_without_a_contract_says_its_values_cant_be_checked(tmp_path, base, capfd):
    (base / "rosetta_contract.yaml").unlink()
    _fine_tune(tmp_path, base, CONTRACT)
    assert "whether it was trained on the same quantities can't be checked" in capfd.readouterr().err


@trains
def test_lerobot_train_is_restored_after_a_run(tmp_path, monkeypatch):
    originals = {name: getattr(lerobot_train, name) for name in PATCHED}
    _train(tmp_path, monkeypatch)
    assert {name: getattr(lerobot_train, name) for name in PATCHED} == originals
