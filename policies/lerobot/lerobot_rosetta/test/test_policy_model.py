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

"""LeRobotPolicyModel on a tiny ACT checkpoint built in the test, so nothing is downloaded.

What inference_node relies on: a checkpoint loads from its own config with no
contract, every request gets a chunk, features may arrive in device memory and
give the same chunk as on the host, and a feature that doesn't match the
checkpoint is refused by name. A request's keys reach the checkpoint under
the names it was trained to read them by.
"""

import dataclasses
import json
import logging
import shutil

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.inference import ExecutionMode
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.rewards.classifier.configuration_classifier import RewardClassifierConfig
from lerobot.rewards.classifier.processor_classifier import make_classifier_processor

from lerobot_rosetta import model as model_mod
from lerobot_rosetta.model import LeRobotPolicyModel
from rosetta.policies.inference import InferenceRequest, Plan
from rosetta.policies.protocols import PolicyModel

CHUNK = 4


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    cfg = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        chunk_size=CHUNK,
        n_action_steps=CHUNK,
        dim_model=16,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_heads=2,
        pretrained_backbone_weights=None,
        device="cpu",
        push_to_hub=False,
    )
    stats = {
        "observation.state": {"mean": np.zeros(2), "std": np.ones(2)},
        "observation.images.top": {"mean": np.zeros((3, 1, 1)), "std": np.ones((3, 1, 1))},
        "action": {"mean": np.zeros(2), "std": np.ones(2)},
    }
    path = tmp_path_factory.mktemp("act")
    torch.manual_seed(0)
    get_policy_class("act")(cfg).save_pretrained(path)
    for processor in make_pre_post_processors(cfg, dataset_stats=stats):
        processor.save_pretrained(path)
    return path


class Host:
    def __init__(self, **values):
        self.values = values
        self.logged: list[tuple[str, str]] = []
        self.logger = self

    def declare(self, name, default, description="", read_only=False):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]

    def info(self, msg):
        self.logged.append(("info", msg))

    def warning(self, msg):
        self.logged.append(("warning", msg))

    def error(self, msg):
        self.logged.append(("error", msg))


@pytest.fixture
def model(checkpoint):
    model = LeRobotPolicyModel()
    host = Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu"})
    model.setup(host)
    model.host = host
    yield model
    model.teardown()


def _features(image_shape=(32, 32, 3)):
    rng = np.random.default_rng(0)
    return {
        "observation.state": rng.standard_normal(2).astype(np.float32),
        "observation.images.top": rng.integers(0, 256, image_shape, dtype=np.uint8),
    }


def test_the_model_is_a_policy_model():
    assert isinstance(LeRobotPolicyModel(), PolicyModel)


def test_a_checkpoint_loads_from_its_own_config_and_answers_with_a_chunk(model):
    reply = model.predict(InferenceRequest("s", "r1", "pick", _features()))
    assert reply.request_id == "r1"
    assert reply.actions.shape == (CHUNK, 2)
    assert reply.actions.dtype == np.float32
    assert reply.execution_steps == CHUNK
    assert reply.language == {}  # ACT predicts no text


def test_the_model_reports_lerobots_capabilities_for_the_checkpoint(model):
    caps = model.capabilities()
    assert (caps.observation_frames, caps.execution_steps) == (1, CHUNK)
    assert caps.query_kinds == ()
    assert "action (2,)" in caps.description
    assert f"{CHUNK} of {CHUNK} steps per chunk" in caps.description


def test_lerobot_serves_the_robot_type_of_the_contract_stored_with_the_checkpoint(checkpoint, tmp_path, monkeypatch):
    # A policy that conditions on the embodiment reads it from each batch.
    stored = tmp_path / "act"
    shutil.copytree(checkpoint, stored)
    (stored / "rosetta_contract.yaml").write_text("robot_type: so101\nfps: 30\n")
    configs = []
    load = model_mod.load_deployment
    monkeypatch.setattr(model_mod, "load_deployment", lambda cfg: (configs.append(cfg), load(cfg))[1])
    model = LeRobotPolicyModel()
    model.setup(Host(pretrained_name_or_path=str(stored), **{"model.device": "cpu"}))
    model.teardown()
    assert [cfg.robot_type for cfg in configs] == ["so101"]


def test_a_hub_checkpoint_reports_the_contract_stored_in_its_snapshot(checkpoint, tmp_path, monkeypatch):
    # Only the model knows where the Hub id resolved. Before, the inference
    # node looked for the contract under the repo id and sent none, so the
    # runner skipped its check.
    snapshot = tmp_path / "snapshot"
    shutil.copytree(checkpoint, snapshot)
    (snapshot / "rosetta_contract.yaml").write_text("fps: 30\n")
    monkeypatch.setattr(model_mod, "snapshot_download", lambda repo, revision=None: str(snapshot))
    model = LeRobotPolicyModel()
    model.setup(Host(pretrained_name_or_path="user/act", **{"model.device": "cpu"}))
    assert model.capabilities().contract == "fps: 30\n"
    model.teardown()


@pytest.fixture(scope="module")
def renamed_checkpoint(tmp_path_factory, checkpoint):
    """The fixture checkpoint as lerobot-train --rename_map leaves it: inputs under its own names, the map saved."""
    path = tmp_path_factory.mktemp("renamed")
    shutil.copytree(checkpoint, path, dirs_exist_ok=True)
    rename = {"observation.images.top": "observation.images.camera1"}
    config = json.loads((path / "config.json").read_text())
    config["input_features"] = {rename.get(k, k): v for k, v in config["input_features"].items()}
    (path / "config.json").write_text(json.dumps(config))
    pre = json.loads((path / "policy_preprocessor.json").read_text())
    for step in pre["steps"]:
        if step["registry_name"] == "rename_observations_processor":
            step["config"]["rename_map"] = rename
    (path / "policy_preprocessor.json").write_text(json.dumps(pre))
    return path  # ACT's weights don't name its inputs, so they load as they are


def test_a_checkpoint_trained_under_other_names_reads_the_runners_keys(model, renamed_checkpoint):
    # LeRobot 0.7 serves the checkpoint's names and leaves the rename to the
    # client, so a SmolVLA fine-tuned onto camera1 refused the runner's keys.
    # Same weights, so the same chunk means each input reached its own slot.
    expected = model.predict(InferenceRequest("s", "r1", "pick", _features())).actions
    renamed = LeRobotPolicyModel()
    renamed.setup(Host(pretrained_name_or_path=str(renamed_checkpoint), **{"model.device": "cpu"}))
    try:
        actual = renamed.predict(InferenceRequest("s", "r1", "pick", _features())).actions
    finally:
        renamed.teardown()
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_serving_other_inputs_than_the_checkpoints_is_logged(renamed_checkpoint):
    # The configure line names the checkpoint's inputs; this names what a run gets.
    host = Host(pretrained_name_or_path=str(renamed_checkpoint), **{"model.device": "cpu"})
    model = LeRobotPolicyModel()
    model.setup(host)
    features = {**_features(), "observation.images.side": np.zeros((32, 32, 3), np.uint8)}
    try:
        model.predict(InferenceRequest("s", "r1", "pick", features))
        model.predict(InferenceRequest("s", "r2", "pick", features))
    finally:
        model.teardown()
    serving = [msg for level, msg in host.logged if msg.startswith("Serving")]
    assert serving == [
        "Serving observation.state (2,), observation.images.top as observation.images.camera1 (32, 32, 3); "
        "not served: observation.images.side"
    ]


def test_a_key_the_checkpoint_doesnt_take_is_left_out(model):
    # LeRobot refuses a request whose keys differ from what it serves.
    features = {**_features(), "observation.images.side": np.zeros((32, 32, 3), np.uint8)}
    reply = model.predict(InferenceRequest("s", "r1", "pick", features))
    assert reply.actions.shape == (CHUNK, 2)


def test_an_input_act_cant_do_without_is_refused_with_lerobots_reason(model):
    # ACT takes every input it was trained on; SmolVLA would serve a subset.
    features = {"observation.state": _features()["observation.state"]}
    with pytest.raises(ValueError, match="must exactly match policy input_features"):
        model.predict(InferenceRequest("s", "r1", "pick", features))
    # The runner served so far stays.
    assert model.predict(InferenceRequest("s", "r2", "pick", _features())).actions.shape == (CHUNK, 2)


def test_text_the_policy_predicts_reaches_the_reply_by_style(model, monkeypatch):
    # ACT predicts no text, so its real chunk is given the prediction a language policy returns.
    runner = model._predictor._runner
    predict = runner.predict
    monkeypatch.setattr(
        runner,
        "predict",
        lambda *a, **k: dataclasses.replace(predict(*a, **k), prediction={"language": {"subtask": ["grasp the cube"]}}),
    )
    assert model.predict(InferenceRequest("s", "r1", "pick", _features())).language == {"subtask": "grasp the cube"}


def test_a_question_to_a_checkpoint_without_a_text_head_fails_with_lerobots_reason(model):
    request = InferenceRequest("s", "q1", "pick", _features(), query_kind="vqa", query_text="how many cubes?")
    with pytest.raises(ValueError, match="does not support text queries"):
        model.predict(request)


def test_a_question_is_answered_under_its_kind_with_no_actions(model, monkeypatch):
    asked = []
    monkeypatch.setattr(
        model._predictor._runner, "query", lambda observation, *, kind, text: asked.append((kind, text)) or "three"
    )
    reply = model.predict(InferenceRequest("s", "q1", "pick", _features(), query_kind="vqa", query_text="how many?"))
    assert asked == [("vqa", "how many?")]
    assert (reply.request_id, reply.language, reply.execution_steps) == ("q1", {"vqa": "three"}, 0)
    assert reply.actions.shape == (0, 2)


def test_language_from_a_checkpoint_that_predicts_none_fails_setup(checkpoint):
    model = LeRobotPolicyModel()
    host = Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu", "model.language": True})
    with pytest.raises(ValueError, match="no text capability"):
        model.setup(host)
    model.teardown()


def test_execution_n_action_steps_shortens_the_chunk_the_model_answers_with(checkpoint):
    model = LeRobotPolicyModel()
    host = Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu", "execution.n_action_steps": 2})
    model.setup(host)
    try:
        reply = model.predict(InferenceRequest("s", "r1", "pick", _features()))
    finally:
        model.teardown()
    assert reply.execution_steps == 2
    assert reply.actions.shape == (2, 2)  # LeRobot's PolicyRunner replies with the executed slice only


RELATIVE_CONTRACT = """
robot_type: test
robot_interface: ros2
fps: 30
observations:
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]
    apply: [rad2deg]
actions:
  action:
    channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: receive}
    select: [position.j1, position.j2]
"""


REORDERED_CONTRACT = """
robot_type: test
robot_interface: ros2
fps: 30
observations:
  observation.state:
    - group: arm
      channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1]
    - group: gripper
      channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j2]
actions:
  action:
    - group: gripper
      channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j2]
    - group: arm
      channel: {topic: /cmd, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: receive}
      select: [position.j1]
"""


@pytest.mark.parametrize(
    ("contract_text", "match"),
    [
        # A state in degrees under actions in radians would move the arm wrongly.
        pytest.param(
            RELATIVE_CONTRACT,
            r"don't correspond: action\[0\] \(position.j1\) has no apply that changes values",
            id="units",
        ),
        # LeRobot adds state[i] to action[i], so the arm would move by the gripper's state.
        pytest.param(REORDERED_CONTRACT, r"group arm is at action\[1:2\] but observation.state\[0:1\]", id="order"),
    ],
)
def test_a_relative_action_checkpoint_whose_contract_doesnt_correspond_fails_setup(
    checkpoint, tmp_path, contract_text, match
):
    # The policy adds its offsets to the state.
    relative = tmp_path / "relative"
    shutil.copytree(checkpoint, relative)
    config = json.loads((relative / "config.json").read_text())
    (relative / "config.json").write_text(json.dumps({**config, "use_relative_actions": True}))
    (relative / "rosetta_contract.yaml").write_text(contract_text)
    model = LeRobotPolicyModel()
    with pytest.raises(ValueError, match=match):
        model.setup(Host(pretrained_name_or_path=str(relative), **{"model.device": "cpu"}))
    model.teardown()


def test_rtc_on_a_checkpoint_that_cannot_do_it_fails_setup_with_lerobots_reason(checkpoint):
    model = LeRobotPolicyModel()
    host = Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu", "execution.rtc_mode": "guided"})
    with pytest.raises(ValueError, match="Unsupported execution mode"):
        model.setup(host)
    model.teardown()


@pytest.fixture
def rtc_model(checkpoint, monkeypatch):
    """The ACT checkpoint behind ``execution.rtc_mode: guided``, its runner standing in for an RTC one.

    ACT can't do RTC and an RTC policy is a VLM download, so the runner loads
    in chunk mode and its predict records what it was asked, answering with
    ACT's chunk and, as RTC does, the chunk's model-space rows (here x10).
    """
    load = model_mod.load_policy
    monkeypatch.setattr(model_mod, "load_policy", lambda *a, rtc_mode, **k: load(*a, rtc_mode="", **k))
    model = LeRobotPolicyModel()
    model.setup(
        Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu", "execution.rtc_mode": "guided"})
    )
    runner = model._predictor._runner
    predict = runner.predict
    model.asked = []

    def rtc_predict(observation, *, mode, **continuation):
        model.asked.append((mode, continuation))
        chunk = predict(observation)
        return dataclasses.replace(chunk, model_actions=chunk.canonical_actions * 10)

    monkeypatch.setattr(runner, "predict", rtc_predict)
    yield model
    model.teardown()


def test_rtc_continues_the_plan_with_the_model_space_rows_of_the_reply_it_names(rtc_model):
    first = rtc_model.predict(InferenceRequest("s", "r1", "pick", _features()))
    plan = Plan(reply_id="r1", played=1, remaining=first.actions[1:], delay=2)
    rtc_model.predict(InferenceRequest("s", "r2", "pick", _features(), plan=plan))

    (mode, fresh), (_, continued) = rtc_model.asked
    assert mode is ExecutionMode.RTC_GUIDED
    assert fresh == {}  # nothing to continue yet
    assert continued["model_continuation"].tolist() == (first.actions[1:] * 10).tolist()
    assert continued["canonical_continuation"].tolist() == first.actions[1:].tolist()
    assert continued["inference_delay"] == 2


@pytest.mark.parametrize("reset", [False, True], ids=["unknown-reply", "after-reset"])
def test_rtc_predicts_afresh_when_the_planned_reply_is_not_kept(rtc_model, reset):
    first = rtc_model.predict(InferenceRequest("s", "r1", "pick", _features()))
    if reset:
        rtc_model.reset()
    reply_id = "r1" if reset else "elsewhere"
    plan = Plan(reply_id=reply_id, played=1, remaining=first.actions[1:], delay=2)
    rtc_model.predict(InferenceRequest("s", "r2", "pick", _features(), plan=plan))
    assert rtc_model.asked[-1][1] == {}


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))],
)
def test_features_as_torch_tensors_give_the_chunk_numpy_gives(model, device):
    host = _features()
    expected = model.predict(InferenceRequest("s", "r1", "", host)).actions
    model.reset()
    tensors = {key: torch.from_numpy(value).to(device) for key, value in host.items()}
    actual = model.predict(InferenceRequest("s", "r2", "", tensors)).actions
    np.testing.assert_allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("as_tensor", [False, True], ids=["numpy", "torch"])
def test_an_image_of_another_size_is_refused_naming_it(model, as_tensor):
    features = _features(image_shape=(16, 16, 3))
    if as_tensor:
        features = {key: torch.from_numpy(value) for key, value in features.items()}
    with pytest.raises(ValueError, match="shape differs from checkpoint: observation.images.top"):
        model.predict(InferenceRequest("s", "r1", "", features))


def test_lerobot_logs_reach_the_host_until_teardown(checkpoint):
    model = LeRobotPolicyModel()
    host = Host(pretrained_name_or_path=str(checkpoint), **{"model.device": "cpu"})
    model.setup(host)
    logging.getLogger("lerobot.policies").warning("queue overflow")
    model.teardown()
    logging.getLogger("lerobot.policies").warning("after teardown")
    assert ("warning", "queue overflow") in host.logged
    assert not any(msg == "after teardown" for _, msg in host.logged)


class FakeClassifier(torch.nn.Module):
    """Stands in for LeRobot's Classifier, whose encoder would download from the Hub."""

    batches: list = []

    @classmethod
    def from_pretrained(cls, path, config):
        return cls()

    def predict_reward(self, batch, threshold):
        # Reads its images by key, as LeRobot's Classifier.predict_reward does.
        images = {key: v for key, v in batch.items() if key.startswith("observation.images.")}
        FakeClassifier.batches.append({key: (tuple(v.shape), round(v.mean().item(), 4)) for key, v in images.items()})
        return torch.tensor([1.0])


@pytest.fixture
def classifier_checkpoint(tmp_path, monkeypatch):
    """A classifier trained at 16x16 on images whose stats were mean 0.5, std 0.25, as lerobot-train saves one."""
    config = RewardClassifierConfig(
        input_features={"observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 16, 16))}, device="cpu"
    )
    config.save_pretrained(tmp_path)
    stats = {"observation.images.top": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)}}
    preprocessor, _ = make_classifier_processor(config, dataset_stats=stats)
    preprocessor.save_pretrained(tmp_path)
    monkeypatch.setattr(model_mod, "get_reward_model_class", lambda name: FakeClassifier)
    FakeClassifier.batches = []
    return tmp_path


def test_a_reward_classifier_sees_each_image_as_it_was_trained_on(classifier_checkpoint):
    classifier = LeRobotPolicyModel()
    classifier.setup(Host(pretrained_name_or_path=str(classifier_checkpoint), **{"model.device": "cpu"}))

    # A white 32x32 image (the contract's size): scaled to 1.0, resized to the
    # trained 16x16, and normalized with the training stats, (1.0 - 0.5) / 0.25.
    white = {"observation.images.top": np.full((32, 32, 3), 255, dtype=np.uint8)}
    reply = classifier.predict(InferenceRequest("s", "r1", "", white))

    assert (reply.actions.tolist(), reply.execution_steps) == ([[1.0]], 1)
    assert FakeClassifier.batches == [{"observation.images.top": ((1, 3, 16, 16), 2.0)}]


def test_a_reward_classifier_refuses_a_question(classifier_checkpoint):
    classifier = LeRobotPolicyModel()
    classifier.setup(Host(pretrained_name_or_path=str(classifier_checkpoint), **{"model.device": "cpu"}))
    request = InferenceRequest("s", "q1", "", {}, query_kind="vqa", query_text="did it work?")
    with pytest.raises(ValueError, match="reward classifier answers no questions"):
        classifier.predict(request)


def test_a_classifier_checkpoint_without_its_preprocessor_fails_setup(classifier_checkpoint):
    (classifier_checkpoint / "classifier_preprocessor.json").unlink()
    with pytest.raises(FileNotFoundError, match="classifier_preprocessor.json"):
        LeRobotPolicyModel().setup(Host(pretrained_name_or_path=str(classifier_checkpoint), **{"model.device": "cpu"}))
