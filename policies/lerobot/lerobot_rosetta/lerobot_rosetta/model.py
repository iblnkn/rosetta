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

"""A LeRobot checkpoint as a rosetta :class:`~rosetta.policies.protocols.PolicyModel`.

Registered as ``lerobot`` under ``rosetta.policy_models``, so
``inference_node`` loads it with ``framework: lerobot``. LeRobot's own
``load_deployment`` loads and warms the checkpoint, through a ``ServerConfig``
whose Zenoh endpoint is a placeholder this process never opens. Each request
is answered by the ``PolicyRunner`` it returns. Features in device memory are
copied to the host first: LeRobot 0.7's runner reads numpy.

The checkpoint describes what it takes: one feature per entry in its
config's ``input_features`` and one ``action``. It loads and warms on those.
No contract is needed here; the runner that sends the requests owns the robot
side, and its requests say what it sends. When a request's observations
differ from what is served, under other names or at other shapes, LeRobot's
runner is rebuilt around the loaded policy to serve them: each key under the
name the checkpoint was trained to read it by, through the rename map
``lerobot-train --rename_map`` saved in its preprocessor (LeRobot 0.7 clears
that map when it serves and leaves the renaming to the client), at the shape
it arrives in, and logged as ``Serving <key> as <name> <shape>, ...``. A key
the checkpoint doesn't take is left out. Whether a
checkpoint input may be missing, and whether an image may be another size,
is the policy's to say, and LeRobot refuses the request otherwise: SmolVLA
takes a subset of its cameras at any size, ACT takes neither.

With ``execution.rtc_mode`` set, each chunk is predicted with LeRobot's
real-time chunking (RTC), continuing the plan the request carries: the rows
the robot was still going to play, in robot units. Their model-space copy
never leaves this process; it is the ``model_actions`` LeRobot returned
with the reply the plan names, kept here per session.

A ``reward_classifier`` checkpoint answers each request with one reward
instead of a chunk, as LeRobot's ``Classifier.predict_reward`` gives it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download
from lerobot.configs import PreTrainedConfig
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.types import FeatureType
from lerobot.inference import ExecutionMode, FeatureSpec, ObservationSnapshot, PolicyRunner, QueryKind
from lerobot.policies import RTCConfig
from lerobot.processor import PolicyProcessorPipeline, RenameObservationsProcessorStep
from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep
from lerobot.remote_inference.configs import ExecutionConfig, LanguageConfig, ModelConfig, ServerConfig
from lerobot.remote_inference.deployment import load_deployment
from lerobot.rewards.factory import get_reward_model_class
from lerobot.transport.zenoh import ZenohConfig
from lerobot.utils.constants import POLICY_PREPROCESSOR_DEFAULT_NAME

from lerobot_rosetta.device import resolve_policy_device
from rosetta.arrays import to_host
from rosetta.contract.schema import parse_contract
from rosetta.contract.sidecar import CONTRACT_SIDECAR_FILENAME, checkpoint_contract
from rosetta.contract.specs import iter_policy_specs
from rosetta.frames.layout import FrameLayout, relative_action_correspondence
from rosetta.policies.inference import InferenceReply, InferenceRequest, ModelCapabilities

__all__ = ["LeRobotPolicyModel", "checkpoint_features", "load_policy"]

SEMANTICS = "rosetta"
"""LeRobot requires a non-empty feature convention. Rosetta's is the contract
the runner sends features through, so the string itself carries nothing."""

REWARD_CLASSIFIER = "reward_classifier"
"""The ``type`` a LeRobot reward-classifier checkpoint's config.json records."""

REWARD_THRESHOLD = 0.5
"""Probability above which a binary classifier's reward is 1, as LeRobot's compute_reward uses."""

PREPROCESSOR_FILE = "classifier_preprocessor.json"
"""The preprocessor lerobot-train saves beside a reward classifier: normalization with the training stats."""

REPLIES_KEPT = 2
"""Recent replies whose model-space actions RTC can continue: the newest, and the one before it,
which the robot keeps playing when it drops the newest as entirely past."""


def checkpoint_features(policy_cfg: PreTrainedConfig) -> tuple[tuple[FeatureSpec, ...], FeatureSpec]:
    """The features ``policy_cfg`` takes, and its action, as LeRobot's ``PolicyRunner`` checks them.

    A VISUAL ``(C, H, W)`` input is an ``rgb`` ``(H, W, C)`` uint8 image; any
    other input is a float32 tensor of the checkpoint's shape. LeRobot 0.7
    serves RGB inputs only: a checkpoint with a one-channel (depth) input is
    refused here, before LeRobot's own feature check does with a vaguer
    message.
    """
    features = []
    for name, feature in policy_cfg.input_features.items():
        if feature.type is FeatureType.VISUAL:
            c, h, w = feature.shape
            if c == 1:
                raise ValueError(
                    f"LeRobot 0.7.0 serves RGB inputs only; {name} is a depth input. Train and port with depth, "
                    f"but a checkpoint that takes it cannot run live yet."
                )
            features.append(FeatureSpec(name, (h, w, c), "uint8", kind="rgb", semantics=SEMANTICS))
        else:
            features.append(FeatureSpec(name, tuple(feature.shape), "float32", semantics=SEMANTICS))
    names = tuple(getattr(policy_cfg, "action_feature_names", None) or ())
    action = FeatureSpec("action", tuple(policy_cfg.action_feature.shape), "float32", names=names, semantics=SEMANTICS)
    return tuple(features), action


def _trained_rename_map(path: Path, filename: str) -> dict[str, str]:
    """The observation renames a checkpoint was trained with: its saved preprocessor's rename step.

    ``lerobot-train --rename_map`` saves the map there. Empty when the
    checkpoint has no such step or no ``filename``.
    """
    if not (path / filename).is_file():
        return {}
    pipeline = PolicyProcessorPipeline.from_pretrained(
        path, config_filename=filename, overrides={"device_processor": {"device": "cpu"}}
    )
    step = next((step for step in pipeline.steps if isinstance(step, RenameObservationsProcessorStep)), None)
    return dict(step.rename_map) if step is not None else {}


def _resolve(repo_or_path: str, revision: str | None) -> Path:
    """A local checkpoint directory as-is, or a Hub repo downloaded to the cache."""
    path = Path(repo_or_path).expanduser()
    if path.is_dir():
        return path.resolve()
    return Path(snapshot_download(repo_or_path, revision=revision or None))


def load_policy(
    repo_or_path: str,
    *,
    device: str,
    revision: str | None = None,
    tf32: bool | None = True,
    n_action_steps: int | None = None,
    language: bool = False,
    rtc_mode: str = "",
    rtc_horizon: int = 10,
    robot_type: str = "",
) -> PolicyRunner:
    """Load and warm ``repo_or_path`` with LeRobot's ``load_deployment``, in chunk mode or one RTC mode.

    ``rtc_mode`` ``guided`` or ``trained`` serves LeRobot's ``rtc_guided`` or
    ``rtc_trained`` mode alone, continuing ``rtc_horizon`` queued actions;
    LeRobot refuses a checkpoint that can't. ``robot_type`` goes into each
    batch, for a policy that conditions on the embodiment.

    ``load_deployment`` takes a ``ServerConfig``, whose Zenoh endpoint it
    validates but never opens, so the endpoint here is a placeholder.
    """
    path = _resolve(repo_or_path, revision)
    policy_cfg = PreTrainedConfig.from_pretrained(path)
    features, action = checkpoint_features(policy_cfg)
    fps = getattr(policy_cfg, "fps", None) or 30.0  # only sets capabilities.action_interval, which nothing here reads
    cfg = ServerConfig(
        deployment="rosetta",
        model=ModelConfig(repo_or_path=str(path), revision=revision, device=device, tf32=tf32),
        execution=ExecutionConfig(
            action_fps=fps,
            n_action_steps=n_action_steps,
            supported_modes=[f"rtc_{rtc_mode}" if rtc_mode else "chunk"],
            rtc=RTCConfig(mode=rtc_mode or "guided", execution_horizon=rtc_horizon),
        ),
        language=LanguageConfig(enabled=language),
        zenoh=ZenohConfig(listen_endpoints=["tcp/127.0.0.1:0"]),
        semantics=SEMANTICS,
        robot_type=robot_type,
        features=list(features),
        action_feature=action,
    )
    runner, _identity = load_deployment(cfg)
    return runner


class _ToHostLogger(logging.Handler):
    """LeRobot's Python log records, on the host's logger (so a ROS host puts them on /rosout)."""

    def __init__(self, logger: Any) -> None:
        super().__init__(logging.INFO)
        self._logger = logger

    def emit(self, record: logging.LogRecord) -> None:
        level = record.levelno
        log = (
            self._logger.error
            if level >= logging.ERROR
            else self._logger.warning
            if level >= logging.WARNING
            else self._logger.info
        )
        log(self.format(record))


class _ChunkPolicy:
    """A LeRobot policy: one chunk of actions per request."""

    def __init__(
        self,
        path: Path,
        *,
        device: str,
        revision,
        tf32,
        n_action_steps,
        language: bool,
        rtc_mode: str,
        rtc_horizon: int,
        robot_type: str,
        logger: Any,
    ) -> None:
        self._logger = logger
        self._runner = load_policy(
            str(path),
            device=device,
            revision=revision,
            tf32=tf32,
            n_action_steps=n_action_steps,
            language=language,
            rtc_mode=rtc_mode,
            rtc_horizon=rtc_horizon,
            robot_type=robot_type,
        )
        served = self._runner.capabilities.features
        self._taken = {feature.name: feature for feature in served}  # the checkpoint's own inputs
        self._rename = _trained_rename_map(path, f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
        self._shapes = {feature.name: tuple(feature.shape) for feature in served}  # what requests arrive as
        self._names = {name: name for name in self._shapes}  # each request key's served name
        self._mode = ExecutionMode(f"rtc_{rtc_mode}") if rtc_mode else ExecutionMode.CHUNK
        self._model_actions: dict[str, torch.Tensor] = {}  # request_id -> the reply's model-space rows
        caps = self._runner.capabilities
        steps = (
            f"{caps.prediction_steps} steps per chunk, {self._mode.value} over {caps.rtc_horizon}"
            if rtc_mode
            else f"{caps.execution_steps} of {caps.prediction_steps} steps per chunk"
        )
        self.description = (
            f"{', '.join(f'{f.name} {f.shape}' for f in caps.features)} -> action {caps.action_feature.shape}, {steps}"
        )

    def _serve(self, arrays: dict[str, Any]) -> None:
        """Serve what ``arrays`` are, when it isn't what is served: LeRobot's runner, rebuilt around the loaded policy.

        Each key is served under the checkpoint's rename-map name for it, at
        the shape it arrives in, and a key the checkpoint doesn't take is left
        out. The constructor validates and loads nothing, so the weights and
        processors stay. It refuses what the policy can't take, with
        LeRobot's reason, and the runner served so far stays.
        """
        shapes = {key: tuple(value.shape) for key, value in arrays.items()}
        if shapes == self._shapes:
            return
        names = {key: self._rename.get(key, key) for key in arrays}
        names = {key: name for key, name in names.items() if name in self._taken}
        features = tuple(dataclasses.replace(self._taken[name], shape=shapes[key]) for key, name in names.items())
        old = self._runner
        caps = old.capabilities
        self._runner = PolicyRunner(
            old.policy,
            old.preprocessor,
            old.postprocessor,
            action_interval=caps.action_interval,
            features=features,
            action_feature=caps.action_feature,
            modes=caps.modes,
            language_processors=old.language_processors,
            robot_type=old.robot_type,
            max_text_input=old.max_text_input,
            max_text_output=old.max_text_output,
            language_enabled=caps.language,
        )
        self._shapes, self._names = shapes, names
        served = ", ".join(
            f"{key} {shapes[key]}" if key == name else f"{key} as {name} {shapes[key]}" for key, name in names.items()
        )
        unused = sorted(set(arrays) - set(names))
        self._logger.info(f"Serving {served}" + (f"; not served: {', '.join(unused)}" if unused else ""))

    def predict(self, request: InferenceRequest) -> InferenceReply:
        self._serve(request.features)
        observation = ObservationSnapshot(
            {self._names[key]: to_host(value) for key, value in request.features.items() if key in self._names},
            0.0,
            request.task,
            observation_id=request.request_id,
        )
        if request.query_kind:
            # LeRobot answers on its own language processors, apart from the chunk
            # state, and refuses a checkpoint with no text head or a kind it lacks.
            answer = self._runner.query(observation, kind=request.query_kind, text=request.query_text)
            return InferenceReply(
                request_id=request.request_id,
                actions=np.zeros((0, self._runner.capabilities.action_feature.shape[0]), np.float32),
                execution_steps=0,
                language={request.query_kind: answer},
            )
        chunk = self._runner.predict(observation, mode=self._mode, **self._continuation(request))
        if chunk.model_actions is not None:
            self._model_actions[request.request_id] = chunk.model_actions
            while len(self._model_actions) > REPLIES_KEPT:
                del self._model_actions[next(iter(self._model_actions))]
        # One environment per request, so each style's batch holds one text.
        language = (chunk.prediction or {}).get("language", {})
        return InferenceReply(
            request_id=request.request_id,
            actions=chunk.canonical_actions.numpy(),
            execution_steps=chunk.execution_steps,
            language={style: texts[0] for style, texts in language.items() if texts},
        )

    def capabilities(self) -> ModelCapabilities:
        """LeRobot's own capabilities for the checkpoint, with one observation frame.

        LeRobot 0.7's runner serves only policies that need nothing but the
        current observation (``current_observation_only``).
        """
        caps = self._runner.capabilities
        execution = caps.execution_steps if self._mode is ExecutionMode.CHUNK else caps.prediction_steps
        return ModelCapabilities(
            execution_steps=execution,
            query_kinds=tuple(kind.value for kind in QueryKind) if caps.language else (),
            description=self.description,
        )

    def _continuation(self, request: InferenceRequest) -> dict[str, Any]:
        """RTC's arguments for continuing ``request.plan``: none in chunk mode, or with no plan to continue."""
        plan = request.plan
        kept = self._model_actions.get(plan.reply_id) if plan is not None else None
        if self._mode is ExecutionMode.CHUNK or kept is None:
            return {}
        model = kept[plan.played : plan.played + len(plan.remaining)]
        delay = plan.delay
        if self._mode is ExecutionMode.RTC_TRAINED:
            caps = self._runner.capabilities
            delay = min(delay, caps.training_max_delay, len(model), caps.rtc_horizon)
        return {
            "model_continuation": model,
            "canonical_continuation": torch.from_numpy(np.asarray(plan.remaining[: len(model)], np.float32)),
            "inference_delay": delay,
        }

    def reset(self) -> None:
        self._runner.reset(full=True)
        self._model_actions.clear()


class _RewardClassifier:
    """A LeRobot reward classifier: one reward per request, as a one-step chunk.

    Each image is prepared as it was in training: scaled to [0, 1] and resized
    to the trained size (what LeRobot's dataset loader and the contract's
    ``resize`` do), then run through the preprocessor ``lerobot-train`` saved
    in the checkpoint, which normalizes it with the training data's stats.
    ``predict_reward`` then thresholds the classifier's output.
    """

    def __init__(self, path: Path, *, device: str) -> None:
        config = RewardModelConfig.from_pretrained(path)
        config.device = device  # load straight onto it
        self._model = get_reward_model_class(REWARD_CLASSIFIER).from_pretrained(path, config=config)
        self._model.to(device).eval()
        saved = path / PREPROCESSOR_FILE
        if not saved.is_file():
            raise FileNotFoundError(
                f"The reward classifier checkpoint {path} has no {PREPROCESSOR_FILE}, the preprocessor "
                f"lerobot-train saves with its normalization stats"
            )
        self._preprocessor = PolicyProcessorPipeline.from_pretrained(
            path, config_filename=PREPROCESSOR_FILE, overrides={"device_processor": {"device": device}}
        )
        self._device = device
        self._sizes = {
            key: tuple(feature.shape[1:])
            for key, feature in config.input_features.items()
            if feature.type is FeatureType.VISUAL
        }
        self.description = f"{', '.join(f'{k} {v}' for k, v in self._sizes.items())} -> reward"

    def predict(self, request: InferenceRequest) -> InferenceReply:
        if request.query_kind:
            raise ValueError("A reward classifier answers no questions")
        missing = sorted(set(self._sizes) - set(request.features))
        if missing:
            raise ValueError(f"The reward classifier takes {sorted(self._sizes)}; the request has no {missing}")
        batch = {}
        for key, size in self._sizes.items():
            image = torch.from_numpy(to_host(request.features[key]).copy())
            image = image.to(self._device).permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255)
            if tuple(image.shape[-2:]) != size:
                image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
            batch[key] = image
        with torch.inference_mode():
            reward = self._model.predict_reward(self._preprocessor(batch), threshold=REWARD_THRESHOLD)
        return InferenceReply(
            request_id=request.request_id,
            actions=reward.detach().reshape(1, 1).to("cpu", torch.float32).numpy(),
            execution_steps=1,
        )

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(execution_steps=1, description=self.description)

    def reset(self) -> None:
        pass


def _robot_type(contract: str) -> str:
    """The ``robot_type`` of the contract stored with the checkpoint, the one its dataset was written with."""
    data = yaml.safe_load(contract) if contract else None
    return str(data.get("robot_type", "")) if isinstance(data, dict) else ""


def _checkpoint_type(path: Path) -> str:
    return json.loads((path / "config.json").read_text()).get("type", "")


def _check_relative_actions(path: Path, logger: Any) -> None:
    """Refuse a relative-action checkpoint whose stored contract's state and action don't correspond.

    The policy adds its predicted offsets to the state, so each action value
    must be its state value's quantity in its units. Positions it keeps
    absolute (``relative_exclude_joints``) aren't paired. Without a contract
    in the checkpoint there is nothing to check, which is said once.
    """
    config = json.loads((path / "config.json").read_text())
    if not config.get("use_relative_actions"):
        return
    trained = checkpoint_contract(path)
    if trained is None:
        logger.warning(
            f"{path} predicts actions relative to the state and carries no {CONTRACT_SIDECAR_FILENAME}, so "
            "whether the runner's state and action correspond can't be checked"
        )
        return
    # Compared, never run: a downloaded checkpoint's codec modules aren't imported.
    stored = parse_contract(trained.read_text(encoding="utf-8"), source=str(trained), import_codecs=False)
    exclude = list(config.get("relative_exclude_joints") or [])

    def absolute(action):
        # LeRobot's own exclusion rule (a private method of LeRobot 0.7.0, which
        # compute_relative_action_stats uses too): False keeps a position absolute.
        mask = RelativeActionsProcessorStep(
            enabled=True, exclude_joints=exclude, action_names=list(action.names)
        )._build_mask(action.dim)
        return [i for i, relative in enumerate(mask) if not relative]

    # LeRobot subtracts state[i] from action[i], so paired groups must sit at one offset.
    problems, warnings = relative_action_correspondence(
        FrameLayout(list(iter_policy_specs(stored))), absolute=absolute, by_position=True
    )
    for warning in warnings:
        logger.warning(f"Relative actions: {warning}")
    if problems:
        raise ValueError(
            f"{path} predicts actions relative to the state, but its contract's state and action don't "
            "correspond: " + "; ".join(problems)
        )


class LeRobotPolicyModel:
    """Loads a LeRobot checkpoint at setup and answers requests with its action chunks, or its reward."""

    def __init__(self) -> None:
        self._predictor: _ChunkPolicy | _RewardClassifier | None = None
        self._log_handler: _ToHostLogger | None = None
        self._contract = ""

    def setup(self, host) -> None:
        """Declare the model settings, then load and warm the checkpoint."""
        _p = host.declare
        _p("pretrained_name_or_path", "", "Checkpoint to load: a local path or a Hub repo id", True)
        _p(
            "model.device",
            "cuda",
            "Device to run the model on (cuda, xpu, mps, cpu). One this machine lacks falls back to cpu",
            True,
        )
        _p("model.revision", "", "Hub revision of the checkpoint. Empty: the default branch", True)
        _p("model.tf32", True, "Allow TF32 matmuls and convolutions on Ampere and newer GPUs", True)
        _p(
            "execution.n_action_steps",
            0,
            "Actions of each predicted chunk to play. 0: the checkpoint's own n_action_steps",
            True,
        )
        _p(
            "execution.rtc_mode",
            "",
            "Continue the queued actions with LeRobot's real-time chunking: guided (any policy that supports RTC) "
            "or trained (a checkpoint trained for it). Empty: plain chunks",
            True,
        )
        _p(
            "execution.rtc_horizon",
            10,
            "Queued actions each RTC chunk continues, LeRobot's rtc.execution_horizon",
            True,
        )
        _p(
            "model.language",
            False,
            "Ask the checkpoint for the text it predicts beside its actions (subtask, plan, memory), "
            "returned on each reply. Fails setup for a checkpoint that predicts none",
            True,
        )

        self._log_handler = _ToHostLogger(host.logger)
        logging.getLogger("lerobot").addHandler(self._log_handler)

        pretrained = host.get("pretrained_name_or_path")
        if not pretrained:
            raise ValueError("pretrained_name_or_path is required: the checkpoint to load")
        requested = host.get("model.device")
        device = resolve_policy_device(requested)
        if device != requested:
            host.logger.warning(f"Device '{requested}' is unavailable on this machine; using '{device}'")
        start = time.perf_counter()
        revision = host.get("model.revision") or None
        path = _resolve(pretrained, revision)
        # Read here, where a Hub id has resolved to its snapshot.
        stored = checkpoint_contract(path)
        self._contract = stored.read_text(encoding="utf-8") if stored is not None else ""
        if _checkpoint_type(path) == REWARD_CLASSIFIER:
            self._predictor = _RewardClassifier(path, device=device)
        else:
            _check_relative_actions(path, host.logger)
            self._predictor = _ChunkPolicy(
                path,
                device=device,
                revision=revision,
                tf32=host.get("model.tf32"),
                n_action_steps=host.get("execution.n_action_steps") or None,
                language=host.get("model.language"),
                rtc_mode=host.get("execution.rtc_mode"),
                rtc_horizon=host.get("execution.rtc_horizon"),
                robot_type=_robot_type(self._contract),
                logger=host.logger,
            )
        host.logger.info(
            f"Loaded {pretrained} on {device} in {time.perf_counter() - start:.1f} s: {self._predictor.description}"
        )

    def predict(self, request: InferenceRequest) -> InferenceReply:
        """Predict one chunk (or one reward) for ``request``'s features."""
        return self._predictor.predict(request)

    def capabilities(self) -> ModelCapabilities:
        """What the loaded checkpoint takes and predicts, and the contract stored with it."""
        return dataclasses.replace(self._predictor.capabilities(), contract=self._contract)

    def reset(self) -> None:
        """Clear the policy's queued actions and the processors' state."""
        if self._predictor is not None:
            self._predictor.reset()

    def teardown(self) -> None:
        """Drop the model and stop forwarding LeRobot's logs."""
        self._predictor = None
        handler, self._log_handler = self._log_handler, None
        if handler is not None:
            logging.getLogger("lerobot").removeHandler(handler)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
