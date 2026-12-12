#!/usr/bin/env python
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

"""``rosetta-lerobot-train``: ``lerobot-train`` on recordings, through a Rosetta frame reader.

Every ``lerobot-train`` flag works. The ``--rosetta.*`` flags pick the data
instead of ``--dataset.repo_id``::

    rosetta-lerobot-train --rosetta.reader=rerun --rosetta.contract=robot.yaml \
        --rosetta.catalog_url=rerun+http://127.0.0.1:51234 --rosetta.dataset=my_task \
        --policy.type=act --output_dir=outputs/act

- ``--rosetta.reader``: a reader registered under ``rosetta.frame_readers``,
  such as ``rerun``.
- ``--rosetta.contract``: the contract's path.
- Any other ``--rosetta.<option>=<value>`` goes to the reader as a keyword
  argument. Rerun's are ``catalog_url``, ``dataset``, ``token``, ``segments``
  (comma-separated), ``manifest``, ``shuffle`` and ``shuffle_buffer``.

LeRobot 0.7 has no hook for another dataset, so this runs LeRobot's own
``lerobot_train.main()`` with two of its functions replaced:
``make_train_eval_datasets`` returns a :class:`~.view.LeRobotView` over the
reader, and ``save_checkpoint`` also copies the contract into each
checkpoint's ``pretrained_model/`` (and ``pretrained_model_ema/`` in an EMA
run), where ``policy_runner_node`` finds it at deployment
(:func:`rosetta.contract.sidecar.checkpoint_contract`).

The view is read by index, as a ported dataset is, so LeRobot's own sampler
shuffles, resumes exactly and shards across ranks, and
``--dataset.eval_split`` holds out episodes as it does for a ported dataset.
``--rosetta.shuffle=block`` (Rerun) streams instead
(``--dataset.streaming=true`` is set): Rerun reads contiguous blocks far
faster, but streaming has no eval split.
"""

from __future__ import annotations

import inspect
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from rosetta.contract.sidecar import CONTRACT_SIDECAR_FILENAME
from rosetta.data.registry import frame_reader_class, load_frame_reader

from .sidecar import READER_DATASET_NAMESPACE

__all__ = ["main", "split_rosetta_args"]

PATCHED = ("make_train_eval_datasets", "save_checkpoint")
"""The names in ``lerobot.scripts.lerobot_train`` this wrapper replaces."""


def split_rosetta_args(argv: list[str]) -> tuple[dict[str, str], list[str]]:
    """``--rosetta.<name>=<value>`` flags as a dict, and every other argument unchanged."""
    options: dict[str, str] = {}
    rest: list[str] = []
    for arg in argv:
        if arg.startswith("--rosetta."):
            name, sep, value = arg[len("--rosetta.") :].partition("=")
            if not sep or not name:
                raise SystemExit(f"Expected --rosetta.<name>=<value>, got {arg!r}")
            options[name.replace("-", "_")] = value
        else:
            rest.append(arg)
    return options, rest


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + "=") for arg in argv)


def _flag_value(argv: list[str], flag: str) -> str | None:
    """The value of the last ``flag=value`` in ``argv``, or None."""
    values = [arg.split("=", 1)[1] for arg in argv if arg.startswith(flag + "=")]
    return values[-1] if values else None


def _reader_options(cls: type, options: dict[str, str], cfg: Any) -> dict[str, Any]:
    """The reader's keyword options, plus ``num_workers`` when it takes one (Rerun's manifest must match)."""
    accepted = inspect.signature(cls).parameters
    if "num_workers" in accepted and "num_workers" not in options:
        options = {**options, "num_workers": cfg.num_workers}
    return options


READ_OBSERVATIONS = ("observation.state", "observation.environment_state")
"""The numeric observation keys LeRobot's policies read; images aside, every other one is ignored."""


def _check_keys(contract: Path) -> None:
    """Refuse the action keys LeRobot drops, and name the observation keys its policies ignore.

    LeRobot hands a policy ``action`` alone (``batch_to_transition`` keeps
    nothing else), so a policy trained on a contract with ``action.base``
    never learns to drive the base, and the chunk runner refuses the contract
    at deployment anyway.
    """
    from rosetta.contract.schema import load_contract
    from rosetta.contract.specs import iter_policy_specs
    from rosetta.frames.layout import FrameLayout

    layout = FrameLayout(list(iter_policy_specs(load_contract(contract))))
    dropped = [key for key in layout.keys if key.startswith("action.")]
    if dropped:
        raise SystemExit(
            f"{contract} has {', '.join(dropped)}, which LeRobot drops: a policy trains on one action vector, "
            "action. Give its sources to action as groups to train on them."
        )
    for key in layout.keys:
        if key.startswith("observation.") and layout[key].category == "numeric" and key not in READ_OBSERVATIONS:
            logging.warning(
                f"No LeRobot policy reads {key}. Give its sources to observation.state as groups to train on them."
            )


def _check_base(contract: Path, policy_cfg: Any, rename_map: dict[str, str] | None = None) -> None:
    """Hold the contract against the checkpoint ``policy_cfg`` fine-tunes, if any.

    A fine-tuned policy keeps the base's inputs (LeRobot fills
    ``input_features`` from the dataset only when they are empty), and LeRobot
    compares them with nothing. An input the base takes and the contract
    doesn't give is refused: the policy would see a blank image or a missing
    vector. A key the base doesn't take, and a vector or action of another
    width, are logged. So are values named otherwise than in the contract
    stored with the base; a base without one gets a line saying it can't be
    checked (LeRobot stores no feature names in a checkpoint).
    """
    pretrained = getattr(policy_cfg, "pretrained_path", None)
    if not pretrained:
        return
    from lerobot.configs.types import FeatureType

    from rosetta.contract.schema import load_contract, parse_contract
    from rosetta.contract.sidecar import checkpoint_contract, frame_digest, frame_name_changes
    from rosetta.contract.specs import iter_policy_specs
    from rosetta.errors import ContractValidationError
    from rosetta.frames.layout import FrameLayout

    running = load_contract(contract)
    renamed = rename_map or {}
    given = {renamed.get(k, k): f for k, f in FrameLayout(list(iter_policy_specs(running))).features().items()}
    taken = dict(policy_cfg.input_features or {})
    missing = sorted(set(taken) - set(given))
    if missing:
        raise SystemExit(
            f"{pretrained} takes {', '.join(missing)}, which {contract} doesn't give: the policy would see it blank "
            "or not at all. Give it in the contract, or map a key to it with --rename_map."
        )
    read = [k for k, f in given.items() if f["dtype"] in ("video", "depth") or k in READ_OBSERVATIONS]
    for key in sorted(read):
        if key not in taken:
            logging.warning(f"{pretrained} doesn't take {key}, so the policy won't use it")
    widths = [(key, taken[key].shape) for key in taken if taken[key].type is not FeatureType.VISUAL]
    if "action" in given:
        widths.append(("action", getattr(getattr(policy_cfg, "action_feature", None), "shape", None)))
    for key, shape in widths:
        if shape is not None and tuple(shape) != tuple(given[key]["shape"]):
            logging.warning(
                f"{pretrained} has {key} of shape {tuple(shape)} and {contract} gives {given[key]['shape']}"
            )

    trained = checkpoint_contract(pretrained)
    if trained is not None:
        try:
            base = parse_contract(trained.read_text(encoding="utf-8"), source=str(trained), import_codecs=False)
            changes = frame_name_changes(base, running)
            if frame_digest(base) != frame_digest(running):
                # Fine-tuning on other frames is allowed (another robot, another rate); deploying needs equal ones.
                changes.insert(
                    0,
                    f"{pretrained} was trained on other frames than {contract} gives (fps, or a stream's key, "
                    "dtype, shape or apply): the fine-tuned model will deploy only on this contract",
                )
        except ContractValidationError as e:
            changes = [f"{trained} can't be read here, so the values {pretrained} was trained on can't be checked: {e}"]
    else:
        changes = [
            f"{pretrained} carries no {CONTRACT_SIDECAR_FILENAME}, so whether it was trained on the same quantities "
            "can't be checked"
        ]
    for change in changes:
        logging.warning(change)


def _check_relative_actions(contract: Path, policy_cfg: Any) -> None:
    """Refuse a relative-action policy whose contract's state and action don't correspond.

    Such a policy trains on ``action[i] - state[i]``, so each action value must
    be its state value's quantity in its units. Positions LeRobot keeps
    absolute (``relative_exclude_joints``) aren't paired. Name mismatches are
    logged: core can't tell whether two names are one joint.
    """
    if not getattr(policy_cfg, "use_relative_actions", False):
        return
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

    from rosetta.contract.schema import load_contract
    from rosetta.contract.specs import iter_policy_specs
    from rosetta.frames.layout import FrameLayout, relative_action_correspondence

    exclude = list(getattr(policy_cfg, "relative_exclude_joints", None) or [])

    def absolute(action):
        # LeRobot's own exclusion rule (a private method of LeRobot 0.7.0, which
        # compute_relative_action_stats uses too): False keeps a position absolute.
        mask = RelativeActionsProcessorStep(
            enabled=True, exclude_joints=exclude, action_names=list(action.names)
        )._build_mask(action.dim)
        return [i for i, relative in enumerate(mask) if not relative]

    # LeRobot subtracts state[i] from action[i], so paired groups must sit at one offset.
    problems, warnings = relative_action_correspondence(
        FrameLayout(list(iter_policy_specs(load_contract(contract)))), absolute=absolute, by_position=True
    )
    for warning in warnings:
        logging.warning(f"Relative actions: {warning}")
    if problems:
        raise SystemExit(
            f"This policy predicts actions relative to the state, but {contract}'s state and action don't "
            "correspond:\n  " + "\n  ".join(problems)
        )


def main(argv: list[str] | None = None) -> None:
    from lerobot.distributed.utils import is_main_process
    from lerobot.scripts import lerobot_train
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR

    argv = list(sys.argv[1:] if argv is None else argv)
    options, rest = split_rosetta_args(argv)
    try:
        reader_name = options.pop("reader")
        contract = Path(options.pop("contract"))
    except KeyError as e:
        raise SystemExit(f"rosetta-lerobot-train needs --rosetta.{e.args[0]}=...") from None
    if not contract.is_file():
        raise SystemExit(f"Contract not found: {contract}")
    missing = [name for name in PATCHED if not hasattr(lerobot_train, name)]
    if missing:
        raise SystemExit(f"This LeRobot's lerobot_train has no {missing}; rosetta-lerobot-train needs lerobot 0.7.")

    if not _has_flag(rest, "--dataset.repo_id"):
        rest.append(f"--dataset.repo_id={READER_DATASET_NAMESPACE}/{reader_name}")
    # Block shuffle streams. Anything else is read by index, under LeRobot's
    # sampler: streaming an indexed view would train in episode order.
    streams = options.get("shuffle") == "block"
    if streams:
        # Checked here, before LeRobot's own check names a --dataset.streaming
        # the user never typed.
        if _flag_value(rest, "--dataset.eval_split") not in (None, "0", "0.0"):
            raise SystemExit(
                "--rosetta.shuffle=block streams, and streaming has no eval split. Pass --dataset.eval_split=0, "
                "or drop --rosetta.shuffle=block to read by index."
            )
        rest = [a for a in rest if not a.startswith("--dataset.streaming")]
        rest.append("--dataset.streaming=true")
    elif any(a.startswith("--dataset.streaming") and not a.endswith("=false") for a in rest):
        raise SystemExit(
            "rosetta-lerobot-train reads by index, with LeRobot's own sampler; --dataset.streaming is only for "
            "--rosetta.shuffle=block."
        )

    def make_train_eval_datasets(cfg):
        from lerobot.transforms import ImageTransforms

        from .view import LeRobotStreamView, LeRobotView, train_eval_views

        if streams and cfg.dataset.episodes is not None:
            raise ValueError(
                "--rosetta.shuffle=block streams every episode; drop --dataset.episodes, or drop "
                "--rosetta.shuffle=block to read by index."
            )
        _check_keys(contract)  # before any data is read
        _check_base(contract, cfg.trainable_config, cfg.rename_map)
        _check_relative_actions(contract, cfg.trainable_config)
        reader_cls = frame_reader_class(reader_name)
        reader = load_frame_reader(reader_name, contract=contract, **_reader_options(reader_cls, options, cfg))
        transforms = ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
        common = {"repo_id": cfg.dataset.repo_id, "use_imagenet_stats": cfg.dataset.use_imagenet_stats}
        if streams:
            stream = LeRobotStreamView(
                reader, cfg.trainable_config, image_transforms=transforms, seed=cfg.seed or 0, **common
            )
            return stream, None
        view = LeRobotView(reader, cfg.trainable_config, image_transforms=transforms, **common)
        return train_eval_views(
            view, episodes=cfg.dataset.episodes, eval_split=cfg.dataset.eval_split, image_transforms=transforms
        )

    original_save = lerobot_train.save_checkpoint

    def save_checkpoint(*args, **kwargs):
        original_save(*args, **kwargs)
        # Every rank saves a sharded checkpoint; the main process writes the weights directories.
        if not is_main_process():
            return
        checkpoint_dir = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        shutil.copy(contract, checkpoint_dir / PRETRAINED_MODEL_DIR / CONTRACT_SIDECAR_FILENAME)
        # An EMA run also saves the averaged weights, which deploy as a checkpoint of their own.
        if (checkpoint_dir / PRETRAINED_MODEL_EMA_DIR).is_dir():
            shutil.copy(contract, checkpoint_dir / PRETRAINED_MODEL_EMA_DIR / CONTRACT_SIDECAR_FILENAME)

    originals = {name: getattr(lerobot_train, name) for name in PATCHED}
    lerobot_train.make_train_eval_datasets = make_train_eval_datasets
    lerobot_train.save_checkpoint = save_checkpoint
    sys.argv = [sys.argv[0] if sys.argv else "rosetta-lerobot-train", *rest]
    try:
        lerobot_train.main()
    finally:
        for name, original in originals.items():
            setattr(lerobot_train, name, original)
