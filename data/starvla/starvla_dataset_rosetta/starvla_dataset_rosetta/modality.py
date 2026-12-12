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

"""starVLA's ``meta/modality.json`` for a Rosetta LeRobot dataset.

starVLA's dataloader reads LeRobot datasets and needs one more file,
``meta/modality.json`` (its GR00T schema), saying which slice of
``observation.state`` and ``action`` is which group and which column is
which camera. A Rosetta port already carries its contract
(``meta/rosetta_contract.yaml``), so the file is derived from it, after the
port::

    rosetta-starvla-modality datasets/lerobot/arm

The groups are the contract's (:meth:`~rosetta.frames.layout.KeyLayout.groups`):
one per source of ``observation.state`` and of ``action``, in the frame's
order, named by the source's ``group`` or, without one, after its topic or
key. Every other numeric observation key adds its groups to the state,
each under its own column. A group's ``rotation_type`` comes from its
``kind``, and its ``rosetta_normalization`` (``binary`` for ``kind:
binary``, else ``min_max``) tells :mod:`.train` how to normalize it;
starVLA's schema ignores that field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lerobot_dataset_rosetta.sidecar import LEROBOT_CONTRACT_SIDECAR_PATH
from rosetta.contract.model import Contract, FieldKind
from rosetta.contract.naming import IMAGE_KEY_PREFIX
from rosetta.contract.specs import iter_policy_specs
from rosetta.frames.layout import FrameLayout, KeyLayout

__all__ = ["MODALITY_PATH", "main", "modality", "write_modality"]

MODALITY_PATH = "meta/modality.json"
"""Where starVLA's dataloader reads the modality metadata, in the dataset's directory."""
STEPS_CACHE_PATH = "meta/steps_data_index.pkl"
"""starVLA's cache of each trajectory's usable steps. Its key leaves the modality out, so a new modality removes it."""

STATE_KEY = "observation.state"
ACTION_KEY = "action"
TASK_ANNOTATION = "human.action.task_description"
"""The task's annotation key, which starVLA reads as ``annotation.<key>``."""

ROTATION_TYPES = {
    FieldKind.QUATERNION: "quaternion",
    FieldKind.AXIS_ANGLE: "axis_angle",
    FieldKind.ROTATION_6D: "rotation_6d",
    FieldKind.EULER_RPY: "euler_angles_rpy",
}
"""Contract kinds to starVLA's ``rotation_type`` names."""


def modality(contract: Contract) -> dict[str, Any]:
    """StarVLA's ``modality.json`` for ``contract``'s frames.

    State groups are ``observation.state``'s groups, then those of every
    other numeric observation key, each under its own column. Action groups
    are ``action``'s. Raises ``ValueError`` for a contract without those two
    keys, which starVLA's dataloader needs, and for one with another action
    key, which it would never train on, or a depth image, which it would
    read as RGB video.
    """
    layout = FrameLayout(list(iter_policy_specs(contract)))
    missing = [key for key in (STATE_KEY, ACTION_KEY) if key not in layout.keys]
    if missing:
        raise ValueError(f"starVLA trains on {STATE_KEY} and {ACTION_KEY}; this contract has no {missing}")
    dropped = [key for key in layout.keys if key.startswith(f"{ACTION_KEY}.")]
    if dropped:
        raise ValueError(
            f"starVLA trains on one action vector, {ACTION_KEY}, and this contract has {', '.join(dropped)} too. "
            f"Give its sources to {ACTION_KEY} as groups to train on them."
        )
    others = [
        k for k in layout.keys if k != STATE_KEY and k.startswith("observation.") and layout[k].category == "numeric"
    ]
    state: dict[str, dict[str, Any]] = {}
    for key in (STATE_KEY, *others):
        _add_groups(state, layout[key])
    action: dict[str, dict[str, Any]] = {}
    _add_groups(action, layout[ACTION_KEY])
    cameras = [key for key in layout.keys if key.startswith(IMAGE_KEY_PREFIX)]
    depth = [key for key in cameras if any(sl.spec.is_depth for sl in layout[key].slices)]
    if depth:
        raise ValueError(f"starVLA reads every camera as RGB video, and {', '.join(depth)} is a depth image")
    return {
        "state": state,
        "action": action,
        "video": {key.removeprefix(IMAGE_KEY_PREFIX): {"original_key": key} for key in cameras},
        # A flat dotted key, as in starVLA's example modality files.
        "annotation": {TASK_ANNOTATION: {"original_key": "task_index"}},
    }


def _add_groups(into: dict[str, dict[str, Any]], key: KeyLayout) -> None:
    """``key``'s groups as starVLA groups, named as the contract names them, numbered where two keys share one."""
    for group in key.groups():
        entry: dict[str, Any] = {
            "start": group.start,
            "end": group.end,
            "original_key": key.key,
            "dtype": key.dtype,
            "rosetta_normalization": "binary" if group.kind == FieldKind.BINARY else "min_max",
        }
        if group.kind in ROTATION_TYPES:
            entry["rotation_type"] = ROTATION_TYPES[group.kind]
        into[_unique(group.name, into)] = entry


def _unique(name: str, taken: dict) -> str:
    candidate, n = name, 2
    while candidate in taken:
        candidate, n = f"{name}_{n}", n + 1
    return candidate


def write_modality(dataset: Path) -> Path:
    """Write ``meta/modality.json`` into the Rosetta LeRobot dataset ``dataset``, from its embedded contract.

    starVLA's step cache, built under the old modality, is removed.
    """
    from rosetta.contract.schema import parse_contract

    sidecar = Path(dataset) / LEROBOT_CONTRACT_SIDECAR_PATH
    if not sidecar.is_file():
        raise FileNotFoundError(f"{dataset} has no {LEROBOT_CONTRACT_SIDECAR_PATH}: port it with rosetta_port")
    path = Path(dataset) / MODALITY_PATH
    path.write_text(json.dumps(modality(parse_contract(sidecar.read_text())), indent=2) + "\n")
    (Path(dataset) / STEPS_CACHE_PATH).unlink(missing_ok=True)
    return path


def main(argv: list[str] | None = None) -> None:
    """``rosetta-starvla-modality DATASET...``: write starVLA's ``meta/modality.json`` into each Rosetta port."""
    parser = argparse.ArgumentParser(prog="rosetta-starvla-modality", description=main.__doc__)
    parser.add_argument("datasets", nargs="+", type=Path, help="Dataset directories rosetta_port wrote")
    for dataset in parser.parse_args(argv).datasets:
        print(write_modality(dataset))
