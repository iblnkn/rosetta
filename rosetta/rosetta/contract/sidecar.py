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

"""The contract sidecar: its file name, and finding one in a checkpoint.

A dataset carries its contract as a sidecar file next to the data, named
:data:`CONTRACT_SIDECAR_FILENAME`. Where a dataset format puts it is the
writer's (LeRobot-layout datasets keep it at ``meta/rosetta_contract.yaml``).
A checkpoint directory can carry one too: ``rosetta-lerobot-train`` copies
it next to the weights, and a copy placed by hand works the same.
:func:`checkpoint_contract` finds that one, so ``policy_runner_node`` started
without a contract path runs on the contract the checkpoint was trained
with. Where a checkpoint's training data lives is the framework's business,
so nothing here follows a checkpoint back to its dataset.

:func:`contract_digest` says whether two contract files are the same: the
same values, whatever the formatting. :func:`frame_digest` says whether a
policy sees the same frames from them: the same fps, keys, dtypes, shapes
and ``apply`` pipelines, whatever the channels feeding them. A checkpoint
runs on any contract with its frame digest, on another robot or controller.
:func:`frame_name_changes` says where the values themselves are named
otherwise, which is how a model trained on positions shows on a contract
that gives efforts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from .specs import iter_policy_specs

if TYPE_CHECKING:
    from .model import Contract

__all__ = [
    "CONTRACT_SIDECAR_FILENAME",
    "checkpoint_contract",
    "contract_digest",
    "frame_digest",
    "frame_name_changes",
]

CONTRACT_SIDECAR_FILENAME = "rosetta_contract.yaml"
"""Bare sidecar filename; tar-shard dataset layouts put it at the output root."""


def checkpoint_contract(pretrained: str | Path) -> Path | None:
    """The contract sidecar in the checkpoint directory ``pretrained``, or ``None``.

    Only a local directory is looked in. A Hub repo id, a file, an empty
    string or a directory without the file gives ``None``.
    """
    if not pretrained:
        return None
    candidate = Path(pretrained) / CONTRACT_SIDECAR_FILENAME
    return candidate if candidate.is_file() else None


def contract_digest(text: str) -> str:
    """A digest of the contract YAML ``text`` that changes with any value and nothing else.

    Comments, whitespace and key order don't change it. Top-level ``x-*`` keys
    don't either: they hold YAML anchors, and contract loading drops them.
    Reads the YAML only, so it needs no robot interface.
    """
    data = yaml.safe_load(text)
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if not str(k).startswith("x-")}
    return _digest(data)


def frame_digest(contract: Contract) -> str:
    """A digest of the frames a policy sees from ``contract``.

    It covers the fps and, for each observation and action stream in order,
    its key, dtype, shape and ``apply`` pipeline. Channels (topic, type,
    QoS, safety), select names and alignment are left out: they say where
    the values come from on one robot, and the policy never sees them.
    """
    streams = [
        [spec.key, spec.dtype, list(spec.shape), list(spec.source.apply)] for spec in iter_policy_specs(contract)
    ]
    return _digest({"fps": contract.fps, "streams": streams})


def frame_name_changes(trained: Contract, running: Contract, *, limit: int = 3) -> list[str]:
    """Where ``running`` names a policy's values otherwise than ``trained``, one line per key.

    Values are named as their features are: each ``select`` entry in its
    codec's one spelling, with its group or derived prefix. So
    ``position.j1`` facing ``effort.j1`` shows here although the frame
    digest, which leaves names out, is the same, and so does a group renamed
    or two groups swapped. A key only one
    contract has is left to :func:`frame_digest`. Each line lists up to
    ``limit`` differing pairs. Joint names legitimately differ between
    robots, so callers warn rather than refuse.
    """
    changes = []
    named = {key: names for key, names in _select_names(running).items()}
    for key, before in _select_names(trained).items():
        after = named.get(key)
        if after is None or after == before:
            continue
        pairs = [(b, a) for b, a in zip(before, after, strict=False) if b != a]
        shown = ", ".join(f"{b} -> {a}" for b, a in pairs[:limit])
        more = f" and {len(pairs) - limit} more" if len(pairs) > limit else ""
        if len(before) != len(after):
            shown = f"{len(before)} names -> {len(after)}" + (f": {shown}" if shown else "")
        changes.append(f"{key} was trained on other values than this contract gives: {shown}{more}")
    return changes


def _select_names(contract: Contract) -> dict[str, tuple[str, ...]]:
    """Each policy key's feature names (``select`` entries with their prefix), its sources' in order."""
    names: dict[str, tuple[str, ...]] = {}
    for spec in iter_policy_specs(contract):
        names[spec.key] = names.get(spec.key, ()) + tuple(spec.namespaced_names)
    return names


def _digest(data) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()
