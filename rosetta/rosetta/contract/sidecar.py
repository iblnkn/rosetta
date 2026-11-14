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
same values, whatever the formatting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

__all__ = [
    "CONTRACT_SIDECAR_FILENAME",
    "checkpoint_contract",
    "contract_digest",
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


def _digest(data) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()
