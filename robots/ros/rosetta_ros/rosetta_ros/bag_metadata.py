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

"""Bag metadata custom_data helpers, shared by the recorder and the porter.

The episode recorder hands the task, embedded contract and goal id
to rosbag2 as ``custom_data`` when it opens a bag, and writes them into
metadata.yaml's ``custom_data`` block again after the bag closes. The bag
porter reads them back.
Keeping the key constants and the read/write helpers in one module means a
drifted key literal cannot silently stop the porter from finding tasks or
contracts in new bags. Readers default to empty on any absence.

ROS-free (yaml/pathlib only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from rosetta.frames.recording import TASK_KEY, recording_task

BAG_METADATA_KEY = "rosbag2_bagfile_information"
BAG_CUSTOM_DATA_KEY = "custom_data"
BAG_TASK_KEY = TASK_KEY
BAG_CONTRACT_KEY = "rosetta.contract_yaml"
#: UUID of the RecordEpisode goal that produced the bag, as the canonical
#: 8-4-4-4-12 hex string. Empty for a service-started recording, which has no
#: goal. Every action goal already carries a unique id; writing it here is what
#: lets a bag be traced back to the request that made it, and lets a client
#: that kept its goal id find the bag afterwards.
BAG_GOAL_ID_KEY = "rosetta.goal_id"


def read_bag_metadata(bag_dir: Path) -> dict[str, Any]:
    """Read a bag's metadata.yaml ({} when absent).

    Raises ``yaml.YAMLError`` when it isn't YAML and ``ValueError`` when it
    isn't a mapping, so a damaged file fails its bag by name.
    """
    meta_path = Path(bag_dir) / "metadata.yaml"
    if not meta_path.exists():
        return {}
    with meta_path.open() as f:
        meta = yaml.safe_load(f) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path} is not rosbag2 metadata: it holds a {type(meta).__name__}, not a mapping")
    return meta


def read_custom_field(meta: dict[str, Any], key: str) -> str:
    """One custom_data value from loaded bag metadata ("" when absent).

    Bags recorded outside rosetta legitimately carry no custom_data, and the
    porter treats that as no task and no contract. The isinstance guard also
    swallows a custom_data that parsed as a non-mapping, returning "".
    """
    return str(_custom_data(meta).get(key, ""))


def _custom_data(meta: dict[str, Any]) -> dict[str, Any]:
    """The custom_data mapping of loaded bag metadata, empty when absent or not a mapping."""
    custom = (meta.get(BAG_METADATA_KEY) or {}).get(BAG_CUSTOM_DATA_KEY) or {}
    return custom if isinstance(custom, dict) else {}


def update_custom_data(meta_path: Path, entries: dict[str, str]) -> None:
    """Read-modify-write ``entries`` into an existing metadata.yaml's custom_data.

    Raises on a missing or unreadable file. rosbag2 writes metadata.yaml when
    the writer closes, so call this only on a closed bag.
    """
    with meta_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    info = meta.get(BAG_METADATA_KEY) or {}
    meta[BAG_METADATA_KEY] = info
    custom = info.get(BAG_CUSTOM_DATA_KEY) or {}
    info[BAG_CUSTOM_DATA_KEY] = custom
    custom.update(entries)
    with meta_path.open("w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


def read_task(meta: dict[str, Any]) -> str:
    """The task a bag was recorded with ("" when absent), read by core's rule."""
    return recording_task(_custom_data(meta))


def provenance_entries(*, task: str = "", contract_text: str = "", goal_id: str = "") -> dict[str, str]:
    """The custom_data entries for a bag's task, contract text, and goal id, empty values skipped."""
    return {
        key: value
        for key, value in ((BAG_TASK_KEY, task), (BAG_CONTRACT_KEY, contract_text), (BAG_GOAL_ID_KEY, goal_id))
        if value
    }


def write_provenance(bag_dir: Path, *, task: str = "", contract_text: str = "", goal_id: str = "") -> None:
    """Store a closed bag's task, contract text, and goal id in its custom_data.

    Empty values are skipped, and with nothing to store the file is not touched.
    """
    entries = provenance_entries(task=task, contract_text=contract_text, goal_id=goal_id)
    if entries:
        update_custom_data(Path(bag_dir) / "metadata.yaml", entries)
