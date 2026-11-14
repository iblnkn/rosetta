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
# limitations under the License.

"""
LeRobot DatasetWriter.

Consumes framework-neutral frame dicts and writes a LeRobotDataset (Parquet +
MP4). The frame dicts from rosetta_ros.offline.bag_frames.iter_bag_frames already match
what LeRobotDataset.add_frame expects, so this writer just handles the dataset
lifecycle and builds the LeRobot feature schema.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.configs import DepthEncoderConfig, RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from rosetta.contract.schema import Contract
from rosetta.contract.specs import StreamSpec, iter_specs
from rosetta.frames.layout import FrameLayout

from .sidecar import LEROBOT_CONTRACT_SIDECAR_PATH


def build_lerobot_features(specs: list[StreamSpec]) -> dict[str, dict[str, Any]]:
    """
    Build LeRobot feature definitions from contract specs.

    Delegates key aggregation to the core FrameLayout (specs sharing a key
    concatenate; the feature dtype is the spec's resolved dtype, so explicit
    overrides and custom-decoder streams work). Marks a depth key as LeRobot's
    depth map and adds the is_first/is_last/is_terminal boundary markers.
    """
    features = FrameLayout(specs).features()
    # LeRobot reads a depth map from the feature's info, as its own recorder writes it.
    for spec in specs:
        if spec.is_depth:
            features[spec.key]["info"] = {"is_depth_map": True}
    features["is_first"] = {"dtype": "bool", "shape": (1,), "names": None}
    features["is_last"] = {"dtype": "bool", "shape": (1,), "names": None}
    features["is_terminal"] = {"dtype": "bool", "shape": (1,), "names": None}
    return features


class LeRobotDatasetWriter:
    """DatasetWriter backed by LeRobotDataset."""

    def __init__(self) -> None:
        self._ds: LeRobotDataset | None = None
        self._push_to_hub = False
        self._hub_private = True  # publishing must be an explicit choice
        self._tags: list[str] = ["rosetta"]
        self._depth_floor: dict[str, np.float32] = {}  # per depth key, what a pixel with no return is stored as

    def open(
        self,
        *,
        contract: Contract,
        repo_id: str,
        root: Path | None = None,
        vcodec: str = "libsvtav1",
        streaming_encoding: bool = False,
        push_to_hub: bool = False,
        hub_private: bool = True,
        hub_tags: list[str] | str | None = None,
        contract_path: Path | None = None,
        embed_contract: bool = True,
        **unknown: Any,
    ) -> None:
        """Create the LeRobotDataset with features derived from the contract.

        Uses the full recording view (``iter_specs``) per the DatasetWriter
        protocol: LeRobot records every column. An option this writer doesn't
        take is refused, so a mistyped ``--writer-option`` fails here instead
        of porting without it.
        """
        if unknown:
            raise ValueError(
                f"The LeRobot writer takes no option {', '.join(sorted(unknown))}. Its options are "
                "vcodec, streaming_encoding, push_to_hub, hub_private and hub_tags."
            )
        specs = list(iter_specs(contract))
        # A depth key is encoded within its contract range. LeRobot takes one
        # depth encoder for the whole dataset, so every depth key shares it.
        ranges = {s.key: s.depth_range for s in specs if s.is_depth}
        if len(set(ranges.values())) > 1:
            raise ValueError(
                f"LeRobot encodes every depth key within one range, and these differ: "
                f"{', '.join(f'{k} {v}' for k, v in sorted(ranges.items()))}"
            )
        depth_encoder = None
        self._depth_floor = {}
        if ranges:
            (depth_range,) = set(ranges.values())
            depth_encoder = DepthEncoderConfig(depth_min=depth_range[0], depth_max=depth_range[1])
            self._depth_floor = dict.fromkeys(ranges, np.float32(depth_range[0]))
        # LeRobot uses root directly as the dataset path, so append repo_id.
        dataset_root = Path(root) / repo_id if root else None
        self._push_to_hub = push_to_hub
        self._hub_private = hub_private
        if hub_tags is not None:
            self._tags = [t.strip() for t in hub_tags.split(",")] if isinstance(hub_tags, str) else list(hub_tags)
            self._tags = [t for t in self._tags if t]
        self._ds = LeRobotDataset.create(
            repo_id=repo_id,
            root=dataset_root,
            robot_type=contract.robot_type,
            fps=contract.fps,
            features=build_lerobot_features(specs),
            rgb_encoder=RGBEncoderConfig(vcodec=vcodec),
            depth_encoder=depth_encoder,
            # Feed frames straight to the encoder instead of round-tripping
            # each one through a PNG on disk; identical output, much faster
            # on image-heavy episodes.
            streaming_encoding=streaming_encoding,
        )
        if embed_contract and contract_path is not None:
            # Sidecar, not schema: LeRobot's info.json is a closed dataclass
            # that silently drops unknown keys, but nothing enumerates the
            # rest of meta/, so a plain extra file survives create/load/
            # push_to_hub untouched. Prefixed to read as obviously
            # third-party to a non-rosetta consumer of the dataset.
            shutil.copy(contract_path, self._ds.root / LEROBOT_CONTRACT_SIDECAR_PATH)

    def add_frame(self, frame: dict[str, Any]) -> None:
        assert self._ds is not None, "open() must be called before add_frame()"
        if self._depth_floor:
            # LeRobot's depth video has no code for a pixel with no return, and
            # quantizing NaN is undefined. It is stored as the range's minimum,
            # the nearest code to the zero a depth sensor reports it as.
            frame = dict(frame)
            for key, floor in self._depth_floor.items():
                frame[key] = np.nan_to_num(frame[key], nan=floor)
        self._ds.add_frame(frame)

    def save_episode(self) -> None:
        assert self._ds is not None, "open() must be called before save_episode()"
        self._ds.save_episode()

    def discard_episode(self) -> None:
        """Drop the partially buffered episode (safe when nothing is buffered)."""
        assert self._ds is not None, "open() must be called before discard_episode()"
        self._ds.clear_episode_buffer()

    def finalize(self) -> None:
        assert self._ds is not None, "open() must be called before finalize()"
        self._ds.finalize()
        if self._push_to_hub:
            self._ds.push_to_hub(tags=self._tags, private=self._hub_private)
