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

r"""``rosetta-starvla-train``: starVLA's own trainer on Rosetta ports ``rosetta-starvla-modality`` prepared.

Runs in starVLA's environment, as starVLA's trainer does, with this package
installed there by ``pip install --no-deps``::

    accelerate launch -m starvla_dataset_rosetta.train \
        --config_yaml my_starvla.yaml --rosetta.dataset=datasets/lerobot/arm

It imports only the standard library and starVLA (no ROS, no ``rosetta``):
everything it needs is in the dataset. Each ``--rosetta.dataset`` (repeat it
for a mixture) is registered with starVLA's registries (a DataConfig per
robot type, built from the dataset's ``meta/modality.json``, and one
mixture of them all), and the config's ``datasets.vla_data`` is pointed at
them. starVLA then parses its own config and trains, unchanged: this wraps
its ``build_dataloader`` and runs ``starVLA.training.train_starvla`` as
``__main__``. Every other argument is starVLA's.

The datasets share one robot type and one layout: starVLA keeps a new
embodiment's statistics under one tag, ``new_embodiment``, so two layouts
would be merged. The run directory gets the dataset's contract,
``rosetta_contract.yaml``, and the layout, ``rosetta_modality.json``, which
``rosetta-starvla-serve`` (:mod:`.serve`) registers again before it serves
the checkpoint.
"""

from __future__ import annotations

import json
import os
import runpy
import shutil
import sys
from pathlib import Path

DATASET_FLAG = "--rosetta.dataset"
MIXTURE = "rosetta"
"""The name the datasets are registered under in starVLA's ``DATASET_NAMED_MIXTURES``."""
# rosetta.contract.sidecar.CONTRACT_SIDECAR_FILENAME: this module runs in
# starVLA's environment and imports no rosetta.
CONTRACT_FILENAME = "rosetta_contract.yaml"
LAYOUT_FILENAME = "rosetta_modality.json"
"""The run directory's record of the robot type and ``meta/modality.json`` it trained on."""


def split_args(argv: list[str]) -> tuple[list[Path], list[str]]:
    """The ``--rosetta.dataset`` paths, and every other argument, for starVLA."""
    datasets, rest = [], []
    args = iter(argv)
    for arg in args:
        if arg == DATASET_FLAG:
            datasets.append(Path(next(args)))
        elif arg.startswith(DATASET_FLAG + "="):
            datasets.append(Path(arg.split("=", 1)[1]))
        else:
            rest.append(arg)
    return datasets, rest


class RosettaDataConfig:
    """A starVLA DataConfig read from a Rosetta dataset's ``meta/modality.json``."""

    def __init__(self, modality: dict, action_horizon: int) -> None:
        from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag

        self.embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
        self.video_keys = [f"video.{name}" for name in modality["video"]]
        self.state_keys = [f"state.{name}" for name in modality["state"]]
        self.action_keys = [f"action.{name}" for name in modality["action"]]
        # modality.TASK_ANNOTATION, whose module imports rosetta.
        self.language_keys = ["annotation.human.action.task_description"]
        self.observation_indices = [0]
        self.action_indices = list(range(action_horizon))
        self.normalization = {
            f"{part}.{name}": group.get("rosetta_normalization", "min_max")
            for part in ("state", "action")
            for name, group in modality[part].items()
        }
        # starVLA's server splits its flat statistics by these widths; without
        # them it can only split evenly.
        self.state_key_dims = {f"state.{n}": g["end"] - g["start"] for n, g in modality["state"].items()}
        self.action_key_dims = {f"action.{n}": g["end"] - g["start"] for n, g in modality["action"].items()}

    def modality_config(self) -> dict:
        from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig

        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
        from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform

        steps = []
        for keys in (self.state_keys, self.action_keys):
            steps.append(StateActionToTensor(apply_to=keys))
            steps.append(
                StateActionTransform(apply_to=keys, normalization_modes={key: self.normalization[key] for key in keys})
            )
        return ComposedModalityTransform(transforms=steps)


def register_layout(robot_type: str, modality: dict, cfg, names: list[str]) -> None:
    """Register one robot type's layout with starVLA's registries, as the mixture of the datasets ``names``."""
    from starVLA.dataloader.gr00t_lerobot import registry

    registry.ROBOT_TYPE_CONFIG_MAP[robot_type] = RosettaDataConfig(
        modality, int(cfg.framework.action_model.action_horizon)
    )
    registry.DATASET_NAMED_MIXTURES[MIXTURE] = [(name, 1.0, robot_type) for name in names]


def register(datasets: list[Path], cfg) -> None:
    """Register ``datasets`` with starVLA's registries, point ``cfg`` at them, and record the layout in the run."""
    datasets = [Path(d).resolve() for d in datasets]
    root = Path(os.path.commonpath([d.parent for d in datasets]))
    robot_type, modality = None, None
    for dataset in datasets:
        this = json.loads((dataset / "meta" / "modality.json").read_text())
        this_type = json.loads((dataset / "meta" / "info.json").read_text())["robot_type"]
        if robot_type is None:
            robot_type, modality = this_type, this
        elif (this_type, this) != (robot_type, modality):
            raise SystemExit(
                f"{dataset} is robot type {this_type!r} with its state, action and cameras laid out "
                f"{'otherwise than' if this_type == robot_type else 'apart from'} {datasets[0]} ({robot_type!r}). "
                "starVLA keeps every Rosetta dataset's statistics under one tag, new_embodiment, so a run trains "
                "on datasets ported with one contract"
            )
    register_layout(robot_type, modality, cfg, [str(d.relative_to(root)) for d in datasets])

    vla = cfg.datasets.vla_data
    vla.data_root_dir = str(root)
    vla.data_mix = MIXTURE
    vla.dataset_py = "lerobot_datasets"
    vla.lerobot_version = "v3.0"
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(datasets[0] / "meta" / CONTRACT_FILENAME, output_dir / CONTRACT_FILENAME)
    (output_dir / LAYOUT_FILENAME).write_text(
        json.dumps({"robot_type": robot_type, "modality": modality}, indent=2) + "\n"
    )
    print(f"rosetta: training on {[str(d) for d in datasets]}; serve it with rosetta-starvla-serve")


def main(argv: list[str] | None = None) -> None:
    """Register the datasets inside starVLA's ``build_dataloader``, then run starVLA's trainer."""
    datasets, rest = split_args(list(sys.argv[1:] if argv is None else argv))
    if not datasets:
        raise SystemExit(f"Pass the dataset to train on: {DATASET_FLAG}=<a port rosetta-starvla-modality prepared>")
    from starVLA import dataloader

    original = dataloader.build_dataloader

    def build_dataloader(cfg, dataset_py="lerobot_datasets"):
        register(datasets, cfg)
        return original(cfg, dataset_py="lerobot_datasets")

    # train_starvla imports build_dataloader by name when it runs, so it gets this one.
    dataloader.build_dataloader = build_dataloader
    sys.argv = ["train_starvla", *rest]
    runpy.run_module("starVLA.training.train_starvla", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
