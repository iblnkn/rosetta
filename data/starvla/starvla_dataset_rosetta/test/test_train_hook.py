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

"""The starVLA training hook: its arguments, and starVLA's dataloader on a Rosetta port.

The hook runs in starVLA's environment. Its argument handling needs nothing
but the standard library, so it tests here. Registering a port and building
starVLA's dataloader needs starVLA itself, so those tests skip where starVLA
isn't importable and run in starVLA's environment.
"""

import json
from pathlib import Path

import pytest

from starvla_dataset_rosetta.train import split_args


def test_the_datasets_are_rosettas_and_every_other_argument_is_starvlas():
    datasets, rest = split_args(
        [
            "--config_yaml",
            "my.yaml",
            "--rosetta.dataset=a/one",
            "--trainer.max_train_steps=10",
            "--rosetta.dataset",
            "b/two",
        ]
    )
    assert datasets == [Path("a/one"), Path("b/two")]
    assert rest == ["--config_yaml", "my.yaml", "--trainer.max_train_steps=10"]


def test_the_hook_imports_neither_rosetta_nor_ros():
    # It runs in starVLA's environment, where neither is installed.
    import subprocess
    import sys

    code = "import sys, starvla_dataset_rosetta.train; print(sorted({'rosetta', 'rclpy'} & set(sys.modules)))"
    assert (
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
    )


def test_starvlas_own_dataloader_reads_a_rosetta_port(tmp_path):
    """Needs starVLA and a port (ROSETTA_STARVLA_PORT: a port rosetta-starvla-modality prepared)."""
    pytest.importorskip("starVLA")
    import os

    from omegaconf import OmegaConf
    from starVLA.dataloader import build_dataloader

    from starvla_dataset_rosetta.train import register

    port = os.environ.get("ROSETTA_STARVLA_PORT")
    if not port:
        pytest.skip("set ROSETTA_STARVLA_PORT to a starvla port")
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "run"),
            "framework": {"action_model": {"action_horizon": 8}},
            "datasets": {
                "vla_data": {
                    "per_device_batch_size": 2,
                    "num_workers": 0,
                    "video_backend": os.environ.get("ROSETTA_STARVLA_VIDEO_BACKEND", "torchvision_av"),
                    "obs_image_size": [224, 224],
                }
            },
        }
    )
    register([Path(port)], cfg)
    sample = next(iter(build_dataloader(cfg, dataset_py="lerobot_datasets")))[0]
    modality = json.loads((Path(port) / "meta" / "modality.json").read_text())
    width = max(group["end"] for group in modality["action"].values())
    assert sample["action"].shape == (8, width)
    assert len(sample["image"]) == len(modality["video"])
    assert (tmp_path / "run" / "rosetta_contract.yaml").is_file()


def _port(root, robot_type, state_end):
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"robot_type": robot_type}))
    modality = {"state": {"arm": {"start": 0, "end": state_end}}, "action": {}, "video": {}}
    (root / "meta" / "modality.json").write_text(json.dumps(modality))
    return root


@pytest.mark.parametrize(("robot_type", "state_end"), [("arm", 3), ("other", 2)], ids=["layout", "robot-type"])
def test_datasets_laid_out_otherwise_are_refused(tmp_path, robot_type, state_end):
    # starVLA would merge their statistics under one tag, new_embodiment.
    from starvla_dataset_rosetta.train import register

    datasets = [_port(tmp_path / "a", "arm", 2), _port(tmp_path / "b", robot_type, state_end)]
    with pytest.raises(SystemExit, match="ported with one contract"):
        register(datasets, cfg=None)
