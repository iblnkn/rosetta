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


"""``rosetta-starvla-serve``: its arguments, the metadata it adds, and what it does to each request's state.

Serving needs starVLA and a checkpoint, so the server itself runs in the
real train, serve and infer run the package README describes. Here the
wrapper is a stand-in with starVLA's ``PolicyServerWrapper`` interface.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from starvla_dataset_rosetta.serve import checkpoint_path, normalize_state, patch_wrapper, run_metadata

LAYOUT = {
    "robot_type": "arm",
    "modality": {
        "state": {
            "arm": {"start": 0, "end": 2, "original_key": "observation.state"},
            "gripper": {"start": 2, "end": 3, "original_key": "observation.state"},
            "imu": {"start": 0, "end": 4, "original_key": "observation.imu"},
        },
        "action": {"arm": {"start": 0, "end": 2, "original_key": "action"}},
        "video": {
            "wrist": {"original_key": "observation.images.wrist"},
            "top": {"original_key": "observation.images.top"},
        },
    },
}


@pytest.mark.parametrize(
    "argv",
    [["--ckpt_path", "run/checkpoints/a.pt", "--port", "1"], ["--port", "1", "--ckpt_path=run/checkpoints/a.pt"]],
)
def test_the_checkpoint_is_found_among_starvlas_arguments(argv):
    assert checkpoint_path(argv) == Path("run/checkpoints/a.pt")


def test_serving_without_a_checkpoint_says_what_to_pass():
    with pytest.raises(SystemExit, match="--ckpt_path="):
        checkpoint_path(["--port", "1"])


def test_the_metadata_names_the_contract_keys_in_the_checkpoints_order():
    assert run_metadata(LAYOUT, "fps: 10\n", with_state=True) == {
        "rosetta_contract": "fps: 10\n",
        "rosetta_image_keys": ["observation.images.wrist", "observation.images.top"],
        "rosetta_state_keys": ["observation.state", "observation.imu"],
        "rosetta_state_dim": 7,
    }


def test_a_run_without_state_asks_for_none():
    metadata = run_metadata(LAYOUT, "", with_state=False)
    assert (metadata["rosetta_state_keys"], metadata["rosetta_state_dim"]) == ([], 0)


class _Transform:
    """Doubles each state key, as a stand-in for the training-time normalization."""

    def apply(self, data):
        # starVLA's first state step, StateActionToTensor, takes numpy.
        assert all(isinstance(value, np.ndarray) for value in data.values())
        return {key: value * 2 for key, value in data.items()}


class _Processor:
    state_keys = ["state.arm", "state.gripper"]
    state_key_dims = {"state.arm": 2, "state.gripper": 1}
    transform = _Transform()


class _Wrapper:
    """starVLA's PolicyServerWrapper, as far as the serve command touches it."""

    @property
    def metadata(self):
        return {"action_chunk_size": 8}

    def get_norm_processor(self, unnorm_key=None):
        return _Processor()

    def predict_action(self, examples, unnorm_key=None, **kwargs):
        return {"examples": examples}


def _patched(with_state):
    wrapper = type("Wrapper", (_Wrapper,), {})
    patch_wrapper(wrapper, {"rosetta_state_dim": 3}, with_state)
    return wrapper()


def test_the_handshake_adds_the_runs_metadata_to_starvlas():
    assert _patched(True).metadata == {"action_chunk_size": 8, "rosetta_state_dim": 3}


def test_the_state_is_normalized_as_training_normalized_it():
    (example,) = _patched(True).predict_action([{"lang": "go", "state": np.array([[1, 2, 3]], np.float32)}])["examples"]
    np.testing.assert_array_equal(example["state"], [[2, 4, 6]])
    assert example["state"].dtype == np.float32 and example["lang"] == "go"


def test_a_run_without_state_drops_the_state_a_client_sends():
    (example,) = _patched(False).predict_action([{"lang": "go", "state": np.zeros((1, 3))}])["examples"]
    assert "state" not in example


def test_a_state_of_another_width_is_refused():
    with pytest.raises(ValueError, match="The state has 2 values; the checkpoint takes 3"):
        normalize_state(_Processor(), np.zeros((1, 2)))


def test_the_serve_command_imports_neither_rosetta_nor_ros():
    code = "import sys, starvla_dataset_rosetta.serve; print(sorted({'rosetta', 'rclpy'} & set(sys.modules)))"
    assert (
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
    )
