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


r"""``rosetta-starvla-serve``: starVLA's own policy server for a checkpoint ``rosetta-starvla-train`` made.

Runs in starVLA's environment, from starVLA's repository root (where its
``deployment`` package is), as starVLA's server does::

    rosetta-starvla-serve --ckpt_path runs/arm/checkpoints/steps_100_pytorch_model.pt --port 10093

starVLA's server finds a checkpoint's DataConfig in its registries, which
only the training process filled. So this reads the run directory's
``rosetta_modality.json``, registers the layout again (:func:`.train.register_layout`),
and runs starVLA's ``deployment.model_server.server_policy`` as ``__main__``
with every argument. Two things change in its policy wrapper:

- Each request's state is normalized with the DataConfig's own transform,
  as training normalized it, and dropped when the run trained without
  state (``datasets.vla_data.include_state`` off).
- The metadata sent when a client connects also carries
  ``rosetta_contract`` (the run's contract text), ``rosetta_image_keys``
  and ``rosetta_state_keys`` (the contract keys the checkpoint takes, in
  its order) and ``rosetta_state_dim``, so ``inference_node`` sends what
  the checkpoint was trained on and checks the frames.

Like :mod:`.train`, it imports only the standard library and starVLA.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

from .train import CONTRACT_FILENAME, LAYOUT_FILENAME, register_layout

CHECKPOINT_FLAG = "--ckpt_path"


def checkpoint_path(argv: list[str]) -> Path:
    """The ``--ckpt_path`` among starVLA's server arguments."""
    for i, arg in enumerate(argv):
        if arg == CHECKPOINT_FLAG and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith(CHECKPOINT_FLAG + "="):
            return Path(arg.split("=", 1)[1])
    raise SystemExit(f"Pass the checkpoint to serve: {CHECKPOINT_FLAG}=<run>/checkpoints/<checkpoint>.pt")


def takes_state(cfg) -> bool:
    """Whether the run trained with state, as starVLA's dataset reads ``include_state``."""
    return cfg.datasets.vla_data.get("include_state", False) not in ("False", False)


def run_metadata(layout: dict, contract: str, with_state: bool) -> dict:
    """What the server adds to its handshake metadata for a run on ``layout``."""
    modality = layout["modality"]
    state_keys = list(dict.fromkeys(group["original_key"] for group in modality["state"].values()))
    return {
        "rosetta_contract": contract,
        "rosetta_image_keys": [camera["original_key"] for camera in modality["video"].values()],
        "rosetta_state_keys": state_keys if with_state else [],
        "rosetta_state_dim": sum(g["end"] - g["start"] for g in modality["state"].values()) if with_state else 0,
    }


def normalize_state(processor, state):
    """``state``, ``(1, dim)``, normalized by ``processor``'s training-time transform, as float32."""
    import numpy as np

    state = np.asarray(state, np.float32).reshape(1, -1)
    dims = processor.state_key_dims
    if state.shape[1] != sum(dims.values()):
        raise ValueError(f"The state has {state.shape[1]} values; the checkpoint takes {sum(dims.values())}")
    # numpy in, as training's StateActionToTensor step takes it.
    data, cursor = {}, 0
    for key in processor.state_keys:
        data[key] = np.ascontiguousarray(state[:, cursor : cursor + dims[key]])
        cursor += dims[key]
    out = processor.transform.apply(data)
    return np.concatenate([np.asarray(out[key], np.float32) for key in processor.state_keys], axis=-1)


def patch_wrapper(wrapper_cls, extra: dict, with_state: bool) -> None:
    """Make ``wrapper_cls`` (starVLA's ``PolicyServerWrapper``) send ``extra`` and normalize or drop state."""
    metadata = wrapper_cls.metadata
    predict_action = wrapper_cls.predict_action

    def predict_with_state(self, examples, unnorm_key=None, **kwargs):
        prepared = []
        for sent in examples:
            example = dict(sent)
            if "state" in example:
                if with_state:
                    example["state"] = normalize_state(self.get_norm_processor(unnorm_key), example["state"])
                else:
                    del example["state"]
            prepared.append(example)
        return predict_action(self, prepared, unnorm_key=unnorm_key, **kwargs)

    wrapper_cls.metadata = property(lambda self: {**metadata.fget(self), **extra})
    wrapper_cls.predict_action = predict_with_state


def main(argv: list[str] | None = None) -> None:
    """Register the run's layout, patch starVLA's policy wrapper, then run starVLA's server."""
    argv = list(sys.argv[1:] if argv is None else argv)
    run_dir = checkpoint_path(argv).resolve().parents[1]
    layout_path = run_dir / LAYOUT_FILENAME
    if not layout_path.is_file():
        raise SystemExit(f"{run_dir} has no {LAYOUT_FILENAME}: it was not trained with rosetta-starvla-train")
    from omegaconf import OmegaConf

    layout = json.loads(layout_path.read_text())
    cfg = OmegaConf.load(run_dir / "config.yaml")
    register_layout(layout["robot_type"], layout["modality"], cfg, [layout["robot_type"]])
    contract = run_dir / CONTRACT_FILENAME
    with_state = takes_state(cfg)
    from deployment.model_server import policy_wrapper

    patch_wrapper(
        policy_wrapper.PolicyServerWrapper,
        run_metadata(layout, contract.read_text() if contract.is_file() else "", with_state),
        with_state,
    )
    sys.argv = ["server_policy", *argv]
    runpy.run_module("deployment.model_server.server_policy", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
