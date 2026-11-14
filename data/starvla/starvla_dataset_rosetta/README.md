# starvla_dataset_rosetta

Rosetta's data hooks for [starVLA](https://github.com/starVLA/starVLA), so
starVLA trains on Rosetta recordings. **Experimental.** starVLA does the
training. The hooks hand it the data and keep the contract with the
checkpoint. Serving the result is
[`starvla_rosetta`](../../../policies/starvla/starvla_rosetta).

starVLA trains from LeRobot datasets on disk, and in its own environment: it
pins Python, numpy and torch versions Rosetta's environment can't share. So
there are two commands, one per environment.

| Command | Runs in | Does |
|---|---|---|
| `rosetta-starvla-modality DATASET...` | Rosetta's environment | Writes starVLA's `meta/modality.json` into each Rosetta LeRobot port, from the contract the port embeds. |
| `rosetta-starvla-train ...` | starVLA's environment | Registers the ports with starVLA's registries and runs starVLA's own trainer. |

## Prepare the data

Port the recordings, bags or RRD bags alike, as for LeRobot, then add the
modality file:

```bash
ros2 run rosetta_ros rosetta_port \
    --raw-dir datasets/bags --contract robot.yaml --repo-id arm --root datasets/lerobot
rosetta-starvla-modality datasets/lerobot/arm
```

`modality.json` holds one state or action group per contract source, in the
frame's order, with its `rotation_type` from the source's `kind` and `binary`
normalization for `kind: binary`; each camera; and `task_index` as the
language key. Any Rosetta LeRobot port takes it, however old.

## Train

Install this package into starVLA's environment without its dependencies:
`rosetta` can't live there, and the training hook imports only starVLA and
the standard library.

```bash
# in starVLA's environment
pip install --no-deps -e data/starvla/starvla_dataset_rosetta
accelerate launch -m starvla_dataset_rosetta.train \
    --config_yaml my_starvla.yaml --rosetta.dataset=datasets/lerobot/arm
```

`rosetta-starvla-train` takes the same arguments, in one process. Repeat
`--rosetta.dataset` for a mixture. Every other argument is starVLA's. The
hook registers a DataConfig per robot type, read from `meta/modality.json`,
and a mixture named `rosetta`. It points the config's `datasets.vla_data` at
them and copies the contract into the run directory. The action horizon is
the config's `framework.action_model.action_horizon`. Set
`datasets.vla_data.video_backend` to one that decodes the port's codec:
`torchvision_av` reads AV1, LeRobot's default, and `--vcodec h264` at port
time suits `decord`.

Serve the checkpoint with starVLA's policy server, `unnorm_key` set to the
contract's `robot_type`. Pass the run directory as `pretrained_name_or_path`
to `inference_node`, so it checks the frames against the contract.

Not yet verified: that starVLA's dataloader reads a LeRobot 0.7 port (its
v3.0 episode indexing, and decoding the port's video), and a full training
run.

## License

Apache-2.0
