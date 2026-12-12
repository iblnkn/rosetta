# starvla_dataset_rosetta

Rosetta's data hooks for [starVLA](https://github.com/starVLA/starVLA), so
starVLA trains on Rosetta recordings and serves the checkpoint.
**Experimental**, written against starVLA commit `312fac8`. starVLA does the
training and the serving. The hooks hand it the data and keep the contract
with the checkpoint. The robot side asks the server through
[`starvla_rosetta`](../../../policies/starvla/starvla_rosetta).

starVLA trains from LeRobot datasets on disk, and in its own environment: it
pins Python, numpy and torch versions Rosetta's environment can't share. So
one command runs in Rosetta's environment and two in starVLA's.

| Command | Runs in | Does |
|---|---|---|
| `rosetta-starvla-modality DATASET...` | Rosetta's environment | Writes starVLA's `meta/modality.json` into each Rosetta LeRobot port, from the contract the port embeds. |
| `rosetta-starvla-train ...` | starVLA's environment | Registers the ports with starVLA's registries and runs starVLA's own trainer. |
| `rosetta-starvla-serve ...` | starVLA's environment | Registers the run's layout again and runs starVLA's own policy server. |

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
normalization for `kind: binary`, each camera, and `task_index` as the
language key. Any Rosetta LeRobot port takes it, however old. A contract
with an `action.*` key besides `action`, or with a depth camera, is refused:
starVLA would never train on the first and would read the second as RGB.

## Train

Install this package into starVLA's environment without its dependencies:
`rosetta` can't live there, and the training hook imports only starVLA and
the standard library.

```bash
# in starVLA's environment
pip install --no-deps -e data/starvla/starvla_dataset_rosetta
# from starVLA's repository root
accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 \
    -m starvla_dataset_rosetta.train \
    --config_yaml my_starvla.yaml --rosetta.dataset=datasets/lerobot/arm
```

Launch it through `accelerate`, as starVLA's own scripts launch its trainer.
`rosetta-starvla-train` takes the same arguments in one process, but without
a launcher DeepSpeed looks for MPI (`mpi4py`). Repeat
`--rosetta.dataset` to train on several ports of one contract. Every other
argument is starVLA's. The hook registers a DataConfig for the robot type,
read from `meta/modality.json`, and a mixture named `rosetta`. It points the
config's `datasets.vla_data` at them, and writes the contract and the layout
into the run directory (`rosetta_contract.yaml` and `rosetta_modality.json`).
Ports laid out otherwise, or of another robot type, are refused: starVLA
keeps every new embodiment's statistics under one tag, `new_embodiment`, so
it would merge them. The action horizon is
the config's `framework.action_model.action_horizon`. Set
`datasets.vla_data.video_backend` to one that decodes the port's codec:
`torchvision_av` reads AV1, LeRobot's default, and `--vcodec h264` at port
time suits `decord`.

## Serve

starVLA's server looks a checkpoint's DataConfig up in its registries, which
the hook filled in the training process. `rosetta-starvla-serve` fills them
again and runs that server. Run it from starVLA's repository root:

```bash
# in starVLA's environment, from starVLA's repository root
rosetta-starvla-serve --ckpt_path runs/arm/checkpoints/steps_100_pytorch_model.pt --port 10093
```

Every argument is starVLA's `server_policy`'s. Before it runs, the command
registers the layout from `rosetta_modality.json`. It normalizes each
request's state as training did, and drops it when the run trained without
state (`datasets.vla_data.include_state`). When a client connects, the
server also sends the contract and the contract keys the checkpoint takes,
so [`starvla_rosetta`](../../../policies/starvla/starvla_rosetta) sends those
and `inference_node` checks the frames.

## What is verified

The hooks and the model are tested against stand-ins for starVLA: a fake
policy server that speaks its protocol, and a policy wrapper with its
interface. They have also run once against starVLA at commit `312fac8`, on
an 8 GB laptop GPU:

1. Three SO-ARM101 MuJoCo episodes (901 frames, two cameras, state split
   into `arm` and `gripper` groups) ported with `rosetta_port` (AV1 video)
   and given a modality file.
2. QwenOFT on Qwen3.5-0.8B trained for 100 steps with
   `include_state: true` and `torchvision_av` decoding, through the
   `accelerate` command above. The VLM was frozen
   (`trainer.freeze_modules: qwen_vl_interface`) and the batch was 1, to fit
   beside another process on the GPU.
3. `rosetta-starvla-serve` served the checkpoint, and `policy_runner_node`
   with `inference_node` (this package's params file) drove it from a bag
   replayed under sim time. The runner passed the frame check against the
   served contract and published the chunks. The actions came back in the
   contract's units, inside the training data's range.

That run used starVLA's environment with one change, made outside it.
starVLA at `312fac8` pins `transformers==4.57.0`, and its Qwen3.5 backbone
needs `transformers>=5.2`. starVLA imports every framework at startup, and
its PI0 module uses `check_model_inputs`, a transformers 4.x decorator that
5.x no longer has. The run put
`transformers==5.3.0` and `huggingface-hub` 1.x first on `PYTHONPATH`, with
a stand-in for that one decorator. starVLA's Qwen2.5-VL and Qwen3-VL
backbones, which need no newer transformers, were not tried.

Bags recorded before the task moved to `rosetta.task` in the bag metadata
port with an empty task, which starVLA's dataloader skips.

## License

Apache-2.0
