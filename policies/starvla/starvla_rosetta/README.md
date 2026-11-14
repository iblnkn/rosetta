# starvla_rosetta

Rosetta's policy model for [starVLA](https://github.com/starVLA/starVLA).
**Experimental.** `inference_node` loads it by the name `starvla` and asks a
running starVLA policy server for each chunk of actions. starVLA runs the
checkpoint in its own server, so this package imports neither starVLA nor
torch. Training a starVLA policy on Rosetta recordings is in
[`starvla_dataset_rosetta`](../../../data/starvla/starvla_dataset_rosetta). The robot side that plays the chunks is core's chunk runner in
`policy_runner_node`.

It was written against the server protocol in starVLA's source and is tested
against a fake server. It has not run against a real starVLA checkpoint yet.
Unverified until it does:

- whether a checkpoint trained with state accepts it as one `(1, dim)` vector
  per example (`model.state_key`);
- the dtype of the actions a real server returns (the model casts to float32);
- `model.use_ddim` and `model.num_ddim_steps`, which earlier starVLA servers
  read.

## Entry points

| Group | Name | Target |
|---|---|---|
| `rosetta.policy_models` | `starvla` | `starvla_rosetta.model:StarVLAPolicyModel` |

## Run

Start starVLA's policy server with the checkpoint, then the inference node
with this package's params file and a policy runner on your contract:

```bash
ros2 launch rosetta_ros inference_launch.py \
    inference_params_file:=$(ros2 pkg prefix starvla_rosetta)/share/starvla_rosetta/params/inference.yaml
ros2 launch rosetta_ros policy_runner_launch.py contract_path:=robot.yaml launch_inference_node:=false
```

Configure fails when no server answers within `server.connect_timeout_s`.
Each request is one starVLA example: the images in `model.image_keys` order
(the request's order when empty), at the size the contract resized them to,
the task as `lang`, and the vector under `model.state_key` as `state` when
that is set. The server's actions are in robot units and the whole chunk
plays. The model answers no questions.

| Parameter | Default | Meaning |
|---|---|---|
| `server.host` | `127.0.0.1` | Host of the policy server. |
| `server.port` | `10093` | Port of the policy server. |
| `server.connect_timeout_s` | `30.0` | How long configure waits for the server. |
| `server.reply_timeout_s` | `60.0` | How long each request waits for its reply. |
| `server.unnorm_key` | `""` | The dataset stats the server unnormalizes actions with. Empty: its default. |
| `model.image_keys` | `""` | Comma-separated image keys in the order the checkpoint takes them. |
| `model.state_key` | `""` | The request vector sent as `state`. Empty: none. |
| `model.use_ddim` | `true` | Sent to the server with each request. |
| `model.num_ddim_steps` | `10` | Sent to the server with each request. |

## License

Apache-2.0. `starvla_rosetta/wire.py` follows starVLA's MIT-licensed
websocket client and msgpack-numpy packing; its header names them.
