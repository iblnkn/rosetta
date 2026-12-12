# starvla_rosetta

Rosetta's policy model for [starVLA](https://github.com/starVLA/starVLA).
**Experimental**, written against starVLA commit `312fac8`. `inference_node` loads it by the name `starvla` and asks a
running starVLA policy server for each chunk of actions. starVLA runs the
checkpoint in its own server, so this package imports neither starVLA nor
torch. Training a starVLA policy on Rosetta recordings is in
[`starvla_dataset_rosetta`](../../../data/starvla/starvla_dataset_rosetta). The robot side that plays the chunks is core's chunk runner in
`policy_runner_node`.

It is tested against a fake server that speaks starVLA's protocol, and has
run once against a real checkpoint served by `rosetta-starvla-serve` (see
[What is verified](../../../data/starvla/starvla_dataset_rosetta#what-is-verified)).

## Entry points

| Group | Name | Target |
|---|---|---|
| `rosetta.policy_models` | `starvla` | `starvla_rosetta.model:StarVLAPolicyModel` |

## Run

Start the policy server with the checkpoint (`rosetta-starvla-serve` for one
trained on Rosetta data, see
[`starvla_dataset_rosetta`](../../../data/starvla/starvla_dataset_rosetta#serve)),
then the inference node with this package's params file and a policy runner
on your contract:

```bash
ros2 launch rosetta_ros inference_launch.py \
    inference_params_file:=$(ros2 pkg prefix starvla_rosetta)/share/starvla_rosetta/params/inference.yaml
ros2 launch rosetta_ros policy_runner_launch.py contract_path:=robot.yaml launch_inference_node:=false
```

Configure fails when no server answers within `server.connect_timeout_s`.
Each request is one starVLA example: the RGB images, at the size the
contract resized them to, the task as `lang`, and the state vectors joined
as one `(1, dim)` `state`. Which images and which state, in which order,
come from what `rosetta-starvla-serve` sends when the model connects, along
with the contract the checkpoint was trained on, which the runner checks
the frames against. For a server that sends none of that, set
`model.image_keys` and `model.state_keys`. Without them, every image goes in
the request's order and no state. A depth image is refused. The server's
actions are in robot units and the whole chunk plays. The model answers no
questions.

A connection that drops (the server restarted, or closed it after a failure)
is opened again and the request sent once more. A reply that times out
drops the connection, so its late reply never answers the next request.
Keep `server.reply_timeout_s` at or under the runner's
`inference_timeout_s`, which ends the run. starVLA's frameworks take their
sampling options (M1's DDIM steps, for example) from their own defaults.

| Parameter | Default | Meaning |
|---|---|---|
| `server.host` | `127.0.0.1` | Host of the policy server. |
| `server.port` | `10093` | Port of the policy server. |
| `server.connect_timeout_s` | `30.0` | How long configure waits for the server. |
| `server.reply_timeout_s` | `5.0` | How long each request waits for its reply, in seconds. |
| `server.unnorm_key` | `""` | The dataset stats the server unnormalizes actions with. Empty: its default. |
| `model.image_keys` | `""` | Comma-separated image keys in the order the checkpoint takes them. Empty: the server's, else every image in the request's order. |
| `model.state_keys` | `""` | Comma-separated vector keys joined into `state`, in order. Empty: the server's, else none. |

## License

Apache-2.0. `starvla_rosetta/wire.py` follows starVLA's MIT-licensed
websocket client and msgpack-numpy packing. Its header names them, and the
repository's `NOTICE` file carries their license notices.
