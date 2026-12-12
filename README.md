<p align="center">
  <img alt="Rosetta" src="media/rosetta_logo.png" width="100%">
</p>

Rosetta connects a ROS 2 robot to a robot-learning framework such as
[LeRobot](https://github.com/huggingface/lerobot).

A robot publishes topics at whatever rate each sensor runs. A policy wants
one frame per tick, with a fixed set of keys. You write the mapping between
the two in a YAML file, the contract. Rosetta applies that one file when it
builds a dataset from bags and again when it runs the policy on the robot.

**Documentation: [iblnkn.github.io/rosetta](https://iblnkn.github.io/rosetta/)**

```yaml
robot_type: so_arm101
robot_interface: ros2
fps: 50
observations:
  observation.images.wrist:                          # key: what the model calls it
    channel: {topic: /wrist_camera/image_raw,        # channel: topic, type, QoS
              type: sensor_msgs/msg/Image}
    align: {strategy: hold, timeline: header}        # align: when
    apply: [resize: [480, 480]]                      # apply: how values change
  observation.state:
    channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
    align: {strategy: hold, timeline: header}
    select: [position.shoulder_pan_joint, position.elbow_flex_joint]   # select: which fields
    apply: [rad2deg]
actions:
  action:
    channel: {topic: /forward_position_controller/commands,
              type: std_msgs/msg/Float64MultiArray, safety: hold}
    align: {strategy: hold, timeline: receive}
    select: [shoulder_pan.pos, elbow_flex.pos]
    apply: [clamp: {min: -3.14159, max: 3.14159}, rad2deg]
```

Five steps. When you change the contract you redo steps 2 to 5. The bags
from step 1 stay.

```bash
ros2 launch rosetta_ros episode_recorder_launch.py contract_path:=robot.yaml                 # 1 record
$EDITOR robot.yaml                                                                           # 2 define
ros2 run rosetta_ros rosetta_port --raw-dir datasets/bags --contract robot.yaml --repo-id my # 3 prepare
lerobot-train --dataset.repo_id=my --policy.type=act --policy.push_to_hub=false \
    --output_dir=outputs/train/my                                                            # 4 train
ros2 launch rosetta_ros policy_runner_launch.py contract_path:=robot.yaml \
    pretrained_name_or_path:=outputs/train/my/checkpoints/last/pretrained_model              # 5 deploy
```

The recorder writes one bag per episode under `datasets/bags`. Start and stop
episodes from a second terminal with `ros2 run rosetta_ros episode_keyboard_node`.

New here? [Install](https://iblnkn.github.io/rosetta/installation.html), then
follow
[From bags to a moving arm](https://iblnkn.github.io/rosetta/tutorials/first-policy.html).

## Packages

This repository holds Rosetta's core and every package maintained with it,
grouped by role. `robots/` holds robot interfaces, grouped by the middleware
they adapt (ROS 2 today). `data/` holds dataset backends, which write frames
as training data or read training data back as frames. `policies/` holds
policy models and framework plugins, which run a trained policy on a live
robot. Core's modules
use the same names: `rosetta.robots`, `rosetta.data` and `rosetta.policies`.
[About the contract](https://iblnkn.github.io/rosetta/explanation/design.html)
explains the split.

| Package | Purpose |
|---------|---------|
| [`rosetta`](rosetta) | Core: contract, frame pipeline, the chunk policy runner, and the protocols for robot interfaces, dataset writers, policy runners and models. No ROS, no learning framework. |
| [`rosetta_ros`](robots/ros/rosetta_ros) | The ROS 2 robot interface: codecs, topic bridge, recorder, keyboard and policy runner nodes, `rosetta_port`, node toolkit |
| [`rosetta_interfaces`](robots/ros/rosetta_interfaces) | Action, service and message definitions for every Rosetta ROS 2 node, HIL included |
| [`rosetta_ros_hil`](robots/ros/rosetta_ros_hil) | Human-in-the-loop episode manager, built on `rosetta_ros`'s node toolkit |
| [`lerobot_dataset_rosetta`](data/lerobot/lerobot_dataset_rosetta) | LeRobot dataset writer, the default for `rosetta_port` |
| [`rerun_rosetta`](data/rerun/rerun_rosetta) | Rerun dataset backend: train on `.rrd` bags straight from a Rerun catalog server (experimental) |
| [`starvla_dataset_rosetta`](data/starvla/starvla_dataset_rosetta) | starVLA hooks: train starVLA on a Rosetta port and serve the checkpoint (experimental) |
| [`lerobot_rosetta`](policies/lerobot/lerobot_rosetta) | LeRobot policy model, the model `inference_node` runs |
| [`lerobot_robot_rosetta`](policies/lerobot/lerobot_robot_rosetta) | LeRobot `Robot` plugin, for LeRobot's own CLIs |
| [`lerobot_teleoperator_rosetta`](policies/lerobot/lerobot_teleoperator_rosetta) | LeRobot `Teleoperator` plugin (experimental) |
| [`starvla_rosetta`](policies/starvla/starvla_rosetta) | starVLA policy model: `inference_node` asks a starVLA policy server for chunks (experimental) |

On ROS 2, install `rosetta_ros`. It has the nodes, launch files and
`rosetta_port`, and brings `rosetta` and `rosetta_interfaces` with it. That
is all the robot side of a policy needs: LeRobot is installed where the
inference node runs. `rosetta` alone is the core library, with no nodes.

Robot interfaces, dataset backends and policy models can also live in their
own repositories. They register the same
entry points, and nothing in this repository changes.
[CONTRIBUTING.md](CONTRIBUTING.md) says which way to go.

## Status

- `main` is developed and tested on ROS 2 Lyrical (Python 3.14). CI runs no
  other distro.
- The LeRobot packages need LeRobot 0.7.
- LeRobot's live path takes one numeric observation key and one action key.
  The `Robot` plugin refuses a contract with more. The policy runner takes
  one action key.

## License

[Apache-2.0](LICENSE)
