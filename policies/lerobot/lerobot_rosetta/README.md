# lerobot_rosetta

Rosetta's policy model for
[LeRobot](https://github.com/huggingface/lerobot). It loads a LeRobot
checkpoint and predicts action chunks, in `inference_node`, which loads it
by the name `lerobot`, the node's default `framework`. The robot side that
plays the chunks is core's chunk runner in `policy_runner_node`, so a robot
needs this package only where the model runs. The dataset writer is in
[`lerobot_dataset_rosetta`](../../../data/lerobot/lerobot_dataset_rosetta).

This package is the Rosetta-to-LeRobot direction. The other direction, the
`Robot` and `Teleoperator` plugins that LeRobot itself discovers, is in
[`lerobot_robot_rosetta`](../lerobot_robot_rosetta) and
[`lerobot_teleoperator_rosetta`](../lerobot_teleoperator_rosetta). Their names
follow LeRobot's `lerobot_robot_*` and `lerobot_teleoperator_*` discovery
convention. This package matches neither prefix, so LeRobot never imports it.

The model is built on LeRobot 0.7's `lerobot.inference` and answers with
LeRobot's `PolicyRunner`. It imports no ROS. It also loads a LeRobot
`reward_classifier` checkpoint and answers with one reward per observation.

## Entry points

| Group | Name | Target |
|---|---|---|
| `rosetta.policy_models` | `lerobot` | `lerobot_rosetta.model:LeRobotPolicyModel` |

## Install

LeRobot has no rosdep key, so `rosdep install` neither installs it nor
reports it missing. Install it first, with its `dataset` extra and the
extra the policy type needs, on the machine that runs the model, as
[An existing workspace](https://iblnkn.github.io/rosetta/installation.html#an-existing-workspace)
shows, and build with the virtual environment those steps create. They also
install a draccus fork, because LeRobot can't load a config on Python 3.14 with
the released one. The package is not released to the ROS buildfarm.

`inference_node`, which loads the model, is in `rosetta_ros`, so build both:

```bash
python3 -m colcon build --packages-up-to lerobot_rosetta rosetta_ros
```

## Documentation

- [Prepare a dataset](https://iblnkn.github.io/rosetta/how-to/prepare-a-dataset.html)
  and [Deploy a policy](https://iblnkn.github.io/rosetta/how-to/deploy-a-policy.html)
- [LeRobot model parameters](https://iblnkn.github.io/rosetta/reference/nodes.html#lerobot-model-parameters)
  on `inference_node`, and
  [Chunk runner parameters](https://iblnkn.github.io/rosetta/reference/nodes.html#chunk-runner-parameters)
  on `policy_runner_node`
- [rosetta_port](https://iblnkn.github.io/rosetta/reference/rosetta-port.html)
- Full Rosetta documentation: [iblnkn.github.io/rosetta](https://iblnkn.github.io/rosetta/)

## License

Apache-2.0
