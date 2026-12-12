# rosetta_ros

The ROS 2 robot interface for [Rosetta](https://github.com/iblnkn/rosetta).
It connects Rosetta's core to a ROS 2 graph and registers as the `ros2` robot
interface, the value a contract declares as `robot_interface: ros2`.

It has two halves, which share a node toolkit.

Recording writes bags of raw messages. The contract picks the topics, and
nothing is decoded:

- `episode_recorder_node` and `episode_keyboard_node`, with their launch files
  and params files
- `bag_topics`, which topics a bag gets and with what QoS, and
  `bag_metadata`, the task, contract and goal id stored in each bag

Frames apply the contract to ROS 2 messages, live and from bags, through
Rosetta's core:

- decoders and encoders for common sensor and command message types
- `TopicBridge`, which samples subscriptions into frames and publishes actions
- `policy_runner_node` and `inference_node`, with their launch files and
  params files
- `rosetta_port`, which turns recorded bags into a dataset

The node toolkit (`RosettaLifecycleNode`, `lifecycle`, `goals` and others) is
what both halves' nodes, and apps such as
[`rosetta_ros_hil`](../rosetta_ros_hil), build on. Example contracts are in
`contracts/`: `so_101.yaml`, `turtlebot3.yaml`, and `stone.yaml`, the annotated
tour of the contract format.

Learning frameworks connect through dataset writers such as
[`lerobot_dataset_rosetta`](../../../data/lerobot/lerobot_dataset_rosetta),
which `rosetta_port` loads by name, and policy models such as
[`lerobot_rosetta`](../../../policies/lerobot/lerobot_rosetta), which
`inference_node` loads by name. `policy_runner_node` runs core's chunk runner
and needs no framework on its machine.

## Build

```bash
colcon build --packages-up-to rosetta_ros
source install/setup.bash
```

## Run

Record episodes against a contract. Each episode is one bag directory under
`datasets/bags` in the current directory.

```bash
ros2 launch rosetta_ros episode_recorder_launch.py contract_path:=robot.yaml
```

Drive the recorder from a second terminal with `r` to start, `s` to stop and
`d` to discard:

```bash
ros2 run rosetta_ros episode_keyboard_node
```

Every launch file prints its arguments with `--show-args`.

## Documentation

- [Record episodes](https://iblnkn.github.io/rosetta/how-to/record-episodes.html)
  and [Deploy a policy](https://iblnkn.github.io/rosetta/how-to/deploy-a-policy.html)
- [Nodes](https://iblnkn.github.io/rosetta/reference/nodes.html): parameters,
  topics, services and actions
- [rosetta_port](https://iblnkn.github.io/rosetta/reference/rosetta-port.html)
- Full Rosetta documentation: [iblnkn.github.io/rosetta](https://iblnkn.github.io/rosetta/)

## License

Apache-2.0
