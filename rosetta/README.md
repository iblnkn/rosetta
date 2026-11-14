# rosetta

Rosetta's core: the contract loader, the frame pipeline, the chunk policy
runner, and the protocols and registries that robot interfaces, dataset
writers, policy runners and policy models implement. A robot interface such
as [`rosetta_ros`](../robots/ros/rosetta_ros) turns a robot's middleware into
frames. A dataset writer such as
[`lerobot_dataset_rosetta`](../data/lerobot/lerobot_dataset_rosetta) turns
frames into training data. A policy model such as
[`lerobot_rosetta`](../policies/lerobot/lerobot_rosetta) turns an observation
into actions, which the chunk runner here plays on the robot. All three
register through entry points, so core imports none of them.

Core imports no ROS and no learning framework. It needs Python 3.12 or newer, `numpy` and `pyyaml`,
and installs and tests as a plain Python package. It has no nodes. Loading a
contract needs the robot interface it names installed: `robot_interface: ros2`
comes from `rosetta_ros`, which brings this package with it.

## Build

In a ROS 2 workspace:

```bash
colcon build --packages-up-to rosetta
source install/setup.bash
```

Without ROS, from the repository root:

```bash
pip install ./rosetta
```

## Documentation

- [Python API](https://iblnkn.github.io/rosetta/reference/python-api.html):
  the public modules
- [Contract](https://iblnkn.github.io/rosetta/reference/contract.html): the
  contract schema
- [Add a robot interface](https://iblnkn.github.io/rosetta/how-to/add-a-robot-interface.html),
  [Add a dataset writer](https://iblnkn.github.io/rosetta/how-to/add-a-dataset-writer.html)
  and [Add a policy runner](https://iblnkn.github.io/rosetta/how-to/add-a-policy-runner.html)
- Full Rosetta documentation: [iblnkn.github.io/rosetta](https://iblnkn.github.io/rosetta/)

## License

Apache-2.0
