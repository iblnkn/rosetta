# Install

Install Rosetta one of three ways. Pick by what you already have.

| You have | Use |
|---|---|
| Nothing, and you want to run the tutorial | [ros-physical-ai/demos](#the-demos-workspace) |
| Nothing, and you have your own robot | [From source with pixi](#from-source-with-pixi) |
| A ROS 2 workspace already | [An existing workspace](#an-existing-workspace) |

`main` is developed and tested on ROS 2 Lyrical (Python 3.14). CI runs no other
distro.

## The demos workspace

[ros-physical-ai/demos](https://github.com/ros-physical-ai/demos) installs
ROS 2 Lyrical, Gazebo, Rosetta and LeRobot through [pixi](https://pixi.sh),
with a simulated SO-ARM101 and cameras. Linux only. You'll want a GPU for
training.

```bash
git clone https://github.com/ros-physical-ai/demos && cd demos
pixi install
pixi run install-deps    # imports the source packages, installs torch for your GPU
pixi run build
```

Run ROS commands inside `pixi shell`, or prefix them with `pixi run`. The
Zenoh router has to be up first, in its own terminal:

```bash
pixi run zenoh-router
```

The demos pin their own Rosetta commits in `pai.repos`. Those commits
predate the `rosetta_ros` package these docs use, so commands such as
`ros2 launch rosetta_ros ...` fail there until the demos update their pins.

## From source with pixi

The repository carries a [pixi](https://pixi.sh) environment: ROS 2 Lyrical
through [RoboStack](https://robostack.github.io/), and LeRobot 0.7.1 with
torch from PyPI. `pixi.lock` pins it for Linux x86_64, Linux aarch64 and
macOS arm64. CI tests Linux x86_64.

```bash
git clone https://github.com/iblnkn/rosetta.git && cd rosetta
pixi run build    # installs the environment on first use, then colcon build
```

Run ROS commands inside `pixi shell`, or prefix them with `pixi run`. Both
source `install/setup.bash`. Until the first build creates that file, every
pixi command prints `WARN Could not find activation scripts:` with its path.

`pixi run test` builds and runs every package's tests, and `pixi run lint`
runs the same pre-commit hooks as CI. `pixi task list` shows the rest.

`pixi.lock` has no Windows platform. On Windows, use the repository's dev
container, described in
[CONTRIBUTING.md](https://github.com/iblnkn/rosetta/blob/main/CONTRIBUTING.md#development-environment).

The environment leaves `RMW_IMPLEMENTATION` unset, so ROS uses its default
RMW. To use Zenoh instead, start the router in its own terminal and leave it
running:

```bash
pixi run start-zenoh
```

Then set the variable in each terminal where you run nodes:

```bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

## An existing workspace

1. Clone the repository into your workspace's `src/`, install the ROS
   dependencies, and build `rosetta_ros` with what it depends on:

   ```bash
   git clone https://github.com/iblnkn/rosetta.git src/rosetta
   sudo apt update
   rosdep update
   rosdep install --from-paths src --ignore-src -y
   colcon build --packages-up-to rosetta_ros
   source install/setup.bash
   ```

   `rosetta_ros` has the nodes, launch files and `rosetta_port`, and
   brings `rosetta` and `rosetta_interfaces` with it. To build everything,
   including `rosetta_ros_hil` and the LeRobot packages, drop
   `--packages-up-to rosetta_ros`.

2. For LeRobot, install it into a virtual environment in the workspace, then
   build with that environment's Python. `rosetta_port` with the LeRobot
   writer, `inference_node` with the LeRobot model, and the LeRobot plugins
   all need it. `policy_runner_node` does not: the robot side of a policy runs
   without LeRobot, so a robot that only runs policies can skip this step and
   run the inference node elsewhere. LeRobot's draccus dependency needs a
   Python 3.14 fix that isn't released, so install it from a fork that has it:

   ```bash
   sudo apt install python3-venv
   python3 -m venv --system-site-packages venv
   touch venv/COLCON_IGNORE
   source venv/bin/activate
   pip install \
       "draccus @ git+https://github.com/francocipollone/draccus.git@8976f1d5bd3c7f78521f43c9c302396076064af2" \
       "lerobot[dataset]>=0.7,<0.8"
   python3 -m colcon build
   source install/setup.bash
   ```

   `--system-site-packages` lets the environment see ROS's Python packages,
   and `COLCON_IGNORE` keeps colcon from building it. Build with
   `python3 -m colcon` from then on, with the environment active. It makes the
   nodes start with the environment's Python, so `ros2 run` and `ros2 launch`
   find LeRobot in any terminal that sources the workspace. After a plain
   `colcon build` they start with the system Python, which doesn't have
   LeRobot. `lerobot-train` runs only with the environment active.

   The LeRobot packages require LeRobot 0.7, and CI tests its newest
   release. Add the `training` extra if you'll run `lerobot-train`, and the
   extra a policy type needs, such as `smolvla`, on the machine that runs its
   inference node.

   The starVLA model, `starvla_rosetta`, also needs `websockets`, which
   rosdep doesn't install for it:

   ```bash
   sudo apt install python3-websockets
   ```

   Outside a virtual environment, pip stops with
   `error: externally-managed-environment`, because Ubuntu 26.04 reserves its
   system Python for apt. The ROS 2 docs describe virtual environments in
   [Using Python Packages with ROS 2](https://docs.ros.org/en/lyrical/Developer-Tools/Build/Using-Python-Packages.html).

## Check the install

List the recorder's launch arguments, then load a bundled contract:

```bash
ros2 launch rosetta_ros episode_recorder_launch.py --show-args
python3 -c "from rosetta.contract.schema import load_contract; load_contract('$(ros2 pkg prefix rosetta_ros)/share/rosetta_ros/contracts/so_101.yaml'); print('OK')"
```

The first command lists arguments from `params_file` to `activate`. The
second prints `OK`.

With `lerobot_dataset_rosetta` built, `ros2 run rosetta_ros rosetta_port --help`
lists `lerobot` after `Installed:` under `--format`. That list comes from
the built dataset writers and does not check that LeRobot itself imports.
