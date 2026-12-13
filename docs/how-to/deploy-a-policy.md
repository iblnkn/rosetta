# Deploy a policy

Run a trained checkpoint on the robot. The policy runner owns the robot side:
it reads the contract's observation topics, publishes its action topics, and
serves the `run_policy` action. It needs no policy framework installed. An
inference node holds the model and turns each observation into a chunk of
actions, and it needs the framework the checkpoint was trained with. Their
parameters are under
[policy_runner_node](../reference/nodes.md#policy_runner_node) and
[inference_node](../reference/nodes.md#inference_node).

You need a checkpoint (see [Train a policy](train.md)), the contract its
dataset was ported with, and the robot or simulator publishing the contract's
observation topics.

## Start the runner

```bash
ros2 launch rosetta_ros policy_runner_launch.py \
    contract_path:=robot.yaml \
    pretrained_name_or_path:=outputs/train/my_policy/checkpoints/last/pretrained_model
```

- `contract_path` is the contract to run on. Leave it out to use the
  contract the checkpoint was trained with, as in
  [Use the contract from training](#use-the-contract-from-training).
- `pretrained_name_or_path` is a local checkpoint directory or a Hugging Face
  Hub model id. The package params file leaves it empty, and the inference
  node fails configure with `pretrained_name_or_path is required` without
  it.

A checkpoint may read the contract's observations under other names. A
SmolVLA fine-tuned from `lerobot/smolvla_base` with `--rename_map` reads
`observation.images.wrist` as `observation.images.camera1`, for example. The
inference node serves each observation under the name the checkpoint reads
it by, and leaves out any the checkpoint doesn't take.
- Add `use_sim_time:=true` for a simulator.

The launch file starts `policy_runner_node` and `inference_node`, then
configures and activates both. Configuring the inference node loads the
model, downloading it from the Hub first if it isn't cached. It logs
`Loaded <checkpoint> on <device>` with the features the model takes once it's
ready. The model runs on `cuda` by default and falls back to `cpu`, with a
warning, on a machine without CUDA. Pass `device:=cpu` to choose it.

## Start and stop a run

In a second terminal, start a run with the task the episodes were recorded
with:

```bash
ros2 action send_goal --feedback /run_policy \
    rosetta_interfaces/action/RunPolicy "{task: 'place cubes on tray'}"
```

Feedback reports `published_actions`, `queue_depth` and `inference_s`, the
seconds the last inference request took. A run lasts until it's canceled,
unless the goal sets `max_duration_s` or the node sets
`default_max_duration_s`.

Ctrl+C on `ros2 action send_goal` cancels the run. The client may print
`Executor is already spinning` as it exits. The cancel still reaches the
runner, which stops and publishes each action channel's `safety` value (see
[Set the action's safety](write-a-contract.md#set-the-actions-safety)).

A run also ends, with `termination_reason: error`, when the inference node
stops answering or an observation stream stops delivering. The `message` says
which. The inference limits are under
[Chunk runner parameters](../reference/nodes.md#chunk-runner-parameters), and
the stream limit is the node's `observation_timeout_s`, under
[policy_runner_node](../reference/nodes.md#policy_runner_node).

## Use the contract from training

`rosetta_port` copies the contract into the dataset as
`meta/rosetta_contract.yaml`, and `rosetta-lerobot-train` copies it into each
checkpoint's `pretrained_model/`. A `lerobot-train` checkpoint doesn't carry
it, so copy it there yourself:

```bash
cp datasets/my_dataset/meta/rosetta_contract.yaml \
    outputs/train/my_policy/checkpoints/last/pretrained_model/
```

Then leave `contract_path` out, and the runner runs on exactly the contract
the policy was trained with:

```bash
ros2 launch rosetta_ros policy_runner_launch.py \
    pretrained_name_or_path:=outputs/train/my_policy/checkpoints/last/pretrained_model
```

The node logs `Using the contract found in the checkpoint:` with the path.
With no such file, configure fails with `contract_path parameter required`.
Only the checkpoint directory is looked in. A Hub repo ID never is, so a
checkpoint pulled from the Hub always needs `contract_path`.

A `contract_path` you pass must give the policy the same frames as the
checkpoint's contract, when the checkpoint has one: the same fps,
and for each stream the same key, dtype, shape and `apply`. Otherwise each
run ends before anything moves, with `The model was trained on a contract
that gives it other frames than this one`. The inference node sends the
checkpoint's contract to the runner, so the check holds when the two run on
different machines. For a Hub checkpoint it is the `rosetta_contract.yaml` in
the downloaded snapshot, which `--policy.push_to_hub` doesn't upload. A
checkpoint with no contract leaves nothing to compare with. The model then
checks what it is sent itself. Whether an image of another size than the
checkpoint's works depends on the policy: LeRobot's SmolVLA takes it, and
ACT ends each run with `Inference failed: ValueError: RGB feature shape
differs from checkpoint: <key>.`

The action channel can change too. The policy only sees the action vector
the contract builds, so a policy trained on one message type can command
another, as long as each value keeps its meaning: the same joints in the
same order, the same units, and the same kind of quantity. To deploy a policy
trained on `std_msgs/msg/Float64MultiArray` commands to a forward controller
on a `joint_trajectory_controller` instead, change the action channel's
`topic` and `type`, and give `select` the joint names, in the same order:

```yaml
actions:
  action:
    channel:
      topic: /joint_trajectory_controller/joint_trajectory
      type: trajectory_msgs/msg/JointTrajectory
      safety: hold
    align: {strategy: hold, timeline: header}
    select: [position.shoulder_pan_joint, position.shoulder_lift_joint, position.elbow_flex_joint]
    apply: [rad2deg]
```

Keep `apply` as it was. The run checks that it, the fps and each stream's
dtype and shape still match the checkpoint's contract, and leaves the channel
and its type free. Select names that differ from the checkpoint's are logged
at the start of each run, one line per key, such as `observation.state was
trained on other values than this contract gives: position.j1 -> effort.j1`.
The run still goes ahead, since another robot's joints are named otherwise,
but a position where the policy learned an effort shows there. A chunk policy gets the most from a trajectory channel, which plays each chunk
on the controller's clock (see
[Drive a joint_trajectory_controller](#drive-a-joint_trajectory_controller)).

A depth observation (`dtype: depth`) records, ports and trains, but LeRobot
0.7 serves RGB inputs only: `inference_node` refuses a checkpoint with a
one-channel input at configure, naming it.

## Run inference on another machine

The inference node can run on a GPU machine in the same ROS 2 graph while the
runner stays on the robot. The GPU machine needs `rosetta_ros` and
`lerobot_rosetta` built, plus any LeRobot extra the policy type needs, and
the same `ROS_DOMAIN_ID` as the robot. The robot needs `rosetta_ros` and
nothing from LeRobot. On the GPU machine:

```bash
ros2 launch rosetta_ros inference_launch.py \
    pretrained_name_or_path:=<checkpoint>
```

`<checkpoint>` is a path on the GPU machine or a Hub repo ID. On the robot,
start the runner without its own inference node:

```bash
ros2 launch rosetta_ros policy_runner_launch.py \
    contract_path:=robot.yaml \
    launch_inference_node:=false
```

The runner sends each request on `/inference/request` and reads the reply on
`/inference/reply`, which the inference node serves under its default name.
Each request carries the observation's images as uncompressed
`sensor_msgs/Image` messages, so every request crosses the network at full
contract resolution. A run that starts while no inference node is up, or
before it has loaded the model, ends with `No capabilities on
/inference/capabilities within 5 s: is the model loaded?`. The wait is
`inference_timeout_s`.

## Tune the chunking

The runner asks the inference node for a chunk of actions at a time and
queues them. A new chunk drops the actions that already played since its
observation and replaces the rest of the queue. When to ask, and how long
the robot may hold when the queue runs dry, are runner parameters under
`chunk.`. To change them, put them in a params file under a `policy_runner`
section. It only needs the keys it changes:

```yaml
policy_runner:
  ros__parameters:
    chunk:
      refill_seconds: 1.0
      starvation_grace_s: 2.0
```

Pass it with `params_file:=tuning.yaml`. A file with no section that applies
to `policy_runner` fails the launch.

| Parameter | Default | Meaning |
|---|---|---|
| `chunk.refill_seconds` | `0.5` | Seconds of actions left when the next chunk is requested. Raise it when the model is slow to reply. |
| `chunk.starvation_grace_s` | `1.0` | Seconds the robot may hold, out of actions, before the run ends. |

The timeouts that end a run are under
[Chunk runner parameters](../reference/nodes.md#chunk-runner-parameters).

## Smooth chunk boundaries with RTC

Two chunks predicted from different observations rarely agree where one
replaces the other, and the robot can jerk at the switch. LeRobot's real-time
chunking (RTC) predicts the next chunk to continue the actions still queued.
To turn it on, set `execution.rtc_mode` for the inference node:

```yaml
inference:
  ros__parameters:
    execution:
      rtc_mode: guided
```

`guided` works with any LeRobot policy that supports RTC, such as π0, π0.5
and SmolVLA, and adds work to every prediction, so each chunk takes longer.
`trained` needs a checkpoint trained for RTC. ACT and diffusion policies
support neither and fail configure. The robot side needs no change: every
request already carries what the robot is still going to play. The
parameters are under
[LeRobot model parameters](../reference/nodes.md#lerobot-model-parameters).

## Drive a joint_trajectory_controller

To command an arm through ros2_control's `joint_trajectory_controller`, make
the contract's action channel its `~/joint_trajectory` topic with type
`trajectory_msgs/msg/JointTrajectory`, one `select` entry per joint:

```yaml
actions:
  action:
    channel:
      topic: /joint_trajectory_controller/joint_trajectory
      type: trajectory_msgs/msg/JointTrajectory
      safety: hold
    align: {strategy: hold, timeline: header}
    select: [position.shoulder_pan_joint, position.shoulder_lift_joint, position.elbow_flex_joint]
```

Each tick, the rest of the chunk goes to the controller as one trajectory,
one point per tick, on the schedule the chunk started with. The controller
plays it on its own clock, so a late tick in the runner doesn't reach the
arm. With `safety: none` the arm keeps playing the last trajectory after the
policy stops; `hold` stops it at the action that was playing. Between
points it interpolates linearly, which only shows when the controller's
`update_rate` is above the contract's `fps`. Rolling's controller can also
upsample positions-only points into a smooth spline
(`positions_upsampling.enable`). Rosetta has not been tested with it.

## Run with LeRobot's own tools

With `lerobot_robot_rosetta` installed, LeRobot's CLIs list the robot as
`--robot.type=rosetta`, configured by the contract:

```bash
lerobot-record --robot.type=rosetta --robot.config_path=robot.yaml ...
lerobot-replay --robot.type=rosetta --robot.config_path=robot.yaml ...
```

The plugin creates a ROS 2 node, so ROS 2 has to be installed and sourced. On
connect it refuses a contract with more than one numeric observation key,
more than one action key, or a numeric source without `select`, because
LeRobot's live path merges every numeric value into one `observation.state`
and one `action`. It then waits for every observation stream to deliver,
`--robot.warmup_timeout_s` seconds at most (default 5), and `connect()`
fails if one never does, so a policy never sees zero-filled frames.

In LeRobot 0.7, `lerobot-record` records from a teleoperator and runs no
policy. The tool that runs one, `lerobot-rollout`, doesn't work with this
plugin. It passes the policy only the numeric features named
`<name>.pos` or `<name>.vel`, and the plugin names each value by its
`select` name, such as `position.shoulder_pan_joint`. The policy then gets
no `observation.state`, and an ACT policy fails with `KeyError:
'observation.state'`. Deploy with the policy runner instead.
