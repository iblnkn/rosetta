# Nodes

The `rosetta_ros` package installs five executables. Four are nodes and are
described on this page: `episode_recorder_node`, `episode_keyboard_node`,
`policy_runner_node` and `inference_node`. The fifth, `rosetta_port`, ports bags into datasets
and has its own page, [rosetta_port](rosetta-port.md). The human-in-the-loop
manager, `hil_episode_manager_node`, is in
[`rosetta_ros_hil`](https://github.com/iblnkn/rosetta/tree/main/robots/ros/rosetta_ros_hil).
The message, service and action fields are on [Interfaces](interfaces.md).

Every launch file prints its arguments and defaults:

```bash
ros2 launch rosetta_ros episode_recorder_launch.py --show-args
```

## Parameter layering

`episode_recorder_launch.py` and `policy_runner_launch.py` build the node's
parameters from three layers. A later layer wins.

1. The package params file, `params/episode_recorder.yaml` or
   `params/policy_runner.yaml`.
2. The file given as `params_file`. It only needs the keys it changes.
3. The launch arguments. An empty launch argument keeps the value from the
   files. `contract_path` is always passed.

A params file can hold sections keyed `/**`, `/**/<node>`, `<node>` (or
`/<node>`) and `/<namespace>/<node>`. Every section that names the node
applies, merged in that order, so the more specific key wins. A file that has
sections but none for the node fails the launch with `no section applies to
node`. The layers are passed as dictionaries, so both launch files also work
when another launch file includes them under a namespace.

`ros2 launch` rejects an empty value (`contract_path:=` is a malformed launch
argument), so these launch files always load a contract file. The checkpoint
fallback for an empty `contract_path` is only reachable with `ros2 run`.

## Lifecycle

`episode_recorder_node` and `policy_runner_node` are lifecycle nodes.
`episode_keyboard_node` is a plain node. Both lifecycle launch files take
`configure` and `activate` (both default `true`), which drive those
transitions once, at start. Later transitions are the operator's: a node
deactivated, or cleaned up and configured again, with `ros2 lifecycle set`
stays inactive until it is activated.

| Transition | Effect |
|---|---|
| `configure` | Load the contract and create subscriptions, inactive publishers, the action server and the services. On any error the node tears down what it built and returns to `unconfigured`. If that teardown also fails, the node is finalized. |
| `activate` | Activate publishers, then accept work. |
| `deactivate` | Stop accepting work, stop work in progress (waiting up to 5 s), publish the safety action, then deactivate publishers. The recorder has no safety action. |
| `cleanup` | Fails while work is in progress. Otherwise releases everything `configure` created. |
| `shutdown` | Stop, wait, publish the safety action, release. |

Ctrl+C runs the `shutdown` transition before the process exits, so an open bag
is closed and the safety action is published.

A node runs one piece of work at a time, started by an action goal or by its
start service. Work requested while busy or while the node is not active is
rejected. A rejected start service returns `accepted: false` with `message:
Rejected: already busy` or `Rejected: node not active`.

The goal's terminal state follows its `termination_reason`:

| `termination_reason` | Goal state |
|---|---|
| any, after a client cancel | `CANCELED` |
| `error`, `node_deactivated` | `ABORTED` |
| `stopped`, `timeout`, `completed` | `SUCCEEDED` |

Each node has a `~/start_*` service that starts the same work without a goal,
and a `~/cancel_*` service. For goal-started work the cancel service sends a
cancel to the node's own action server, so the goal ends `CANCELED` exactly as
if an action client had canceled it. For service-started work it stops the
work with `termination_reason: canceled`. A cancel service with nothing
running returns `success: false`.

Work started by a service has no goal, so it has no action feedback or result.
Its progress is on `~/status` and its result on `~/result`, which every node
publishes however the work started.

## episode_recorder_node

Records bags. Node name `episode_recorder`. Launch file
`episode_recorder_launch.py`.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `contract_path` | string | `""` | Contract file. Required: configure fails with `contract_path parameter required` when empty. The launch file defaults to `contracts/so_101.yaml`. Read-only. |
| `bag_base_dir` | string | `datasets/bags` | Directory for bags. Relative paths resolve against the current directory. `~` expands. Created at configure. Read-only. |
| `storage_id` | string | `mcap` | rosbag2 storage plugin, passed unchecked. Read-only. |
| `record_all` | bool | `true` | Also record every other topic on the graph, discovered at each recording start. Read-only. |
| `exclude_topics` | string[] | `[""]` (none) | Regexes, `ros2 bag record --exclude` syntax. Discovered topics that match are skipped. Read-only. |
| `include_topics` | string[] | `[""]` (none) | Regexes. Discovered topics that match are recorded despite `exclude_topics` and the camera rule. Read-only. |
| `default_task` | string | `""` | Task used when a goal or service call leaves `task` empty. Read at each recording start. |
| `default_max_duration_s` | double | `0.0` | Seconds. Used when the goal's `max_duration_s` is zero or less. Zero or less records until stopped. Read at each recording start. |
| `feedback_rate_hz` | double | `2.0` | Hz, 0.1 to 1000. Rate of action feedback and `~/status`. Read at each recording start. |
| `embed_contract` | bool | `true` | Copy the contract file's text, comments included, into each bag's `metadata.yaml`. Read-only. |
| `use_sim_time` | bool | `false` | Stamp messages with sim time and record `/clock` as a contract topic. |

Launch arguments: `params_file`, `contract_path`, `bag_base_dir`,
`storage_id`, `use_sim_time`, `log_level`, `configure`, `activate`.
`params/episode_recorder.yaml` sets the same values as the defaults in the
table.

| Name | Kind | Type |
|---|---|---|
| `record_episode` | action server | `rosetta_interfaces/action/RecordEpisode` |
| `~/start_recording` | service | `rosetta_interfaces/srv/StartRecording` |
| `~/cancel_recording` | service | `std_srvs/srv/Trigger` |
| `~/delete_last_bag` | service | `std_srvs/srv/Trigger` |
| `~/status` | publisher | `rosetta_interfaces/msg/RecordEpisodeStatus`, reliable, depth 10 |
| `~/result` | publisher | `rosetta_interfaces/msg/RecordEpisodeResult`, reliable, transient-local, depth 1 |
| contract topics | subscriptions | The types the contract declares, with its QoS |
| discovered topics | subscriptions | With `record_all`, per recording |

With the default namespace these are `/record_episode` and
`/episode_recorder/...`.

`~/delete_last_bag` deletes the last recording's bag directory, including a
failed partial bag. Called during a recording, it marks that recording for
deletion when it ends. It returns `success: false` with `No bag to delete`
when there is none. Starting a new recording makes the previous bag no longer
deletable.

`~/status` carries the feedback fields at `feedback_rate_hz` while a recording
runs. `~/result` carries the result fields once per recording, and a late
subscriber gets the last one.

### Recorded topics

- Contract topics are every source in every frame section, the `teleop`
  `input` and `feedback` channels, the `tasks` and `adjunct` channels, and
  `/clock` under `use_sim_time`. `teleop.events` is not a contract topic. A
  topic declared twice with different types or QoS fails configure.
- The recorder subscribes to contract topics at configure, so a recording
  captures them from its first instant. A type that does not import fails
  configure. Transient-local contract topics, such as `/tf_static`, are the
  exception: they are subscribed at each recording start instead, so their
  latched messages land in every bag, and a type that does not import fails
  that recording.
- A contract topic with no messages is marked `(!)` in the per-topic summary
  logged when a recording ends. Nothing stops a recording from starting
  without it.
- When an observation or action topic has no messages, the summary is logged
  as a warning and the result's `message` names the topics, as
  `no messages on: /joint_states`. The termination reason and the goal state
  are unchanged, and the bag is kept. A recording that ends in an error, or
  whose bag was deleted, reports its error or nothing instead.
- With `record_all`, topics on the graph that are not contract topics are
  discovered at each recording start. `/rosout` and `/parameter_events` are
  skipped unless `include_topics` matches them. A topic whose type does not import is skipped with a
  warning. The subscription QoS is reliable or transient-local only when
  every publisher offers it.
- Each camera records one stream. For a raw `sensor_msgs/msg/Image` topic and
  its `image_transport` re-encodings, a stream named in the contract or
  matching `include_topics` wins. Otherwise the first stream not excluded, in
  the order `/compressed`, `/zstd`, `/theora`, `/compressedDepth`, raw.

### Bags

- Each recording is one bag directory, `<bag_base_dir>/<seconds>_<nanoseconds>`,
  named from the wall clock at start and zero-padded to ten and nine digits.
- The bag timestamp of each message is the node clock at receipt. Under
  `use_sim_time` that is sim time. The message's own `header.stamp` is
  unchanged.
- After the bag closes, `metadata.yaml` gets `custom_data` keys:
  `rosetta.task` when the task is non-empty,
  `rosetta.contract_yaml` with `embed_contract`, and `rosetta.goal_id` (the
  goal UUID) for goal-started recordings.
- A failed bag write ends the recording with `termination_reason: error` and
  the failure in `message`.
- `termination_reason` is one of `stopped`, `timeout`, `canceled`,
  `node_deactivated`, `error`. `bag_path` is set on every path, including
  errors.

## episode_keyboard_node

Drives the recorder's `RecordEpisode` action from a terminal. Node name
`episode_keyboard`.
Launch file `episode_keyboard_launch.py`. It needs an interactive terminal.
Without one it exits with `Failed to enable raw terminal mode. Are you running
in an interactive terminal?`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `recorder_action_name` | string | `/record_episode` | The recorder's `RecordEpisode` action. Same default as `rosetta_ros_hil`'s parameter of that name. |
| `recorder_ns` | string | `/episode_recorder` | The recorder node's full name. The keyboard calls `<recorder_ns>/delete_last_bag`. |
| `default_task` | string | `""` | Initial task for recordings. The `t` key changes it. |

Launch arguments: `recorder_action_name`, `recorder_ns`, `default_task`.

| Key | Action |
|---|---|
| `r`, right arrow | Send a goal with the current task and `max_duration_s` 0, so the recorder's `default_max_duration_s` applies. |
| `s`, left arrow | Cancel the goal. The bag is kept, and the recording ends with `termination_reason: canceled`. A refused cancel prints `Stop failed` and the keyboard stays recording. |
| `d`, Backspace | Call `delete_last_bag`. Before the goal's result arrives, that marks the recording's bag for deletion when it ends, and the goal is then canceled if it is recording. |
| `t` | Edit the task. Enter applies, Esc cancels. |
| `h`, `?` | Print the key help. |
| `q` | Quit. |

When a goal's result arrives, the keyboard prints the message count and bag
path, or the error. A recording that ends on its time limit adds `(time
limit)`, one ended by a deactivate adds `(recorder deactivated)`, and one
the recorder stopped for no named reason adds `(stopped by the recorder)`. A
non-empty `message` on a kept bag is printed with a reminder that `d` deletes
it. A recording `d` deletes prints only the deletion, unless it ended in an
error. Recordings other clients start are not reported.

Letter keys also work in upper case. Beyond the topics and services every
rclpy node has, the node has one action client, for `recorder_action_name`,
and one service client, for `delete_last_bag`.

## policy_runner_node

Runs a policy on the live robot through a policy runner. Node name
`policy_runner`. Launch file `policy_runner_launch.py`, which also starts the
[inference_node](#inference_node) the runner asks for actions. The default
runner, `chunk`, needs no policy framework on the machine it runs on.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `contract_path` | string | `""` | Contract file. Empty uses the `rosetta_contract.yaml` in the `pretrained_name_or_path` directory, as in [Contract from the checkpoint](#contract-from-the-checkpoint). The launch argument defaults to empty, which keeps the params-file value. Read-only. |
| `pretrained_name_or_path` | string | `""` | Checkpoint, a local path or a Hugging Face Hub repo ID. With `contract_path` empty, the local directory its contract is read from. `policy_runner_launch.py` passes the same value to the inference node it starts, which loads the model. Read-only. |
| `runner` | string | `chunk` | Policy runner, by its name in the `rosetta.policy_runners` entry-point group. `chunk` is core's chunk runner, which plays action chunks from the inference node whatever framework the model is. `classifier` is core's classifier runner, which publishes one reward per tick on the contract's `rewards` channels. Read-only. |
| `buffer_backends` | string | `""` | Comma-separated rosidl buffer backends that subscriptions accept, such as `cuda` (ROS 2 Lyrical and newer). A stream accepts them only when its decoder and every `apply` operator handle device memory (`sensor_msgs/msg/Image`, `tensor_msgs/msg/ExperimentalTensor` and `resize` do). Such values are decoded, and images resized, on their device. The request to the inference node carries each image in host memory. Configure logs which streams accept device memory and why the others do not. Empty accepts host memory only. Read-only. |
| `default_task` | string | `""` | Task used when a goal or service call leaves `task` empty. Read at each run start. |
| `default_max_duration_s` | double | `0.0` | Seconds. Used when the goal's `max_duration_s` is zero or less. Zero or less runs until stopped. Read at each run start. |
| `observation_timeout_s` | double | `5.0` | Seconds. The run ends with `error` when an observation stream has received no message for this long, counted from the run start or the stream's last message, whichever is later, on the node clock. Every `align` strategy counts. Latched (`transient_local`) streams are exempt. Zero or less disables it. Read at each run start. |
| `feedback_rate_hz` | double | `2.0` | Hz, 0.1 to 1000. Rate of action feedback and `~/status`. Read at each run start. |
| `inference_timeout_s` | double | `5.0` | Seconds. The run ends with `error` when the inference node takes longer than this to reply, or when none is listening, on wall time. Declared when a runner opens its inference link at configure. Read at each request. |
| `use_sim_time` | bool | `false` | Use the `/clock` time. Both watchdogs and the chunk runner's ticks, refill and hold grace then count on it, so a paused simulator pauses them. `inference_timeout_s` stays on wall time. |

Launch arguments: `params_file`, `contract_path`,
`pretrained_name_or_path`, `buffer_backends`, `launch_inference_node`,
`inference_params_file`, `device`, `use_sim_time`, `output_prefix`,
`log_level`, `configure`, `activate`. `launch_inference_node:=false` leaves
the inference node out, for one started elsewhere with
`inference_launch.py`. `device` and `inference_params_file` go to the
inference node. With `pretrained_name_or_path` empty, the inference node gets
the value from the runner's params files.

| Name | Kind | Type |
|---|---|---|
| `run_policy` | action server | `rosetta_interfaces/action/RunPolicy` |
| `~/start_policy` | service | `rosetta_interfaces/srv/StartPolicy` |
| `~/cancel_policy` | service | `std_srvs/srv/Trigger` |
| `~/status` | publisher | `rosetta_interfaces/msg/RunPolicyStatus`, reliable, depth 10 |
| `~/result` | publisher | `rosetta_interfaces/msg/RunPolicyResult`, reliable, transient-local, depth 1 |
| `~/query` | subscription | `rosetta_interfaces/msg/PolicyQuery`, reliable, depth 10. A question for the model, during a run |
| `~/answer` | publisher | `rosetta_interfaces/msg/PolicyAnswer`, reliable, depth 10 |
| action topics | publishers | The contract's `actions` topics, or its `rewards` topics when the runner's output is rewards (`classifier`) |
| observation topics | subscriptions | The contract's `observations` topics |
| task topics | subscriptions | The contract's `tasks` channels. The newest string on one is the task each request carries, in place of the goal's (see [Tasks](contract.md#tasks)). |
| `<inference_node>/request` | publisher | `rosetta_interfaces/msg/InferenceRequest`, reliable, depth 1. Chunk runner only |
| `<inference_node>/reply` | subscription | `rosetta_interfaces/msg/InferenceReply`, reliable, depth 10. Chunk runner only |

With the default namespace these are `/run_policy`, `/policy_runner/...` and
`/inference/request` and `/inference/reply`.
Under `rosetta_ros_hil`'s `hil_launch.py` the runner is in namespace
`robot_policy`, so the action is `/robot_policy/run_policy`.

`output_prefix` publishes every contract action and reward topic under a
prefix: with `so_101.yaml`, `output_prefix:=/policy` publishes
`/leader_arm/joint_states` as `/policy/leader_arm/joint_states`. The launch
file reads the topics from `contract_path`, so a prefix needs a contract file.
[Route commands through a mux](../how-to/route-commands.md) covers the uses.

Two watchdogs run on the node clock, each checking every two frame periods.
While the node is active, the action watchdog publishes each action channel's
`safety` command (`zeros`, `hold`, or nothing for `none`) when no action has
been published for two frame periods. It disarms after firing until the next
action. A contract whose actions are all `safety: none` has no action
watchdog. While a run is on, the observation watchdog ends it with `error`
when an observation stream has gone `observation_timeout_s` without a
message, counted from the run start or the stream's last message, whichever
is later, and names the stream in `message`:
`Observation observation.images.top (/top/image_raw) has had no new data for
5.1 s; observation_timeout_s is 5 s`. A stream under `hold` keeps serving its
last value and looks current to the policy, so this is the only thing that
notices a dead sensor. Latched streams are exempt. A stream published only
when its value changes looks dead to it: raise `observation_timeout_s` past
the longest quiet spell, or set it to 0. Once the runner stops publishing,
the action watchdog secures the robot.

The run ends with `termination_reason`:

- `completed` when the runner's run ends on its own without error.
- `timeout`, `canceled` or `node_deactivated` when the node stopped it for
  that reason.
- `error` when the runner raised or reported a failure, or the observation
  watchdog ended the run, with the detail in `message`.

### Contract from the checkpoint

With an empty `contract_path`, configure uses the `rosetta_contract.yaml` in
the `pretrained_name_or_path` directory and logs `Using the contract found in
the checkpoint: <path>`. `rosetta-lerobot-train` writes that file into each
checkpoint, and a copy placed by hand works the same. Only that directory is
looked in: a Hub repo ID is never fetched, and no dataset is looked up. A
directory without the file fails configure with `contract_path parameter
required: no rosetta_contract.yaml in pretrained_name_or_path='<value>'`,
before any runner is loaded. A non-empty `contract_path` must give the policy
the same frames as the checkpoint's contract when the checkpoint has one: the
same fps, and for each observation and action stream the same key, dtype,
shape and `apply`. Channels, select names and alignment may differ, so a
policy runs on another robot or controller. Otherwise each run ends before
anything moves, with `The model was trained on a contract that gives it other
frames than this one`.

### Chunk runner parameters

The `chunk` runner declares these at configure, so `ros2 param list` shows
them only on a configured node. A value from the launch layers takes effect
when the runner declares the parameter. The `chunk.*` parameters are the
action queue's. The reply timeout is the node's `inference_timeout_s`.
`params/policy_runner.yaml` holds only the node's own parameters. These are
set in the file passed as `params_file`.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `inference_node` | string | `inference` | The inference node to ask for actions. A relative name resolves in this node's namespace. Read-only. |
| `chunk.refill_seconds` | double | `0.5` | Seconds. The next chunk is requested when this many seconds of actions are left, and never later than the slowest of the last ten request round trips before the queue runs out. Read at each run start. |
| `chunk.starvation_grace_s` | double | `1.0` | Seconds. When the queue runs out, the runner publishes each action channel's `safety` command and waits this long for a new chunk before the run ends with `error`. Read at each run start. |

The runner refuses a contract at configure when it has more than one action
key: a chunk is one action vector per step.

A chunk's first row is the action for the tick after its observation. A
delivered chunk drops the rows that already played since its observation
was taken and replaces the rest of the queue. A chunk that is entirely in
the past is ignored and the old plan keeps playing. Observations go to the inference node under the
contract's keys, the feature names `rosetta_port` wrote and the checkpoint
trained on. Images go as HWC uint8 RGB, numeric keys as float32 vectors, and
string keys are left out. The model checks the names and shapes against the
checkpoint.

A run ends with `termination_reason: error` and one of these messages:

- `No capabilities on <inference_node>/capabilities within <timeout> s: is
  the model loaded?` when no inference node has published its capabilities
  within `inference_timeout_s` of the run's start: none runs, or it is still
  loading the model.
- `No inference node is listening on <inference_node>/request` when the
  inference node published its capabilities earlier but no longer subscribes
  to requests, for example because it was stopped.
- `No reply from <inference_node> within <timeout> s` when the node is there
  and does not reply within `inference_timeout_s`.
- `Inference failed: <error>` when the inference node reports an error, such
  as `ValueError: RGB feature shape differs from checkpoint:
  observation.images.top.` from an ACT checkpoint sent an image of another
  size than the one it was trained on.
- `The model's actions are (<steps>, <width>), but the contract's <key> has
  <n> components: <names>` when the checkpoint's action width differs from
  the contract's.
- `Out of actions for more than <grace> s` when the queue stays empty past
  `chunk.starvation_grace_s`, or `Out of actions` the moment it
  runs dry when the grace is 0. An inference node that stops during a run
  ends it with this message, because the default grace (1 s) runs out before
  the default `inference_timeout_s` (5 s).
- `The model's chunk must be (steps, action_dim) with finite values and 0 <
  execution_steps <= steps; got shape <shape> and execution_steps <n>`.

### Classifier runner

The `classifier` runner publishes the contract's `rewards` section instead of
its `actions`: each tick sends the current observation to the inference node
and publishes the one reward it gets back. There is no queue, so a slow model
stalls the tick, bounded by `inference_timeout_s`. It declares
`inference_node` and nothing else. It refuses a contract with more than one
reward key at configure, and a run ends with `error` on the link messages
above, on `Inference failed: <error>`, on an action width that differs from
the reward's, or on `The model answered with a chunk of <n> steps; a
classifier answers one reward per observation` when the model is not a
classifier.

## inference_node

Runs a trained model for a policy runner, one request at a time. Node name
`inference`. Launch file `inference_launch.py`, which `policy_runner_launch.py`
includes. The node has no contract and no robot topics.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `framework` | string | `lerobot` | Policy model, by its name in the `rosetta.policy_models` entry-point group. Read-only. |
| `pretrained_name_or_path` | string | `""` | Checkpoint, a local path or a Hugging Face Hub repo ID. Loaded at configure. Read-only. |
| `use_sim_time` | bool | `false` | Use the `/clock` time. |

Launch arguments: `inference_params_file`, `pretrained_name_or_path`,
`device`, `use_sim_time`, `log_level`, `configure`, `activate`. `device` sets
`model.device`, which a model reads only if it declares it, as `lerobot`
does.

| Name | Kind | Type |
|---|---|---|
| `~/request` | subscription | `rosetta_interfaces/msg/InferenceRequest`, reliable, depth 1 |
| `~/reply` | publisher | `rosetta_interfaces/msg/InferenceReply`, reliable, depth 10 |
| `~/capabilities` | publisher | `rosetta_interfaces/msg/InferenceCapabilities`, reliable, transient-local, depth 1 |

With the default namespace these are `/inference/request`,
`/inference/reply` and `/inference/capabilities`.

At configure the node latches the model's capabilities on `~/capabilities`,
with the contract the checkpoint was trained on when the model reports one
(`lerobot` reads the `rosetta_contract.yaml` in the checkpoint directory, or
in a Hub checkpoint's snapshot). The node reads no contract itself. At the start
of each run the policy runner reads them, logs `Running <description>`, and
ends the run with an error before anything moves when the model asks for more
than one observation frame, or
was trained on a contract that gives other frames than the runner's (the fps,
or a stream's key, dtype, shape or `apply`). With no capabilities within
`inference_timeout_s`, the run ends naming the topic.

Configure loads the model and warms it up. The node predicts on its own
thread, one request at a time. A request that arrives while the model is busy
replaces any request still waiting, and the one it replaces is answered at
once with the error `superseded by request <id> before the model took it`. A
request from a new session (one run of a runner) resets the model first, so
an inference node serves one runner at a time. Two runners sharing one reset
the model on alternate requests and replace each other's waiting requests. A
request that arrives while the node is not active, or whose prediction
finishes after the node was deactivated, is answered with the error `the
inference node is <state>, not active`, so the run ends at once rather than
at its reply timeout. A request that fails gets a reply carrying the error,
and the node keeps serving. A failure outside the model, such as a reply that
can't be published, is logged, and the node keeps serving. Cleanup and shutdown wait for
a request being predicted before releasing the model.

### LeRobot model parameters

The `lerobot` model declares these at configure, under LeRobot's names.
`params/inference.yaml` holds only the node's own parameters. These are set
in the file passed as `inference_params_file`.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `model.device` | string | `cuda` | Torch device, such as `cuda`, `cuda:1`, `mps`, `xpu`, `cpu`. A backend this machine lacks falls back to `cpu` with a warning, and a name LeRobot does not know is passed through. Read-only. |
| `model.revision` | string | `""` | Hub revision of the checkpoint. Empty uses the default branch. Read-only. |
| `model.tf32` | bool | `true` | Allow TF32 matrix multiplies and convolutions on Ampere and newer GPUs. Read-only. |
| `execution.n_action_steps` | int | `0` | Actions of each predicted chunk to play. 0 uses the checkpoint's own `n_action_steps`, and a value above its `chunk_size` fails configure. Chunk mode only: set with `execution.rtc_mode`, it fails configure. Read-only. |
| `execution.rtc_mode` | string | `""` | Predict each chunk with LeRobot's real-time chunking, continuing the plan the request carries. `guided` works with any policy whose `supports_rtc()` is true. `trained` needs a checkpoint trained with `rtc_training_max_delay` above 0, and the delay is capped at it. A checkpoint that can do neither fails configure with `Unsupported execution mode; policy declares (<ExecutionMode.CHUNK: 'chunk'>,).` Each chunk is the whole prediction horizon. Empty predicts plain chunks. Read-only. |
| `execution.rtc_horizon` | int | `10` | Queued actions each RTC chunk continues, LeRobot's `rtc.execution_horizon`. Read-only. |
| `model.language` | bool | `false` | Ask the checkpoint for the text it predicts beside its actions, returned on each reply by style. A checkpoint with no text head fails configure with `Language is enabled but this policy has no text capability.` Read-only. |

The model loads and warms up on the inputs in the checkpoint's `config.json`:
one feature per `input_features` entry, an image as HWC uint8 RGB at the size
it was trained on. The first request whose features differ, by name or
shape, rebuilds LeRobot's runner around the loaded policy to serve them,
which keeps the weights. Each request key is served under the name the
checkpoint was trained to read it by: the rename map that
`lerobot-train --rename_map` saves in the checkpoint's
`policy_preprocessor.json`. LeRobot 0.7 clears that map when it serves a
checkpoint and leaves renaming to the client. A key the checkpoint does not
take is left out. The node logs what it now serves, such as `Serving
observation.state (6,), observation.images.wrist as
observation.images.camera1 (480, 480, 3); not served: observation.images.side`.
Whether an input may be missing, and whether an image may
be another size, is the policy's rule: SmolVLA takes a subset of its cameras
at any size, and ACT takes every input at its trained size. A request the
policy can't take is refused with LeRobot's reason, which names the feature,
and the run ends before anything moves. The
model also takes features in device memory. LeRobot's Python log records go
to the node's logger, so they reach `/rosout` and the launch log.

### Reward classifier checkpoints

A checkpoint whose `config.json` has `type: reward_classifier` answers each
request with one reward instead of a chunk. Its images are scaled to 0 to 1,
resized to the size it was trained on, and thresholded at 0.5. Each image is
read under the name its `config.json` gives it. `lerobot-train` saves no
rename map with a reward classifier, so a classifier trained with
`--rename_map` takes only contract keys that carry the renamed names.

## Nodes inside the LeRobot plugins

The LeRobot `Robot` and `Teleoperator` plugins start their own lifecycle
nodes when a LeRobot tool connects them:

| Plugin | Node name |
|---|---|
| `lerobot_robot_rosetta` (`--robot.type=rosetta`) | `rosetta_<id>`. The id defaults to the contract's `robot_type`. |
| `lerobot_teleoperator_rosetta` (`--teleop.type=rosetta_teleop`) | `rosetta_teleop_<id>`. The id defaults to `<robot_type>_teleop`. |

The robot plugin's node subscribes to the observation topics and publishes the
action topics. The teleop plugin's node subscribes to the `teleop` input and
events topics and publishes the feedback topics. Neither node has Rosetta
services or actions, only the standard lifecycle, parameter and logger
services.
