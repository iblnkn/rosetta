# Python API

The modules and names other packages may import from `rosetta` (core) and
`rosetta_ros` (the ROS 2 robot interface). Each public module lists its names
in `__all__`. Every other module is internal and can change without notice.
`test/test_public_api.py` in each of the two packages pins the exact names.

## Core modules

Core imports no robot middleware, so every module here imports without ROS.

| Module | Names | Use |
|---|---|---|
| `rosetta.contract.schema` | `load_contract`, `parse_contract`, `Contract`, `FrameEntry`, `Source`, `Channel`, `Align`, `Task`, `Teleop`, `TeleopEventMap`, `TeleopInputSource`, `TeleopFeedbackSource`, `ResamplePolicy`, `SafetyBehavior`, `FieldKind`, `FRAME_SECTIONS`, `TELEOP_INPUT_KEY`, `TELEOP_FEEDBACK_KEY`, `owning_key` | Load and validate a contract. `load_contract(path)` raises `FileNotFoundError` or `ContractValidationError`. `parse_contract(text, source=...)` validates YAML text. The dataclasses mirror the contract YAML. |
| `rosetta.contract.specs` | `StreamSpec`, `ObservationStreamSpec`, `ActionStreamSpec`, `iter_specs`, `iter_policy_specs`, `iter_observation_specs`, `iter_action_specs`, `iter_reward_as_action_specs`, `iter_teleop_input_specs`, `iter_teleop_feedback_specs` | Runtime stream specs resolved from a `Contract`. `iter_specs` yields every recorded stream. `iter_policy_specs` yields observations, then actions. |
| `rosetta.errors` | `ContractValidationError` | Raised for any invalid contract. |
| `rosetta.plugins` | `load_entry_point_plugins`, `resolve_entry_point`, `instantiate_entry_point`, `protocol_problems` | Entry-point loading shared by every registry. `instantiate_entry_point` resolves one class by name, constructs it with no arguments and checks it against a protocol, naming each missing or non-callable member. |
| `rosetta.contract.sidecar` | `CONTRACT_SIDECAR_FILENAME`, `scan_inline_codec_paths` | The contract file stored with a dataset, `rosetta_contract.yaml`. `scan_inline_codec_paths` lists the inline codec paths a contract file names, without importing them. |
| `rosetta.operators` | `Operator`, `OperatorContext`, `Invertibility`, `register_operator`, `OPERATOR_ENTRY_POINT_GROUP` | Operator plugins for `apply`. |
| `rosetta.codecs` | `register_decoder`, `register_encoder`, `load_codec_plugins`, `DecoderFn`, `EncoderFn`, `SUPPORTED_NUMERIC_DTYPES`, `CODEC_ENTRY_POINT_GROUP` | The codec registry, keyed by message type, and codec plugins. |
| `rosetta.frames.codecs` | `decode_value`, `encode_value`, `host_only_reason`, `NonFiniteActionError` | The message to array boundary. `encode_value` raises `NonFiniteActionError` for a NaN or Inf action value. |
| `rosetta.frames.layout` | `FrameLayout`, `KeyLayout`, `SpecSlice` | The positional layout of stream specs within frame keys. `FrameLayout.assemble` builds a frame from per-spec values and zero-fills missing ones, or with `fill_missing=False` leaves out every key with a missing value. `FrameLayout.split` cuts an action frame into per-spec `float64` vectors. `FrameLayout.features` gives each key's dtype, shape and names, in the shape of LeRobot's dataset features. |
| `rosetta.contract.naming` | `IMAGE_KEY_PREFIX` | `IMAGE_KEY_PREFIX` is `observation.images.`, the one spelling the contract reads a meaning from. |
| `rosetta.frames.recording` | `EpisodePlan`, `warmed_up`, `TickGrid`, `first_tick_at_or_after`, `episode_frame`, `TaskSource`, `recording_task`, `TASK_KEY` | The rules that turn a recording into frames, for every frame source: which streams a contract records and which gate warmup (`EpisodePlan`, with `absent` for a stream that wasn't recorded), the warmup gate, the exact tick grid, the frame with its markers and task, and the task fallback. `recording_task(metadata)` reads a recording's task from its metadata, under `TASK_KEY` (`rosetta.task`). |
| `rosetta.frames.ingest` | `StreamIngest`, `TimestampExtractor` | Timeline, decode and push for one message, with warn-once drops; the robot interface injects its timestamp extractor. `decode` alone for sources that only decode. |
| `rosetta.frames.safety` | `safety_command` | What an action stream publishes when the policy goes quiet, by its channel's `safety`: nothing, zeros, or the last command. |
| `rosetta.frames.resample` | `StreamBuffer`, `step_ns`, `tick_ns`, `num_ticks` | Fixed-rate resampling of asynchronous messages, shared by live bridges and offline replay. `StreamBuffer` holds one stream's messages and answers what value it has at a tick. `step_ns(fps)` is the frame period, `tick_ns(start_ns, index, fps)` the time of tick `index`, and `num_ticks(duration_ns, fps)` the number of ticks in a span. |
| `rosetta.frames.protocols` | `FrameIO`, `Connection`, `RobotClock` | The live robot as a policy runner sees it. |
| `rosetta.data.protocols` | `DatasetWriter` | The dataset writer protocol. |
| `rosetta.data.readers` | `FrameReader`, `StreamingFrameReader`, `ReaderInfo`, `Windows` | The frame reader protocols and the values they exchange. |
| `rosetta.data.registry` | `load_dataset_writer`, `available_dataset_writers`, `load_frame_reader`, `frame_reader_class`, `available_frame_readers`, `DATASET_WRITER_GROUP`, `FRAME_READER_GROUP` | Writers and readers by name. `load_frame_reader(name, **options)` passes the options to the reader's constructor. `frame_reader_class(name)` returns the class without building it. |
| `rosetta.data.stats` | `frame_stats`, `sufficient_statistics`, `merge_stats`, `value_stats`, `histogram_stats`, `quantile_name`, `QUANTILES`, `LEVELS`, `DEPTH_LEVELS`, `image_levels`, `image_histogram` | Exact normalization stats over contract frames: `count`, `mean`, `std`, `min`, `max` and the quantiles `q01` to `q99`, per element for numeric keys and per channel for images, over 0 to 255 for `video` images and the key's `range` for `depth` images. `merge_stats` combines several `sufficient_statistics` results, one per episode, into the same exact stats. |
| `rosetta.policies` | `PolicyRunner`, `RunnerHost`, `RunnerFeedback`, `RunnerResult`, `load_policy_runner`, `available_policy_runners`, `POLICY_RUNNER_GROUP` | The policy runner protocol, its value types, and the registry that loads a runner by name. |
| `rosetta.contract.robot_interface` | `ContractInterface`, `load_interface`, `available_robot_interfaces`, `discover_codecs`, `ROBOT_INTERFACE_GROUP` | What contract loading asks of a robot interface, and finding one by name. `discover_codecs` fills the codec registry from every installed interface, then from codec plugins. |
| `rosetta.robots.protocols` | `RobotInterface`, `load_robot_interface` | The live robot interface protocol, `ContractInterface` plus `connect`, and the interface a contract names, checked to implement it. Discovery is in `rosetta.contract.robot_interface`. |

The registries load plugins from the entry-point groups listed in
[Packages](packages.md#entry-point-groups).

## Protocols

`FrameIO`, from `rosetta.frames.protocols`:

| Member | Kind | Behavior |
|---|---|---|
| `sample_frame(*, fill_missing=True)` | method | Returns the current observation frame, `{contract_key: np.ndarray \| str}`. A stream with no data zero-fills. With `fill_missing=False` its key is left out. |
| `warmed_up` | property | `True` once every observation stream has delivered at least one value. |
| `publish_frame(action_frame)` | method | Publishes one action frame, `{contract_key: np.ndarray}`, and returns it. |
| `send_safety_action()` | method | Publishes the contract's safety action. |
| `reset_state()` | method | Clears per-episode state such as buffers and warmup. |
| `clock` | property | The `RobotClock` the robot runs on. |

`Connection`, from `rosetta.frames.protocols`, is a `FrameIO` that a
framework opened with `RobotInterface.connect` and closes itself:

| Member | Kind | Behavior |
|---|---|---|
| `events()` | method | Returns the latest value of each event in the event map the connection was opened with, keyed by contract event name. Empty without an event map or before the first event message. |
| `close()` | method | Stops sampling and publishing and releases the middleware. Closing twice does nothing. |

`RobotClock`, from `rosetta.frames.protocols`:

| Member | Kind | Behavior |
|---|---|---|
| `simulated` | property | `True` when the robot runs on a simulator's clock rather than wall time. |
| `now_ns()` | method | Returns the current time on this clock, in nanoseconds. |

`DatasetWriter`, from `rosetta.data.protocols`. A writer is opened once, receives
one run of `add_frame` calls per episode, and is finalized once.

| Member | Behavior |
|---|---|
| `open(*, contract, repo_id, root=None, contract_path=None, embed_contract=True, **opts)` | Translates the contract into the framework's schema and opens the output. With `embed_contract` true and a `contract_path`, copies the contract into the output. |
| `add_frame(frame)` | Appends one frame. Besides the contract keys, a frame holds `is_first`, `is_last` and `is_terminal` as `(1,)` bool arrays and `task` as a string. |
| `save_episode()` | Flushes the buffered episode. |
| `discard_episode()` | Drops a partly buffered episode. Safe to call with nothing buffered. |
| `finalize()` | Writes top-level metadata and closes the dataset. Not called when every episode fails. |

`FrameReader`, from `rosetta.data.readers`. A trainer calls `prepare` once in its
main process, then `read` may run in DataLoader worker processes. A reader
serves samples by index, as a ported dataset does, and the trainer's sampler
picks the order:

| Member | Behavior |
|---|---|
| `features()` | Returns `FrameLayout.features()` of the policy streams, unwindowed. Available before `prepare`. |
| `prepare(windows)` | Does the one-time work for `windows`: indexing, counting, stats. `windows` maps a frame key to tick offsets, such as `{"action": range(50)}`. |
| `info()` | Returns a `ReaderInfo`: `fps`, `robot_type`, `episode_lengths` (sample starts per episode), `episode_tasks` (each episode's first task), `tasks` and `pads`, plus `num_episodes` and `num_frames` derived from `episode_lengths`. With `pads` false the reader trims windows at episode edges instead of padding them, and `episode_lengths` count the sample starts left. |
| `stats()` | Returns exact stats per key, as `rosetta.data.stats.frame_stats` gives them. |
| `read(indices)` | Returns the samples at `indices`, in that order. Indices run from 0 to `num_frames - 1`, episode by episode. A trainer reads a batch in one call. |

Each sample holds the policy stream keys, a `[len(offsets), ...]` stack and
`<key>_is_pad` for each windowed key, `task`, `task_index`,
`episode_index`, `frame_index`, `index` and `timestamp`. `frame_index`
counts ticks from the episode's first frame after warmup, as `rosetta_port`
numbers a ported dataset's frames. `index` is the sample's own index, and
`timestamp` is `frame_index / fps`.

`StreamingFrameReader`, from `rosetta.data.readers`, is a `FrameReader` that also
streams its samples in an order of its own, for a recording format that reads
faster that way:

| Member | Behavior |
|---|---|
| `stream(*, seed, epoch, worker)` | Yields every sample once, in an order set by `seed` and `epoch`. `worker` is `(index, count)`. The shares of one epoch partition the samples. |

`PolicyRunner`, from `rosetta.policies`:

| Member | Behavior |
|---|---|
| `find_contract(pretrained, *, warn)` | Returns the path of the contract the checkpoint `pretrained` was trained with, or `None`. Called at configure, before `setup`, only when the node has no `contract_path`. Reports each missing link through `warn` instead of raising. |
| `setup(host, contract)` | Declares and reads settings on `host`. Called at configure, and again after a cleanup and configure. |
| `run(frames, *, task, stop_event)` | Blocks until `stop_event` is set or the policy finishes. Returns a `RunnerResult`. |
| `feedback()` | Returns a `RunnerFeedback`. Called from another thread while `run` blocks. |
| `request_stop()` | Wakes a `run` blocked in I/O. Called from another thread, alongside setting `stop_event`, and also when no run is active. |
| `teardown()` | Releases framework resources. |

`RunnerResult(success, message="")` is a frozen dataclass. `success` is
`True` for a run that ended because it was asked to stop or because it
finished. `policy_runner_node` reports `success=False` as
`termination_reason: error` with `message`.

`RunnerFeedback(queue_depth=0, published_actions=0)` is a frozen dataclass.
Both counters must stay non-negative. `policy_runner_node` carries them as
`uint32`.

`RunnerHost`:

| Member | Behavior |
|---|---|
| `declare(name, default, description="", read_only=False)` | Declares a setting, or does nothing when `name` already exists. |
| `get(name)` | The setting's current value. |
| `logger` | Property. A logger with `debug`, `info`, `warning` and `error`. |

`RobotInterface`, from `rosetta.robots.protocols`:

| Member | Behavior |
|---|---|
| `register_codecs()` | Imports the interface's built-in codecs. Called once per process for every installed interface, before `rosetta.codecs` plugins load. |
| `provided_timelines(msg_type)` | Returns the `frozenset` of timeline names a channel of `msg_type` provides. Raises `ValueError` for an unknown type. |
| `validate_qos(qos)` | Raises `ValueError` when a channel's `qos` mapping does not parse. |
| `connect(*, observations, actions, fps, name, events=None, use_sim_time=False)` | Opens a live robot that samples `observations` and publishes `actions` at `fps`, and returns it as a `Connection`. `events` is a contract's teleop event map. `name` identifies the connection to the middleware. With `use_sim_time` the connection runs on the simulator's clock. Contract loading never calls it. |

The loaders instantiate each plugin class with no arguments and check it
against its protocol. An unknown name raises `ValueError` listing the
installed names. A class missing a protocol method raises `TypeError` naming
the missing methods.

## ROS 2 modules

The node toolkit that `rosetta_ros_hil` builds on, and the live connection behind `Ros2Interface.connect`.

| Module | Names | Use | Imports ROS |
|---|---|---|---|
| `rosetta_ros.rosetta_lifecycle_node` | `RosettaLifecycleNode`, `BridgeLifecycleNode` | Base classes for lifecycle nodes. See [Lifecycle nodes](#lifecycle-nodes). | yes |
| `rosetta_ros.goals` | `TERMINATION_STOPPED`, `TERMINATION_TIMEOUT`, `TERMINATION_COMPLETED`, `TERMINATION_CANCELED`, `TERMINATION_NODE_DEACTIVATED`, `TERMINATION_ERROR`, `finish_goal`, `copy_fields`, `STATUS_QOS`, `RESULT_QOS`, `send_goal`, `cancel_goal` | The termination reasons, taken from the `.action` files. `finish_goal(goal_handle, result)` ends a goal `CANCELED` when a cancel was requested, `ABORTED` for `error`, `node_deactivated` or `canceled`, and `SUCCEEDED` otherwise. `STATUS_QOS` is reliable, depth 10. `RESULT_QOS` is reliable, transient local, depth 1. `send_goal` and `cancel_goal` send and cancel goals on other action servers from inside a node's own work. `send_goal` blocks until the goal is accepted. `cancel_goal` sends the cancel and, with `wait_result=True`, blocks until the goal's result arrives. Call them from a work thread, never from a callback: the node's executor completes the futures they wait on. | yes |
| `rosetta_ros.lifecycle` | `spin_lifecycle_node`, `wait_until`, `positive_rate_descriptor`, `require_transition_success`, `lifecycle_state_label` | `spin_lifecycle_node(factory)` runs a node on rclpy's single-threaded `EventsExecutor` and drives the shutdown transition on Ctrl+C. No callback may block: long work runs on its own thread, through `create_work_action_server` or `handle_start_service`. `positive_rate_descriptor` limits a rate parameter to 0.1 to 1000.0. | yes |
| `rosetta_ros.topic_bridge` | `TopicBridge`, `RosClock` | The ROS 2 `FrameIO`: subscriptions, lifecycle publishers and the action watchdog, created on a host lifecycle node by `setup(node)`. `RosClock` is its `clock`, simulated when the node has `use_sim_time`. | yes |
| `rosetta_ros.live` | `RosConnection`, `read_events` | The `Connection` that `Ros2Interface.connect` opens: a `BridgeLifecycleNode` on an `EmbeddedNode`, configured and activated, plus a subscription to the event map's channel. `use_sim_time` runs the node on `/clock`. `read_events` resolves an event map's selectors on one message, and a selector that fails keeps the event's last value. | yes |
| `rosetta_ros.embedded_node` | `EmbeddedNode` | Runs a node on a private rclpy context with its own executor thread, for processes Rosetta does not own. | yes |
| `rosetta_ros.runner_host` | `RosParameterHost` | A `RunnerHost` whose settings are parameters of a node. | yes |
| `rosetta_ros.topics` | `qos_profile_from_dict`, `prefixed_topic` | `qos_profile_from_dict` parses a contract `qos` mapping. `prefixed_topic(prefix, topic)` moves a topic under a prefix: `("/hil/policy", "/cmd_vel")` gives `/hil/policy/cmd_vel`. | yes |
| `rosetta_ros.launch_utils` | `typed_config`, `yaml_params`, `autostart_handlers`, `contract_output_remaps` | Helpers for launch files. `yaml_params(path, node_name)` reads one node's parameters from a params file, merging the `/**`, `/**/<node>`, `<node>` and `/<namespace>/<node>` sections in that order. It raises `ValueError` when the file has sections and none applies to the node. `contract_output_remaps(contract_path, prefix)` remaps every action and reward topic under `prefix`, and raises `ValueError` for a prefix with an empty `contract_path`. | yes |
| `rosetta_ros.offline.rrd_layout` | `Rosbag2RrdLayout`, `MessageView` | The `ros2` recording layout `rerun_rosetta` loads for rosbag2_storage_rrd bags. A channel's messages sit in the reflected column `<topic>:<pkg.msg.Type>:message`, and receive times on the `recv_timestamp` timeline. A topic recorded only in the raw form raises `ValueError`. `MessageView` serves a reflected message to the decoders as read-only attributes. | no |
| `rosetta_ros.field_access` | `dot_get`, `dot_set`, `resolve_indexed` | Read and write message fields by dotted path. | no |

## Dataset and policy packages

These are the names each module exports. No test pins them.

| Module | Names |
|---|---|
| `lerobot_dataset_rosetta.dataset_writer` | `LeRobotDatasetWriter`, `build_lerobot_features` |
| `lerobot_dataset_rosetta.view` | `LeRobotView`, `LeRobotStreamView`, `policy_windows`, `split_episodes` |
| `lerobot_dataset_rosetta.sidecar` | `LEROBOT_CONTRACT_SIDECAR_PATH`, `READER_DATASET_NAMESPACE`, `find_contract_for_pretrained`, `resolve_repo_file` |
| `lerobot_dataset_rosetta.train` | `main`, `split_rosetta_args` |
| `lerobot_rosetta.policy_runner` | `LeRobotPolicyRunner` |
| `lerobot_robot_rosetta` | `Rosetta`, `RosettaConfig` |
| `lerobot_teleoperator_rosetta` | `RosettaTeleop`, `RosettaTeleopConfig` |
| `rerun_rosetta` | `RerunReader`, `contract_dataset`, `ContractFrames`, `compile_contract`, `CompiledQuery`, `RecordingLayout`, `load_layout`, `write_stats_layer`, `load_stats`, `stats_layer_name` |

## Lifecycle nodes

Base classes for lifecycle nodes, from `rosetta_ros.rosetta_lifecycle_node`.

### RosettaLifecycleNode

`RosettaLifecycleNode` is the base class of `episode_recorder_node`,
`policy_runner_node` and `hil_episode_manager_node`. It owns the lifecycle
transitions and a single work slot, so a node built on it runs one piece of
work at a time and stops it on deactivate.

| Member | Kind | Behavior |
|---|---|---|
| `setup()` | override | Creates resources on configure. Raising fails the transition, and the base logs the traceback and tears down. |
| `teardown()` | override | Destroys what `setup()` created. Runs on cleanup, shutdown and error, so it must tolerate partial state. |
| `unblock_stop()` | optional override | Wakes work blocked in I/O after a stop. Must be safe with no work active. |
| `send_safety_action()` | optional override | Secures hardware after work stops. |
| `create_work_action_server(action_type, name, execute)` | method | Serves the action. Each goal runs `execute(goal_handle)` on its own thread, so the executor keeps handling messages and cancels while it runs. |
| `on_goal`, `on_cancel` | action callbacks | Wired by `create_work_action_server`. `on_goal` claims the work slot or rejects the goal. `on_cancel` stops work only when the cancel names the running goal. |
| `goal_work(goal_handle)` | context manager | Yields the stop event and releases the work slot on every exit. `goal_handle` is `None` for service-started work. |
| `signal_stop(reason, detail="")` | method | Stops the current work and records why. The first reason wins. |
| `stop_reason`, `stop_detail` | properties | The recorded reason, or `None`, and its detail text. |
| `handle_start_service(response, target, args, *, what)` | method | Claims the slot and runs `target` on a thread, for a plain start service. |
| `handle_cancel_service(response, cancel_client, *, what)` | method | Cancels the current work for a `Trigger` service. Reports `success: false` when nothing runs. |
| `cancel_current_work(cancel_client)` | method | Forwards a cancel to the node's own action server, so the goal ends `CANCELED`. Service-started work, which has no goal, is stopped with reason `canceled`. |
| `try_claim_work()` | method | Claims the work slot. Returns `None`, or the rejection reason. |
| `publish_output(publisher, msg)` | method | Publishes status or result from a work thread, and logs instead of raising when the node is already torn down. |
| `busy`, `is_active`, `is_configured` | properties | Work in progress, and the lifecycle state. |
| `STOP_WORK_TIMEOUT_SEC` | class attribute | Seconds deactivate waits for work to stop before sending the safety action anyway. `5.0`. |

Subclasses never override `on_configure`, `on_deactivate` or the other
lifecycle callbacks. Deactivate closes the work slot, stops the current work
with reason `node_deactivated`, waits up to `STOP_WORK_TIMEOUT_SEC`, then
calls `send_safety_action()`. Cleanup is refused while work is in progress.

### BridgeLifecycleNode

`BridgeLifecycleNode(node_name, observation_specs, action_specs, fps)` adds a
`TopicBridge` as `self.bridge`, set up and torn down with the node, and sends
the bridge's safety action. `RosConnection` uses it.

### Example

This node serves the `RunPolicy` action as `wait`. Each goal waits until it is
canceled or `max_duration_s` passes.

```python
from rosetta_ros.goals import TERMINATION_COMPLETED, finish_goal
from rosetta_ros.lifecycle import spin_lifecycle_node
from rosetta_ros.rosetta_lifecycle_node import RosettaLifecycleNode
from rosetta_interfaces.action import RunPolicy


class WaitNode(RosettaLifecycleNode):
    """Runs one goal at a time, until canceled or for max_duration_s."""

    def __init__(self, **kwargs):
        super().__init__("wait_node", **kwargs)
        self._server = None

    def setup(self):
        self._server = self.create_work_action_server(RunPolicy, "wait", self.execute)

    def teardown(self):
        if self._server is not None:
            self._server.destroy()
            self._server = None

    def execute(self, goal_handle):
        result = RunPolicy.Result()
        with self.goal_work(goal_handle) as stop_event:
            stopped = stop_event.wait(goal_handle.request.max_duration_s or None)
            result.termination_reason = self.stop_reason if stopped else TERMINATION_COMPLETED
            finish_goal(goal_handle, result)
        return result


def main():
    return spin_lifecycle_node(WaitNode)


if __name__ == "__main__":
    main()
```

After `ros2 lifecycle set /wait_node configure` and `activate`, a goal with
`max_duration_s: 1.0` ends `SUCCEEDED` with `termination_reason: completed`,
and a canceled goal ends `CANCELED` with `termination_reason: canceled`.
`execute` runs on its own thread, so the node handles the cancel while it waits.
