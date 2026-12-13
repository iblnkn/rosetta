# Interfaces

The `rosetta_interfaces` package holds every Rosetta ROS 2 interface: three
actions, four services and eleven messages. The nodes also use
`std_srvs/srv/Trigger`, `std_srvs/srv/SetBool` and `std_msgs/msg/Int8`. Which
node serves what is on [Nodes](nodes.md). The `ManageHILEpisode` family belongs to
the human-in-the-loop manager in
[`rosetta_ros_hil`](https://github.com/iblnkn/rosetta/tree/main/robots/ros/rosetta_ros_hil),
whose README describes its behavior.

```bash
ros2 interface show rosetta_interfaces/action/RecordEpisode
```

## Ending work

Every action result reports how the work ended in `termination_reason`. The
legal values are string constants in each `.action` file. The goal's terminal
state is the coarse view: `SUCCEEDED` when the work reached a defined end,
`CANCELED` when a client canceled it, `ABORTED` when the server stopped it.
`ManageHILEpisode` also reports whether the robot did the task, in `outcome`,
independently of `termination_reason`.

A start service mirrors its action's goal and returns as soon as the work is
accepted. Work started this way has no goal, so it has no action feedback or
result. Each server therefore publishes the feedback fields on `~/status`
while work runs and the result fields on `~/result` when it ends, whatever
started the work. `~/result` is transient-local, so a subscriber that joins
later still gets the last one. Stop service-started work with the matching
cancel service, or let `default_max_duration_s` end it.

## Actions

Each action has a goal, a result and feedback. Defaults named in the goal
tables are parameters of the serving node.

### RecordEpisode

Server: `episode_recorder_node`, as `/record_episode` by default.

| Goal | Type | Meaning |
|---|---|---|
| `task` | string | Task stored in the bag. Empty uses the node's `default_task`. |
| `max_duration_s` | float64 | Seconds. Zero or less uses the node's `default_max_duration_s`. |

| Result | Type | Meaning |
|---|---|---|
| `termination_reason` | string | `stopped`, `timeout`, `canceled`, `node_deactivated`, `error` |
| `message` | string | Detail when something went wrong, then `no messages on: <topics>` when observation or action topics recorded nothing. Empty otherwise. |
| `bag_path` | string | Bag directory. Set on every path, including errors. |
| `messages_written` | uint32 | Messages written to the bag. |

| Feedback | Type | Meaning |
|---|---|---|
| `elapsed_s` | float64 | Seconds since the recording started. |
| `messages_written` | uint32 | Messages written so far. |

### RunPolicy

Server: `policy_runner_node`, as `/run_policy` by default.

| Goal | Type | Meaning |
|---|---|---|
| `task` | string | Task passed to the policy. Empty uses the node's `default_task`. |
| `max_duration_s` | float64 | Seconds. Zero or less uses the node's `default_max_duration_s`. |

| Result | Type | Meaning |
|---|---|---|
| `termination_reason` | string | `completed`, `timeout`, `canceled`, `node_deactivated`, `error` |
| `message` | string | Detail when something went wrong. Empty otherwise. |
| `published_actions` | uint32 | Actions the run published. Zero for a run that ended before the model answered. |

| Feedback | Type | Meaning |
|---|---|---|
| `published_actions` | uint32 | Actions published so far in this run. |
| `queue_depth` | uint32 | Actions waiting in the runner's queue. |
| `inference_s` | float64 | Seconds the last inference request took to answer. Zero before the first reply. |
| `language` | `diagnostic_msgs/KeyValue`[] | The text the model last predicted beside its actions, keyed by annotation style (LeRobot's `subtask`, `plan`, `memory`). Empty unless the model predicts language. |

### ManageHILEpisode

Server: `hil_episode_manager_node`, as `/manage_hil_episode` by default.

| Goal | Type | Meaning |
|---|---|---|
| `task` | string | Task for the episode. Empty uses the manager's `default_task`. |
| `max_duration_s` | float64 | Seconds. Zero or less uses the manager's `default_max_duration_s`. |
| `success_reward_threshold` | float64 | End the episode when the reward reaches this value. Zero or less disables it. |

| Result | Type | Meaning |
|---|---|---|
| `termination_reason` | string | `stopped`, `timeout`, `reward_threshold`, `canceled`, `node_deactivated`, `error` |
| `outcome` | string | `success`, `failure`, `unlabeled` |
| `message` | string | Detail when something went wrong. The recording's own `message`, when it has one, as `recorder: <message>`. Empty otherwise. |
| `bag_path` | string | Bag directory of the episode's recording. Empty when the manager does not record. |
| `final_reward` | float64 | Last reward value at episode end. |
| `messages_written` | uint32 | Messages written to the bag. |

| Feedback | Type | Meaning |
|---|---|---|
| `elapsed_s` | float64 | Seconds since the episode started. |
| `current_reward` | float64 | Latest reward value. |
| `control_source` | string | `policy` or `teleop` (`CONTROL_POLICY`, `CONTROL_TELEOP`) |
| `outcome` | string | Verdict so far, one of the result's `outcome` values. |
| `messages_written` | uint32 | Messages written so far. |

`unlabeled` means nobody claimed success or failure. It is a different answer
from a reward of `0.0`.

## Services

| Service | Request | Response |
|---|---|---|
| `StartRecording` | `task` string | `accepted` bool, `message` string |
| `StartPolicy` | `task` string | `accepted` bool, `message` string |
| `StartHILEpisode` | `task` string, `max_duration_s` float64, `success_reward_threshold` float64 | `accepted` bool, `message` string |
| `LabelEpisode` | `outcome` string, `end_episode` bool | `accepted` bool, `message` string |

The start services' request fields mean the same as the matching goal fields.
`StartRecording` and `StartPolicy` have no duration field, so work they start
always uses the node's `default_max_duration_s`. `accepted: false` comes with
the reason in `message`, such as `Rejected: already busy`.

`LabelEpisode` labels the running HIL episode. `outcome` is `success`,
`failure` or `unlabeled` (the `OUTCOME_*` constants), and `unlabeled` retracts
a label and its reward, which goes back to 0. With `end_episode` the episode
also ends, with `termination_reason: stopped`. `accepted: false` means no episode is running or
the outcome is unknown, with the reason in `message`.

## Messages

Six messages carry each action's feedback and result. Two carry inference
between a policy runner and an inference node.

### Status and result messages

| Message | Fields | Published on |
|---|---|---|
| `RecordEpisodeStatus` | `RecordEpisode` feedback | recorder `~/status` |
| `RecordEpisodeResult` | `RecordEpisode` result | recorder `~/result` |
| `RunPolicyStatus` | `RunPolicy` feedback | runner `~/status` |
| `RunPolicyResult` | `RunPolicy` result | runner `~/result` |
| `ManageHILEpisodeStatus` | `ManageHILEpisode` feedback | manager `~/status` |
| `ManageHILEpisodeResult` | `ManageHILEpisode` result | manager `~/result` |

Each message has the same field names, types and order as the action part it
mirrors, and declares the same constants: the `TERMINATION_*` values on each
result, the `OUTCOME_*` values on `ManageHILEpisodeResult` and
`ManageHILEpisodeStatus`, and the `CONTROL_*` values on `ManageHILEpisodeStatus`.
`ros2 interface show` on the message lists them.

### Questions for a policy

`policy_runner_node` takes a question for its model on `~/query` and answers
on `~/answer`. The model answers about the robot's current observation while
the robot keeps playing its actions.

`PolicyQuery`:

| Field | Type | Meaning |
|---|---|---|
| `query_id` | string | Echoed in the answer. |
| `kind` | string | The kind of question, in the model's own words: one it lists in its capabilities' `query_kinds`. LeRobot's are `vqa`, a question about the scene, and `next_subtask`, a goal whose next subtask the model names (`QUERY_VQA`, `QUERY_NEXT_SUBTASK`). The runner refuses a kind the model doesn't list. |
| `text` | string | The question, or the goal. |

`PolicyAnswer`:

| Field | Type | Meaning |
|---|---|---|
| `query_id` | string | The `query_id` of the question this answers. |
| `answer` | string | The model's answer. Empty when `error` is set. |
| `error` | string | Why there is no answer: no run in progress, a newer question took its place, the runner or the model answers no questions. Empty otherwise. |

### Inference messages

A policy runner publishes `InferenceRequest` on `<inference node>/request`,
and the inference node answers each with an `InferenceReply` on `~/reply`.
See [inference_node](nodes.md#inference_node).

`InferenceRequest`:

| Field | Type | Meaning |
|---|---|---|
| `stamp` | builtin_interfaces/Time | When the runner sent the request, on the runner's ROS clock. |
| `session_id` | string | The run the request belongs to. A new one resets the model's state. |
| `request_id` | string | Echoed in the reply. |
| `task` | string | The task the policy is conditioned on. |
| `query_kind` | string | For a question about the observation instead of a request for actions, its kind: one the model lists in `query_kinds`. Empty otherwise. |
| `query_text` | string | The question, or the goal for `next_subtask`. Empty unless `query_kind` is set. |
| `image_keys` | string[] | The contract key of each image, such as `observation.images.<camera>`. |
| `images` | `sensor_msgs/Image`[] | One per image key, HWC, with the encoding its dtype and channel count give: `mono8`, `rgb8` or `rgba8` for uint8, `32FC1` for a float32 depth map in metres. |
| `vector_keys` | string[] | The contract key of each vector, such as `observation.state`. |
| `vector_sizes` | uint32[] | Length of each vector. |
| `vector_values` | float32[] | Every vector, concatenated in `vector_keys` order. |
| `plan_reply_id` | string | The `request_id` of the reply whose actions the robot is still playing. Empty when its queue is empty, and then the fields below are 0 and empty. |
| `plan_played` | uint32 | Rows of that reply already played. |
| `plan_rows` | uint32 | Rows still queued. |
| `plan_remaining` | float32[] | Those rows, robot units, row-major, `plan_rows` by `action_dim`, as the robot will play them. |
| `plan_delay` | uint32 | Rows of them that will have played by the time the reply to this request lands, from the slowest recent round trip. |

`InferenceReply`:

| Field | Type | Meaning |
|---|---|---|
| `request_id` | string | The `request_id` of the request this answers. |
| `steps` | uint32 | Rows in `actions`. |
| `action_dim` | uint32 | Columns in `actions`. |
| `execution_steps` | uint32 | Leading rows of `actions` to play. |
| `actions` | float32[] | Robot units, row-major, `steps` by `action_dim`. |
| `language` | `diagnostic_msgs/KeyValue`[] | The text the model predicted beside its actions, keyed by annotation style in LeRobot's names: `subtask`, `plan`, `memory`. Empty unless the model predicts language. |
| `error` | string | Why the request failed. Empty otherwise. |

The chunk runner fills the plan on every request after its first. A model
that predicts each chunk afresh, as the LeRobot model does, ignores it. A
model that continues the plan (real-time chunking) starts from row
`plan_delay` of `plan_remaining`, and keeps whatever it needs of its own
earlier output itself, per session, found by `plan_reply_id` and
`plan_played`. Nothing in the model's own space crosses the topics.

The inference node also latches an `InferenceCapabilities` on
`~/capabilities` at configure (reliable, transient-local, depth 1), so a
runner that starts later still reads what the node loaded:

| Field | Type | Meaning |
|---|---|---|
| `description` | string | One line for a log: framework, checkpoint, inputs, outputs, chunk size. |
| `observation_frames` | uint32 | Frames each request should carry, the current one included. Rosetta sends one. |
| `execution_steps` | uint32 | Rows of each chunk to play. 0 when unknown. |
| `query_kinds` | string[] | The kinds of question it answers, in its own words. LeRobot's are `PolicyQuery`'s `QUERY_*` values. |
| `contract` | string | The contract the model reports it was trained on, as YAML. Empty when it reports none. |
