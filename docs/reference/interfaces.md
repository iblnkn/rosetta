# Interfaces

The `rosetta_interfaces` package holds every Rosetta ROS 2 interface: three
actions, three services and six messages. The nodes also use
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

| Feedback | Type | Meaning |
|---|---|---|
| `published_actions` | uint32 | Actions published so far in this run. |
| `queue_depth` | uint32 | Actions waiting in the runner's queue. |
| `inference_s` | float64 | Seconds the last inference request took to answer. Zero before the first reply. |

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

The request fields mean the same as the matching goal fields.
`StartRecording` and `StartPolicy` have no duration field, so work they start
always uses the node's `default_max_duration_s`. `accepted: false` comes with
the reason in `message`, such as `Rejected: already busy`.

## Messages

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
