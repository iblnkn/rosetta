# rosetta_port

`rosetta_port` turns a directory of bags into a training dataset through a
contract. It is a console script in `rosetta_ros`.

```bash
ros2 run rosetta_ros rosetta_port --raw-dir <bags> --contract <robot.yaml> [options]
```

`<bags>` is the directory to search for bags, and `<robot.yaml>` is the
contract to decode them with. `python3 -m rosetta_ros.offline.port` runs the
same entry point.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--raw-dir` | required | Directory searched recursively for bag directories. |
| `--contract` | required | Contract YAML. It decodes every bag and is the copy embedded in the dataset. |
| `--repo-id` | the `--raw-dir` directory name | Dataset repo ID, such as `my_org/my_dataset`. |
| `--root` | the writer's default | Parent directory. The LeRobot writer puts the dataset at `<root>/<repo-id>`, or at `$HF_LEROBOT_HOME/<repo-id>` without `--root`. |
| `--format` | the one installed writer | Dataset writer, by its name in the `rosetta.dataset_writers` entry-point group. `--help` lists the installed ones. Required when more than one is installed. |
| `--num-shards` | none | Total shards for a parallel run. |
| `--shard-index` | none | This run's shard, from 0 to `--num-shards` minus 1. Required with `--num-shards`, and an error without it. |
| `--no-embed-contract` | embed | Skip copying `--contract` into the dataset. |
| `--writer-option NAME=VALUE` | none | An option for the writer's `open`, repeatable. The value reads as YAML: `push_to_hub=true`, `vcodec=h264`, `streaming_encoding=true`. Each writer documents its options. The LeRobot writer's are in its [README](https://github.com/iblnkn/rosetta/tree/main/data/lerobot/lerobot_dataset_rosetta). |

## Behavior

- A bag directory is any directory under `--raw-dir` holding a
  `metadata.yaml`. One bag is one episode. Episodes are ported in sorted path
  order.
- Symlinked directories under `--raw-dir` are followed. A bag reached by two
  paths is ported once.
- No bag directory under `--raw-dir` is an error:
  `RuntimeError: No bag directories found in <raw-dir>`.
- A `--contract` that is not a file, a `--raw-dir` that is not a directory, a
  `--format` that is not installed or missing with several installed, a
  `--writer-option` without `=`, and a `--shard-index` missing or outside
  `0` to `--num-shards - 1` are usage errors: argparse's message and exit 2.
- The bag's `storage_identifier` picks the rosbag2 storage plugin, `mcap`
  when the metadata names none.
- Shard `i` of `n` takes every nth bag in sorted order, starting at bag `i`.
  An empty shard logs `No bags to process in this shard`, writes nothing and
  exits 0.
- Every shard writes its own dataset, so shards that share `--root` and
  `--repo-id` collide. The later shard fails with `FileExistsError`.
- Tick `k` is at the bag's start time plus `k / fps` seconds, rounded down
  to the nanosecond, so the grid does not drift when `1e9 / fps` is not a
  whole number. The last tick is the last one at or before the bag's end.
  Ticks before every observation source has a sample are skipped.
- A frame holds the observations at its tick and every other key at the next
  tick, so `n` ticks after warmup give `n - 1` frames. A contract with only
  observations gives `n`.
- When a bag's embedded contract differs from `--contract` after parsing,
  the porter logs this warning for that bag and carries on:

  ```text
  <bag>: recorded with a different contract than --contract; using --contract for decoding and embedding.
  ```
- A bag whose `metadata.yaml` is not YAML, or not a mapping, fails that
  episode.
- A bag missing an observation topic fails that episode with `observation
  topics missing from bag`. A present observation topic that never yields a
  sample fails it with `no frames emitted: observation streams never produced
  a sample: [<keys>]`. A bag that ends before the first tick at which every
  observation has a sample, or before the tick after it, fails with `no frames
  emitted: the bag lasts <s> s and ends before a tick at which every
  observation has a sample, and the tick after it`.
- A bag whose data file holds fewer messages than its `metadata.yaml` lists,
  as when the recorder was killed mid-write, fails that episode with `bag ends
  early: read <n> of the <m> messages its metadata.yaml lists`.
- A bag missing an action, reward, signal, info or teleop topic ports with
  that key zero-filled and a warning: `<bag>: topic <topic> not in bag, <key>
  will be zero-filled`.
- A bag whose action topic is recorded but has no messages ports with that
  key zero-filled and a warning: `<bag>: <topic> has no messages, <key> is all
  zeros`.
- After warmup, a source with no sample at a tick is zero-filled there, and
  the porter logs `<bag>: <key> zero-filled at <n> of <m> frames: no sample
  from <topic> at those ticks`. For an action, as before its first command,
  this is a warning past 1 s of frames and info below it. For any key it is a warning when
  the key is zero at every frame although its topic delivered messages, as
  when the decoder drops each one or an `asof` tolerance never matches.
- A source whose type has no decoder fails every episode at open. A topic the
  contract declares with two different types fails every episode too.
- A failed episode is discarded, logged, and the run continues. The run ends
  with a `Completed: <ok>/<total> episodes (<failed> failed) in <seconds>s` line and one
  warning per failed episode.
- If some episodes fail, the dataset is written with the rest and the run
  exits 1 with `rosetta_port: <n> bags failed to port: <bags>. The dataset
  holds the rest.`, naming the first five failed bags.
- If every episode fails, the run exits non-zero with `RuntimeError: All <n>
  episodes failed to convert`. The dataset directory and its `meta/` already exist
  by then.
- The LeRobot writer refuses a dataset directory that already exists, with
  `FileExistsError`. Delete it, or pick another `--root` or `--repo-id`,
  before running again.
- The task string per frame is the newest `tasks` message at or before its
  tick, or else the task stored in the bag's metadata. See
  [Tasks](contract.md#tasks).

## Output

With the LeRobot writer, a LeRobot v3.0 dataset at `<root>/<repo-id>`.

- Features are the contract's recorded keys (observations, actions, the four
  record-only sections, and any `teleop.input.*` and `teleop.feedback.*`
  keys) plus `is_first`, `is_last` and `is_terminal`, and LeRobot's own
  `timestamp`, `frame_index`, `episode_index`, `index` and `task_index`. `is_first` marks the
  first frame after warmup. `is_terminal` equals `is_last`.
- `robot_type` and `fps` come from the contract.
- `meta/rosetta_contract.yaml` holds a copy of `--contract` unless
  `--no-embed-contract` is given. `policy_runner_node` can find its contract
  there. See [Nodes](nodes.md).
