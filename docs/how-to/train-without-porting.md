# Train without porting

Train a LeRobot policy straight from your recordings with
`rosetta-lerobot-train`. It runs LeRobot's `lerobot-train` with a Rosetta
reader in place of a ported dataset. The reader applies the contract while
training reads the data, so a contract change takes effect on the next run
with nothing to port again.

The reader that ships with Rosetta is `rerun`, from `rerun_rosetta`. It reads
`.rrd` recordings registered to a Rerun catalog server.

You need recordings made with the `rrd` storage plugin, a contract, and
LeRobot installed with its `training` extra (see
[Installation](../installation.md)). `rosetta-lerobot-train` comes with
`lerobot_dataset_rosetta`. In the repository's pixi environment it is on the
`PATH`.

## Record and register

Record with the `rrd` storage plugin
([`rosbag2_storage_rrd`](https://github.com/rerun-io/rosbag2_storage_rrd)):

```bash
ros2 launch rosetta_ros episode_recorder_launch.py contract_path:=robot.yaml storage_id:=rrd
```

Start a catalog server in its own terminal:

```bash
rerun server --host 127.0.0.1
```

It prints the address it listens on. Without `--host` it listens on
`0.0.0.0`, which serves your registered recordings to every machine on the
network. Register the recordings, and compute the normalization stats once
per contract:

```python
from rerun.catalog import CatalogClient
from rerun_rosetta.stats import write_stats_layer

dataset = CatalogClient("rerun+http://127.0.0.1:51234").create_dataset("my_task", exist_ok=True)
dataset.register_prefix("file:///abs/path/datasets/bags").wait()
write_stats_layer(dataset, "robot.yaml", "datasets/rosetta_stats")
```

`file://` needs the server on the same filesystem as the recordings.
`write_stats_layer` computes only the episodes that don't have stats yet, so
run it again after registering new recordings. Stats belong to one contract,
so run it again after changing the contract too.

## Train

```bash
rosetta-lerobot-train \
    --rosetta.reader=rerun \
    --rosetta.contract=robot.yaml \
    --rosetta.catalog_url=rerun+http://127.0.0.1:51234 \
    --rosetta.dataset=my_task \
    --policy.type=act \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir=outputs/train/my_policy
```

`--rosetta.token` authenticates against a hosted catalog.
`--rosetta.manifest=<path>.parquet` keeps Rerun's sample index between runs.
Delete that file after registering new recordings, or after changing the
contract, the policy's windows or `--num_workers`. A run with a file that no
longer matches stops and names what changed.

`lerobot-train` flags work the same way as in [Train a policy](train.md),
`--dataset.episodes`, `--dataset.eval_split` and `--resume` included.
`--dataset.episodes` trains on those episodes only. `--dataset.eval_split`
holds out the episodes it would hold out of a ported dataset: for each task,
the last `ceil(n × eval_split)` of its `n` episodes, among
`--dataset.episodes` when you pass it. `rosetta-lerobot-train` sets a
placeholder `--dataset.repo_id=rosetta-lerobot-train/<reader>` unless you pass one. Two
flags differ:

- `--dataset.streaming=true` is refused. LeRobot would read the samples in
  episode order. Rerun's block shuffle is the one way to stream (see
  [Read in blocks](#read-in-blocks)).
- `--max_eval_samples` has no effect. LeRobot applies it only to datasets it
  loads itself, so each eval reads every held-out sample.

## Read in blocks

By default the reader serves samples by index under LeRobot's sampler,
fetching each batch from the server on its own. Each fetch has a fixed cost,
so this is the slower way to read a catalog. `--rosetta.shuffle=block`
streams instead: it fetches contiguous blocks of samples and mixes them
through a buffer of `--rosetta.shuffle_buffer` samples (256 by default).
Contiguous blocks are far less work for the server, and throughput grows
with `--num_workers`. Batches are then correlated: about
128 / `shuffle_buffer` of each batch comes from one stretch of one episode.

Streaming has no eval split and no episode filter, so
`--rosetta.shuffle=block` refuses `--dataset.eval_split` above 0 and
`--dataset.episodes`, and `--resume` doesn't continue the data order where
the run stopped.

## Fine-tune a checkpoint

Pass `--policy.path=<checkpoint>` in place of `--policy.type`. LeRobot keeps
the checkpoint's inputs and doesn't compare them with your data, so
`rosetta-lerobot-train` holds the contract against the checkpoint before it
reads any data:

- An input the checkpoint takes and the contract doesn't give is refused,
  since the policy would see it blank or not at all. Give it in the contract,
  or map a key to it with `--rename_map`.
- An observation the checkpoint doesn't take, and a vector or action of
  another width, are logged.
- When the checkpoint carries the contract it was trained with
  (`rosetta_contract.yaml`, which `rosetta-lerobot-train` stores in each
  checkpoint), values named otherwise are logged, one line per key, such as
  `observation.state was trained on other values than this contract gives:
  position.j1 -> effort.j1`. A group is part of each name in it, so a part
  renamed or two parts swapped show too. A checkpoint without one is said
  to be uncheckable.
- When its frames differ (the fps, or a stream's key, dtype, shape or
  `apply`), that is logged too. Fine-tuning goes ahead, but the result
  deploys only on the new contract.

## How samples differ from a ported dataset

Samples hold what a ported dataset gives LeRobot: the same frames, the
windows the policy asks for, the episode's task, and the same episode and
frame numbering. Any LeRobot policy trains on them. A few things differ:

- Rerun's dataloader trims windows instead of padding them. With ACT's
  `--policy.chunk_size=100`, the last 99 frames of each episode are never
  sample starts. A policy that looks back, at past observations or actions,
  skips the first frames too. `<key>_is_pad` is always false.
- Every stream must use `align: {strategy: hold, timeline: receive}`. See
  [Use a receive-aligned contract](#use-a-receive-aligned-contract).
- Each episode's task is the one the recorder stored in the recording. A
  contract with a `tasks` section is refused.
- `--rosetta.shuffle=block` runs in one training process only. Rerun builds
  its streaming sample index for a single rank. Reading by index across
  several processes hasn't been tested.
- Quantiles in the normalization stats are exact over every frame, while a
  ported dataset's are LeRobot's frame-weighted average of each episode's
  quantiles. A policy that normalizes with quantiles, such as π0.5,
  normalizes differently than it would on the port.
- A policy with `--policy.use_relative_actions=true` gets its action stats
  relative to the state when training starts, from LeRobot's own
  `compute_relative_action_stats` over every frame, the last ones the
  trimmed windows skip included. A ported dataset gets
  them from `lerobot-edit-dataset` instead. Training first checks that the
  contract's state and action correspond (see
  [`apply`](../reference/contract.md#apply)).

The `rerun_rosetta`
[README](https://github.com/iblnkn/rosetta/tree/main/data/rerun/rerun_rosetta)
lists the rest of its limits.

## Use a receive-aligned contract

The reader takes only streams aligned on `receive`, the time each message
reached the recorder. A contract that aligns a stream on `header` fails at
the first step that reads the catalog with it, `write_stats_layer`. With the
bundled `so_101.yaml`:

```text
Rerun-backed training supports only 'receive' alignment; streams aligned otherwise: ['action (header)', 'observation.images.right (header)', 'observation.images.top (header)', 'observation.images.wrist.right (header)', 'observation.state (header)']. Change the contract or use the offline porter for this dataset.
```

Rerun's dataloader places samples on the recording's receive timeline, so a
stream aligned on any other timeline would land on different ticks than the
porter gives it. To train from a catalog with a contract you already use for
porting, make a copy and change each stream's `timeline` to `receive`. A
stream aligned with `asof` or `drop` needs `strategy: hold` too, or it fails
with a second error, `Rerun-backed training supports only 'hold' alignment`:

```diff
-    align: {strategy: hold, timeline: header}
+    align: {strategy: hold, timeline: receive}
```

Use the copy for `write_stats_layer`, `--rosetta.contract` and deployment.
With `hold`, the two timelines give the same samples as long as a stream's
messages arrive in the order of their stamps: either way a tick takes the
newest message that has arrived. They differ for a stream that arrives out of
order, and for the points of a trajectory, which are placed from the message's
time (see [`align`](../reference/contract.md#align)).

## Deploy the checkpoint

`rosetta-lerobot-train` copies the contract into each checkpoint as
`pretrained_model/rosetta_contract.yaml`. `policy_runner_node` reads it
there when you give it only the checkpoint:

```bash
ros2 launch rosetta_ros policy_runner_launch.py \
    pretrained_name_or_path:=outputs/train/my_policy/checkpoints/last/pretrained_model
```

`--policy.push_to_hub` uploads the model without that file. To deploy a
model from the Hub, pass `contract_path:=robot.yaml` as well. Without it,
configure fails with a warning that the model was trained from a frame reader
and to pass `contract_path`.
