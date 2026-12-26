# rerun_rosetta

Rerun dataset backend for Rosetta: train directly from `.rrd` recordings
registered to a [Rerun](https://rerun.io) catalog server, with no export step
and no second copy of the data. It imports no robot middleware. The
contract's robot interface says how its recordings are laid out, and the
`ros2` interface does so for bags recorded with
[`rosbag2_storage_rrd`](https://github.com/rerun-io/rosbag2_storage_rrd):

```bash
ros2 launch rosetta_ros episode_recorder_launch.py contract_path:=robot.yaml storage_id:=rrd
```

## How it fits

The contract already has two projections: eager frames for the offline porter
(`iter_bag_frames`) and for the live bridge (`TopicBridge`). This package adds
a lazy one on [Rerun's dataloader](https://rerun.io/docs/howto/train/dataloader):

```text
contract ──► compile_contract ──► one Field per stream ──► Manifest ──► RerunIterableDataset
                                       │                                      │
                                       └─ ContractDecoder:                    └─ FrameLayout.assemble
                                          Arrow row ─► layout.message ─► decode_value(msg, spec)
```

A layout describes one robot interface's recordings in Rerun. It names the
column holding each channel, the Rerun timeline holding receive times, and how
one recorded message becomes the input the interface's decoders take. Layouts
register under the `rerun_rosetta.layouts` entry-point group, named like the
interface. This package ships the `ros2` one, `Rosbag2RrdLayout` in
`rerun_rosetta.ros2_layout`, for bags written by
[rosbag2_storage_rrd](https://github.com/rerun-io/rosbag2_storage_rrd). It
serves each reflected message (a struct mirroring the message definition) as a
read-only attribute view. Other readers of a rosbag2 bag go through rosbag2,
whose storage plugin hides the format. This package reads the `.rrd` files
directly, so it knows their layout.

Decoding is Rosetta's. Each message goes through `decode_value` with the
codecs the contract's robot interface registered, so select, apply and width
rules are shared with the porter and the live bridge. Each recorded row is
decoded once per fetch block, however many action windows include it.

Sampling is Rerun's. The server's latest-at fill is the contract's `hold`
alignment. The fixed-rate grid, windows, shuffling and worker/rank sharding
are the dataloader's. The rules of an episode are core's
(`rosetta.frames.recording`): which streams gate warmup, what an unrecorded
stream does, and where the first frame falls once warmup ends.

Rerun's grid steps by a whole number of nanoseconds, `round(1e9 / fps)`,
while the porter places tick `k` at `floor(k * 1e9 / fps)`. The grids match
when `fps` divides 1e9 (10, 20, 25 or 50 fps, say). At other rates they
drift apart by about one nanosecond every three ticks, 36 µs after an hour
at 30 fps, and a message stamped inside that gap lands one frame apart from
where the porter puts it. Rerun 0.41's `FixedRateSampling` takes only a rate,
so the exact grid can't be requested.

A segment with no data for an observation stream (a camera that wasn't
recorded, say) is skipped with a warning, as the porter skips such an
episode: `RerunReader`, `write_stats_layer` and `load_stats` check each
observation stream's segments before Rerun builds its manifest, which would
otherwise fail on it. A missing action stream zero-fills, as in the porter.
A segment too short for the windows after warmup has no sample start, so
`RerunReader` doesn't count it as an episode. Its frames still count in the
stats, as they would in a ported dataset.

Warmup is a manifest rule. The manifest is built with every observation field
required, so ticks before all observation streams have a sample are dropped,
as the porter skips them.

## Usage

```python
from rerun.catalog import CatalogClient
import torch
from rerun_rosetta.dataset import contract_dataset

client = CatalogClient("rerun+http://127.0.0.1:51234")
client.create_dataset("my_task", exist_ok=True).register_prefix("file:///abs/path/bags").wait()

frames = contract_dataset("rerun+http://127.0.0.1:51234", "my_task", "contract.yaml",
                          windows={"action": (0, 49)})
loader = torch.utils.data.DataLoader(frames, batch_size=8)
for epoch in range(10):
    frames.set_epoch(epoch)
    for batch in loader:
        ...
```

Start a server with `rerun server --host 127.0.0.1` (ships with `rerun-sdk`).
Without `--host` it listens on `0.0.0.0`, which serves the registered
recordings to the network. `file://` needs the
server on the same filesystem as the bags. With `num_workers > 0`, pass the
same `num_workers` to `contract_dataset` and `multiprocessing_context="spawn"`
to the `DataLoader`. `persistent_workers=True` works: call `set_epoch` before
each epoch's loop, as the example does, and the workers pick up the new order.

Samples are shuffled with Rerun's `SampleShuffle` by default, so every batch
mixes ticks from across the dataset. `shuffle_strategy=BlockShuffle(buffer_size=N)`
fetches contiguous blocks instead, which is faster when fetching is the
bottleneck, and mixes decoded samples through an `N`-sample buffer before
emitting them. Each `DataLoader` worker holds `N` decoded samples, and batches
stay correlated by about 128 / `N` (128 samples per fetch block). A
`BlockShuffle` without `buffer_size` emits runs of consecutive ticks, so it
raises. `NoShuffle()` gives natural order.

Building the manifest scans the whole dataset on every run. Pass
`manifest="manifest.parquet"` to write it on the first run and load it after
that. A saved manifest built for another dataset, contract, `windows` or
`num_workers` raises. It lists the samples that existed when it was built, so
delete it after registering new recordings.

## Train a LeRobot policy

`RerunReader` is this package's frame reader, registered as `rerun`. It
serves `ContractFrames`' frames with the windows a policy asks for, plus `task`,
`episode_index`, `frame_index`, `index` and `timestamp`, so
`rosetta-lerobot-train` (from `lerobot_dataset_rosetta`) trains any LeRobot
policy on the catalog:

```bash
rosetta-lerobot-train --rosetta.reader=rerun --rosetta.contract=contract.yaml \
    --rosetta.catalog_url=rerun+http://127.0.0.1:51234 --rosetta.dataset=my_task \
    --policy.type=act --policy.push_to_hub=false --output_dir=outputs/act
```

Each episode's task is the one the recorder stores in the bag's
`custom_data`, which the `.rrd` keeps in its `rosbag2` property. Run
`write_stats_layer` first: the reader takes its stats from that layer.
[Train without porting](https://iblnkn.github.io/rosetta/how-to/train-without-porting.html)
covers the whole workflow.

## Normalization stats

`write_stats_layer(dataset, "contract.yaml", "stats_dir")` computes exact
normalization statistics and stores them as a Rerun layer beside the
recordings, one layer per contract, named `rosetta_stats_<hash of the contract
file>`. Each episode's layer holds the frame values of its numeric keys and
per-channel pixel histograms of its image keys, after the contract's
transforms. `load_stats(dataset, "contract.yaml")` merges them and returns, per
key, `count` (frames), `mean`, `std`, `min`, `max` and the quantiles `q01`,
`q10`, `q50`, `q90` and `q99`, computed over every frame and every pixel. Image
stats are per channel, in pixel values 0 to 255.

`write_stats_layer` computes only the episodes that don't have the layer yet,
so after registering new recordings, call it again. It writes the layer files
under the directory you pass and registers them from there, so a `file://`
catalog needs that directory on the server's filesystem, and a hub needs the
files uploaded. Any edit to the contract file, even to a comment, makes a new
layer.

## Limits

- `align.strategy: hold` only, and every stream aligned on the layout's
  receive timeline (`receive` for `ros2`), checked when the contract compiles.
  The porter anchors its tick grid at the bag's first receive time. The
  dataloader anchors on the index timeline, so any other alignment would
  sample different ticks.
- A windowed key never runs past the episode: the dataloader trims the last
  `window - 1` frames of each episode as sample starts, where LeRobot pads them
  and masks them with `<key>_is_pad`. A window that looks back trims the first
  frames the same way, counted from the first tick every observation has a
  sample. `RerunReader`'s `<key>_is_pad` is always false.
- With `ros2` recordings, topics must be recorded `reflected` (the plugin's
  default). A topic recorded only `raw` raises when the contract compiles. Add
  the reflected form with `ros2 bag convert` (see the plugin's README). A
  topic recorded only as `lenses` reads as not recorded: an observation
  raises, and an action zero-fills with a warning.
- With `ros2` recordings, record without `--max-bag-size`: each file of a
  split bag gets its own recording id and registers as its own episode.
- `ContractFrames` samples carry no episode markers or `task` strings.
  `RerunReader` adds the task each episode was recorded with, and refuses
  a contract with a `tasks` section: per-frame task topics aren't read yet.
- The sample grid adds a fixed whole-nanosecond step, so at a frame rate whose
  period isn't a whole number of nanoseconds it drifts from the porter's exact
  grid by up to 0.5 ns per tick: 18 µs per hour at 15 fps, 72 µs at 60 fps.
- One training process only. The manifest is built for a single rank, so
  iterating under `torch.distributed` with more than one process raises
  `Manifest was built for 1x<workers> (ranks x workers_per_rank)`.
- Raw `sensor_msgs/Image` topics fetch uncompressed pixels, including during
  the manifest scan, which reads whole chunks. For the SO-ARM101 Gazebo demo's
  two 640x480 cameras the scan fetches about 2 GB per 35-second episode.
  Prefer `CompressedImage` topics for camera streams, and save the manifest
  (see Usage) so the scan runs once.
