# Train on several setups

Train one policy on episodes from more than one setup, a simulator or a real
robot, such as Gazebo and MuJoCo, or a simulator and the real arm. Record
every setup with the same contract, then port all the bags into one dataset.

You need a contract every setup can satisfy (see
[Write a contract](write-a-contract.md)) and a way to drive each setup
while you record (see [Record episodes](record-episodes.md)).

## Record each setup with one contract

Run the recorder with the same `contract_path` on every setup, and give each
setup its own `bag_base_dir`:

```bash
ros2 launch rosetta_ros episode_recorder_launch.py \
    contract_path:=robot.yaml \
    bag_base_dir:=datasets/two_setups/gazebo \
    use_sim_time:=true
```

Change `bag_base_dir` to `datasets/two_setups/mujoco` for the next
setup. Drop `use_sim_time:=true` on the real arm. Keep these directories
for this dataset only: the port takes every bag under them.

The contract reads the same topics on every setup, so each setup has to
publish them:

- Topic names and message types.
- The joint names each `select` reads.

An observation stream a setup doesn't match fails that setup's episodes
when you port them. An action stream that doesn't match (a missing topic, a
wrong type or wrong joint names) ports with zeros and only a warning, so the
`Completed` line still counts the episode as ported. Read the porter's
warnings for the action key before you train.

Image resolutions can differ. Every image stream's `apply` needs an operator
that sets a fixed size, which gives every setup's images the size the
contract declares. The built-in one is `resize`, and it stretches a camera
whose aspect ratio differs from that size.

Rates can differ too. A stream aligned with `strategy: hold` repeats its last
sample, so a camera slower than the contract's `fps` repeats each image over
several ticks. With `asof` or `drop`, a sample older than the strategy
allows is not used, and after warmup the tick is zero-filled: a black image
for a camera, zeros for a numeric stream (see
[`align`](../reference/contract.md#align)).

## Port into one dataset

Point `--raw-dir` at the directory above the setups' directories:

```bash
ros2 run rosetta_ros rosetta_port \
    --raw-dir datasets/two_setups \
    --contract robot.yaml \
    --repo-id my_org/two_setups \
    --root datasets/lerobot
```

`--raw-dir` is searched recursively, so every bag under `gazebo/` and
`mujoco/` becomes an episode. Episodes are numbered in sorted path order, so
the Gazebo episodes come first. A sharded port numbers them differently (see
[Port in parallel](prepare-a-dataset.md#port-in-parallel)). A bag that fails to port gets no number, and
the bags after it move up one. With three Gazebo bags and two MuJoCo bags,
the port ends with:

```text
Completed: 5/5 episodes (0 failed) in 57.1s
```

The dataset has one set of features for both setups, the ones the contract
declares.

## Train

Train on the dataset as on any ported dataset (see
[Train a policy](train.md)). To train on some setups only, pass their
episode numbers to `--dataset.episodes`. For the port in
[Port into one dataset](#port-into-one-dataset),
`--dataset.episodes='[3,4]'` trains on the two MuJoCo episodes. Check that
the port's `Completed` line shows no failures before you count.
