# Train a policy

Train a policy on a ported dataset with LeRobot's `lerobot-train`. Rosetta
doesn't add anything here: a ported dataset is a plain LeRobot dataset. To
train from recordings without porting them first, see
[Train without porting](train-without-porting.md).

You need a dataset from [Prepare a dataset](prepare-a-dataset.md) and LeRobot
installed with its `training` extra (see [Installation](../installation.md)).

## Train from a local dataset

```bash
lerobot-train \
    --dataset.repo_id=my_org/my_dataset \
    --dataset.root=datasets/lerobot/my_org/my_dataset \
    --policy.type=act \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir=outputs/train/my_policy
```

- `--dataset.root` is the dataset directory itself, which is `rosetta_port`'s
  `--root` joined with `--repo-id`. Drop it to train from a dataset on the
  Hugging Face Hub.
- `--policy.type` is the architecture. The checkpoint records it, so
  deploying doesn't ask for it again.
- `--policy.push_to_hub=false` keeps the checkpoint local. LeRobot pushes by
  default, and without `--policy.repo_id` it stops with
  `ValueError: 'repo_id' argument missing. Please specify it to push the model to the hub.`
  To push, replace this flag with `--policy.repo_id=<hf_user>/<model>`.
- `--output_dir` must not exist yet, unless you resume with `--resume=true`
  and `--config_path` pointing at a checkpoint's `train_config.json`.

ACT and Diffusion need an `observation.images.*` key or
`observation.environment_state` in the dataset. On a dataset with only
`observation.state`, training stops with
`ValueError: You must provide at least one image or the environment state among the inputs.`

## Name the parts for LeRobot

Some LeRobot policies read what a dimension is from its name. A source's
`group` is the prefix of every name in it (see
[Write a contract](write-a-contract.md)), so name each group for what it is:

- Put `gripper` in a gripper's group name. Most LeRobot policies that
  predict actions relative to the state keep every value whose name contains
  `gripper` absolute (`relative_exclude_joints` defaults to `["gripper"]`,
  except in GR00T and G0.5). A Robotiq `finger_joint` in a `gripper` group
  counts.
- Start a group's name with `left_` or `right_` for a side. G0.5, on an
  embodiment without a slot table of its own, reads both words from the
  names: it puts a `gripper` value in that arm's gripper slot, and a group
  without `left_` on the right arm.
- Name a camera key for what it sees, such as `observation.images.wrist`.
  Policies order cameras in different ways. ACT, Diffusion, π0, π0.5 and
  SmolVLA take them in the order the contract declares them, which is the
  dataset's feature order. FastWAM sorts them by key, and so does FLUX3
  without `camera_keys`. G0.5 (`camera_order`) and WALL-OSS 0.5
  (`camera_key_mapping`) take a list of their own. Check your policy's
  configuration before training.

LeRobot trains on `observation.state` and `action` alone. Another `action.*`
key is dropped before a policy sees it, so `rosetta-lerobot-train` refuses
a contract with one, and it names any other numeric observation key, which
no LeRobot policy reads. To train on such a stream, give its source to
`observation.state` or `action` as a group.

## Find the checkpoint

Each save writes a numbered directory under `outputs/train/my_policy/checkpoints/`,
and `last` links to the newest one. Deploy this path:

```text
outputs/train/my_policy/checkpoints/last/pretrained_model
```

`train_config.json` in that directory records the dataset the policy was
trained on.

The [LeRobot training guide](https://huggingface.co/docs/lerobot/il_robots#train-a-policy)
covers the policy options, resuming, run tracking, and uploading checkpoints to
the Hub.
