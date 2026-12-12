# Naming the parts of a robot

Why a contract source can carry a `group`, and why that is the whole
mechanism. This page sets out what three training frameworks ask about a
robot's state and action vectors, what the contract already said before
groups, and how one optional key answers the rest.

## The question

A contract turns topics into two vectors, `observation.state` and `action`,
and says exactly how: which topic, which fields, in which order, through
which operators. What it does not say is what the slices of those vectors
mean. Nothing in the SO-ARM101 contract tells a reader, or a framework, that
the first five values are an arm and the sixth is a gripper, or that the
state's `position.shoulder_pan_joint` and the action's `shoulder_pan.pos`
are the same joint.

Rosetta had no names for parts because LeRobot doesn't use them. LeRobot
trains on the two vectors whole, normalizes them whole, and names their
dimensions only for display. Several other frameworks want the vectors cut
into named parts, and each one asks for them in its own words. Without names
for the parts, a hook for one of them has to invent them from topic names,
and the relative-action check can only warn that two names at the same
position differ, because the contract does not say whether they are one
joint.

## What each framework asks

LeRobot 0.7 asks for names, one per dimension, on the `action` feature. The
π0 family, LingBot-VLA 2 and others keep some dimensions absolute when
predicting relative actions, chosen by substring: `relative_exclude_joints`
defaults to `["gripper"]`, and any dimension whose name contains it stays
absolute. G0.5 places a robot's joints into its fixed shared layout from the
names alone: a name starting with `left_` goes to the left arm, anything
else to the right, and a name containing `gripper` takes that arm's gripper
slot. LingBot-VLA 2 maps raw dimension spans onto a canonical 55-value
vector (`arm.position`, `effector.position`, `hand.position`, `base.velocity`
and so on) through `state_slots` and `action_slots` in the policy config.
GR00T N1.7 pads the raw state to 132 values under an embodiment tag and
reads its own modality configuration from the checkpoint. A dataset's
`names` may be grouped, as `{"motors": [...]}`, but LeRobot flattens the
groups before use, so the grouping doesn't reach the policy. Relative actions pair
`action[i]` with `state[i]` by position, so the two vectors have to be laid
out alike. Across LeRobot 0.7's other policies the same two facts recur in other
spellings: Evo-1 and LAWAM take the gripper's index (`gripper_index`,
`gripper_dim`), VLA-JEPA resolves that index from names containing
`gripper`, FLUX3 takes `gripper_flip_dims`, and G0.5 and MolmoAct2 take
per-dimension `joint_signs`. Every one of them is answered by a name that
says what the dimension is and an offset the layout already knows. LeRobot
ignores `kind`.

starVLA asks for `meta/modality.json` beside a LeRobot dataset. The file
and its schema are Isaac-GR00T's, whose dataloader starVLA's is built on,
so what satisfies one satisfies the other. It holds named groups, each a `[start, end)` slice of the state or action vector, with an
optional rotation type, an `absolute` flag that defaults to true, and a
dtype. Its per-robot data config then names a normalization mode for each
group (`min_max`, `q99`, `mean_std` or `binary`) and may ask for a rotation
to be converted to another representation, which needs the group's rotation
type. When training on delta or relative actions it pairs each action group
with the state group of the same name unless told otherwise. Group names
are keys (`state.arm`, `action.gripper`), split on the first dot, so they
cannot contain one. Its own examples cut vectors at every granularity: a
Franka with one group per scalar, an SO-101 with one group per joint, a G1
humanoid with one group per limb.

VLA Foundry asks for fields: each a key in a per-sample `lowdim.npz` with
its own statistics, listed in the training config as `action_fields` or
`proprioception_fields`. Normalization is per field, with per-field
overrides (off, or another method) matched by name or pattern. Field names
are free strings. TRI's own datasets name them by meaning, such as
`robot__desired__poses__left::panda__xyz` and
`robot__actual__grippers__right::panda_hand`, and a model fine-tuned from
one of their checkpoints has to present fields under the names it was
trained on. LeRobot-converted data arrives as one field, `actions`.

Two frameworks I looked at ask for nothing new. openpi reads a LeRobot
dataset by key, maps `observation.state` and `action` to its model's
inputs in a per-robot Python class, and pads actions to the model's width.
It names no dimensions. The Open X-Embodiment conventions that Octo trains
on go the other way and fix a closed set of layouts (`POS_EULER`,
`POS_QUAT`, `JOINT`, `JOINT_BIMANUAL`): a vocabulary Rosetta does not
adopt, because every robot that is not one of them needs a new entry.

Three vocabularies, one set of facts. Every framework wants the vectors cut
into contiguous named groups. Two of them normalize per group and read a
group's representation (a rotation, a binary gripper) to do it. Two of them
infer the role of a dimension, gripper or side, from its name. One pairs
state with action by group name, one by position. What differs between
them is their business: the normalization method, the canonical layout, the
embodiment tag, the action horizon, whether to train on deltas.

## What the contract already says

More than it looks. A source of a multi-source key is already a contiguous
slice of the vector, in declaration order, with one `kind`. `kind` is per
source, with a width rule per representation, so a quaternion is already its
own source. The dimension names are the `select` entries, prefixed for a
multi-topic key by a namespace derived from the topics, so `arm.position.j1`
and `gripper.data` stay distinct. And one topic may already feed two sources
of one key: the SO-ARM101's `/joint_states` can appear twice under
`observation.state`, once selecting the five arm joints and once the
gripper, and the frame is the same six values in the same order. The layout
is positional on purpose, and groups keep it so.

A dimension's name is also already one name per value. A codec that reads
`select` entries in more than one spelling registers the one spelling the
contract stores (`canonical`), and the contract applies it at load. So
`j1`, `position.j1` and `positions.j1` are all `position.j1`, and a
`JointState` state and a `JointTrajectory` action name a joint's position
alike. Two names that differ then name two different values, which is
what lets a name be compared at all.

What the contract cannot say is what a slice is called. The derived
namespace is a topic segment, `joint_states` or `gripper`, meaningful only by
accident, and a single topic gets no namespace at all, even when it feeds
two sources. So a hook that cuts the vector names its parts after topics,
the relative-action check cannot pair an arm with an arm, and nobody can
match a pretrained model's field names.

## A source is a group

One optional key on a source, `group`:

```yaml
observations:
  observation.state:
    - group: arm
      channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: header}
      select: [position.shoulder_pan_joint, position.shoulder_lift_joint,
               position.elbow_flex_joint, position.wrist_flex_joint,
               position.wrist_roll_joint]
      apply: [rad2deg]
    - group: gripper
      channel: {topic: /joint_states, type: sensor_msgs/msg/JointState}
      align: {strategy: hold, timeline: header}
      select: [position.gripper_joint]
      apply: [rad2deg]
actions:
  action:
    - group: arm
      channel: {topic: /arm_controller/joint_trajectory,
                type: trajectory_msgs/msg/JointTrajectory, safety: hold}
      align: {strategy: hold, timeline: header}
      select: [position.shoulder_pan_joint, position.shoulder_lift_joint,
               position.elbow_flex_joint, position.wrist_flex_joint,
               position.wrist_roll_joint]
      apply: [rad2deg]
    - group: gripper
      channel: {topic: /arm_controller/joint_trajectory,
                type: trajectory_msgs/msg/JointTrajectory, safety: hold}
      align: {strategy: hold, timeline: header}
      select: [position.gripper_joint]
      apply: [rad2deg]
```

A source is a group, and `group` says which. The word is the one ROS
already uses: MoveIt's SRDF calls a named set of joints a group, and GR00T
and starVLA call these modality groups. The rules:

- Only a vector's sources take a group. An image key's source, a teleop
  source and an `adjunct` channel do not. The `rewards` section publishes
  as one key from a reward-publishing runner, so its sources follow the
  all-or-nothing rule together.
- `group` is optional, an identifier (letters, digits and underscores,
  starting with a letter or underscore), unique among the sources of its
  key. Within one key it is all or nothing: if any source declares a group,
  every source does, so a declared name never collides with a derived one.
  The vocabulary is open: `arm`, `left_arm`, `gripper`, `desired_pose_left`
  or whatever matches the model you mean to fine-tune.
- A grouped source's dimension names take the group as their prefix, in
  place of the namespace derived from the topic:
  `arm.position.shoulder_pan_joint`, `gripper.position.gripper_joint`. That
  is what a multi-topic key does with a derived prefix, applied to a chosen
  one. It holds for the only source of a key too, so a feature name
  is always `<group>.<select entry>` once a group exists. The prefix is
  what carries the group to a framework that reads names, which is why
  `gripper` in a group name reaches every dimension in it.
- A source without a group keeps the derived namespace for a multi-topic
  key, and none otherwise.
- To cut one topic into groups, list it once per group with the `select` of
  each, as the SO-ARM101 example does. The cost is one more subscription to the topic live and
  one more decode of each message when porting, which is small. The frame
  is unchanged.
- Nothing about a group reaches the frames. The frame digest hashes the fps
  and each stream's key, dtype, shape and `apply`, so grouping or renaming
  groups never stops a checkpoint from deploying, and never changes what a
  policy sees.

Nothing else changes in the contract. `kind` stays per source, which is per
group, which is the granularity every framework wants it at. It may grow a
representation when a consumer needs one Rosetta cannot express, such as a
rotation matrix, and it does not grow roles. `select` stays a list, the
layout stays positional, and the rule that the vectors concatenate in
declaration order is untouched. The test for every piece was the one
Rosetta applies everywhere: as much flexibility as possible from as little
mechanism as possible. One optional key with an open vocabulary is what
that left.

## What it answers

One named fact, the group, answers each framework's question in that
framework's hook.

Core has `KeyLayout.groups()`: the key's sources as `Group(name, start,
end, kind, names)`, where `name` is the declared group, else the derived
namespace, else the key's last segment (`state`, `action`, `base`),
numbered when that would repeat. Every name is an identifier, so a hook can
use it as a key or a field name. Everything that cuts a vector into parts
reads this one list, so every framework cuts it the same way.

The relative-action check, `key_correspondence`, pairs each action group
with the state group of the same name: the two must have one width and the
same `apply` (the operators that change values one to one), and names that
differ within a pair are a warning, which is how a position facing an effort
shows. An action group with no namesake is a problem. A state group with
none is fine, since the state often says more than the action. A consumer
that subtracts by index passes `by_position`, and a pair must then also sit
at one offset. `relative_action_correspondence` runs it on a contract's
`action` and `observation.state`, with the positions a framework keeps
absolute left out. The SO-ARM101 example passes with nothing to warn about.

The LeRobot writer keeps writing flat dimension names, now with the group
as prefix. That is all LeRobot reads. Its substring rules keep working as
long as authors name things by what they are: a group named `gripper` puts
`gripper` in every one of its dimension names, and `left_arm` satisfies
G0.5's `left_` test. LingBot-VLA 2's `state_slots` stay in the policy
config, as LeRobot designed them. A hook could propose them when a group's
name is one of LingBot's canonical names, but that is a convenience to add
when someone needs it, not a reason to put LingBot's vocabulary in the
contract. LeRobot subtracts by index, so its relative-action check on the
training and deploy side passes `by_position`.
[Train a policy](../how-to/train.md#name-the-parts-for-lerobot) lists the
rules a contract author meets.

The starVLA hook writes one modality group per contract group, named as the
author named it, with `rotation_type` from `kind` and `binary`
normalization for `kind: binary`. State groups come from every numeric
observation key, each group pointing at its own column through
`original_key`, which starVLA's schema allows and its Franka example uses.
When starVLA turns actions into deltas, it pairs `action.arm` with
`state.arm` by name, so its pairing means what the author meant. The
embodiment tag is starVLA's `new_embodiment`, which is why a run trains on
one layout. The normalization mode for everything else, the action horizon
and the action type remain starVLA's training config.

Rosetta has no VLA Foundry hook yet. One would write a `lowdim.npz` field
per group, named by the author, so a contract could name its fields after a
pretrained checkpoint's and fine-tune it without renaming anything
downstream. `kind: binary` would turn that field's normalization off, which
is one of the overrides Foundry's normalizer takes, and the contract section
would say which fields are actions and which are proprioception. A TRI
field name such as `robot__actual__grippers__right::panda_hand` is not an
identifier, so it can't be a group's name: matching one would take a rename
in the Foundry training config.

## What stays out, and why

The normalization method, the embodiment tag, the canonical layout a policy
pads into, the action horizon and whether to train on absolute or delta
actions are choices about a policy, not facts about a robot. They differ
between two policies trained on the same recording and belong in the
framework's training config, where each framework already keeps them.

Role and side stay in the name rather than becoming structured keys. The
frameworks that infer them do it from names, and a structured `side: left`
would be a second place to say what `left_arm` already says. If a consumer
turns up that needs the structure, the name is still there to derive it
from, and a key can be added without changing anything else.

Whether an action is a target or an offset stays undeclared. Rosetta does
not interpret actions, and no framework in this set needs the fact to
train on them as recorded. starVLA's `absolute` flag only changes how
chunk edges are padded when it computes delta statistics, and defaults to
true, which is right for a position target, a velocity or an effort. The
relative-action check cannot refuse a relative-action policy on actions
that are already offsets, and groups do not fix that. It is the one gap I
know of and I would rather leave it visible than add a flag nobody reads
yet.

A table deriving quantities and units from message types (a `JointState`
position is a joint angle in radians, a `Twist` is metres and radians per
second) was in an earlier draft of this design and is out. None of the
three frameworks consumes a quantity. The relative-action check needs
units, and it already has them from `apply`. If a consumer needs
quantities, the table can come then.

## Alternatives considered

A mapping form of `select`, `select: {arm: [...], gripper: [...]}`, would
cut one source into groups without a second subscription. It changes the
type of `select`, which every codec and the width rule read, and it adds a
second grouping mechanism beside multi-source keys. The positional layout
was chosen because order is the one mechanism YAML gives for free, and the
same reasoning says one way to group is enough.

Making each part its own key, `observation.state.arm` and
`observation.state.gripper`, `action.arm` and `action.gripper`, is how
robomimic describes a robot (`robot0_eef_pos`, `robot0_eef_quat`,
`robot0_gripper_qpos`), and the contract already allows a second key for a
part a policy treats separately, as `action.base` in `stone.yaml` does.
It does not work for the parts of one vector. LeRobot types any
`observation.*` feature as state and any `action*` feature as an action,
but its models read `observation.state` and `action` by those exact names,
its config requires the action feature to be called `action`, and its live
path concatenates every numeric observation into one `observation.state`.
Rosetta's chunk runner plays one action vector for the same reason. So
part-per-key would need every LeRobot hook to merge the keys back into one
vector in some order, which is the multi-source key again, one level up
and outside the contract. Keys stay the right tool for features a policy
consumes apart, and a single-source key's group is named after the key's
last segment, so `action.base` is the group `base` with no further
declaration.

Calling the key `name` instead of `group` was the first draft. It is
honest about today's semantics, one source per group, but it tells a
reader nothing about what the name is for, and `group` is the word the
consumers and ROS already use. The one thing `group` suggests that Rosetta
does not allow is two sources sharing a group, merging two topics
into one part. No framework in this set wants a group that spans topics,
and a merged group would need one `kind` and adjacent sources to stay a
contiguous slice. The rule that a group is unique within its key can be
relaxed to that later without renaming anything.

A separate robot description file, apart from the contract, would keep the
contract small. It would also be one more file to keep in step with the
contract, which already travels with every bag, dataset and checkpoint, and
the groups are only meaningful relative to the contract's own `select`
order.

Putting the grouping in each framework's own file by hand, which is what
happens today, means writing the same facts once per framework, in three
vocabularies, with nothing to check them against each other.

## What is left open

A numeric observation key that is not `observation.state`, such as
`observation.imu`, fits starVLA as a state group pointing at its own column
(`original_key`) and Foundry as a proprioception field, which matches how
those frameworks already treat extra columns. The LeRobot live path still wants one numeric
observation key, and that limit stays. Whether adjacent sources may one day
share a group, merging two topics into one part, waits for a framework that
wants it.
