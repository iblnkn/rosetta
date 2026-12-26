# About the contract

What is the contract and what can it do for you?

## Streams and frames

A ROS 2 robot publishes topics. Each has its own message type, its own rate,
and its own clock. A policy doesn't consume topics. It consumes frames at regular intervals. At
every tick, one array per key, always the same keys, always the same shapes.

![Three topics at different rates above four ticks. At each tick the frame takes one sample of each observation.](../_static/streams-and-frames.svg)

Turning topics into frames means deciding which data from your streams belongs to which fields, and at which tick of a frame.
The contract provides `align`, `select` and `apply` to define the time, shape, and value components of the transform from stream to frame.

## Before or after recording

LeRobot's `Robot` class makes those decisions in code. `get_observation()`
hands back a frame that is compact and ready to train on. A recording made
that way holds the frames the class emitted, so a different image size, one
more joint or a different alignment rule means recording again.

Rosetta makes the decisions after recording. You record your data raw, as bags, with every message
at its own rate and stamp, on every topic. The contract enforces transforms only in preparation for training, and again when you run the policy. If you change it, you prepare and train again.

## The same code, twice

Two copies of one transform risk drifting apart. Say data preparation
resizes with one library and inference uses another. Nothing crashes. The
policy will likely just perform a little worse than it should.

So both paths run the same three classes, all core's. `StreamIngest` reads
a message on its timeline, selects the fields and applies the operators.
`StreamBuffer` picks the sample for each tick. `FrameLayout` lays the values
out under their keys. Offline, `bag_frames` feeds them from a bag. Live,
`TopicBridge` feeds them from subscriptions.

The rules of an episode are core's too, in `rosetta.frames.recording`: which
streams a recording stores, which gate warmup (the observations), what
happens to a stream that wasn't recorded (an observation refuses the episode,
anything else zero-fills with a warning), the exact tick grid, the frame
with its `is_first`, `is_last` and `is_terminal` markers, and where the task
comes from (the latest task-topic string, else the task the recording was started with). The porter
applies them to a bag, the live bridge asks the same warmup gate, and
`rerun_rosetta` applies the same plan to a catalog, so the three agree by
construction rather than by copies kept in step.

![TopicBridge and bag_frames both feed StreamIngest, StreamBuffer and FrameLayout, which the contract configures. Frames go on to PolicyRunner or DatasetWriter.](../_static/data-flow.svg)

A test in `rosetta_ros` (`test_bag_live_parity.py`) feeds the same messages
through `StreamBuffer` and `FrameLayout` by hand and checks the porter's
output against them frame for frame. The same messages in the same order give
the same frames.

What can differ is when a message arrives. A tick only sees what has arrived
by then, in a bag and live, and the recorder and a live run never receive a
message at quite the same moment. One that lands close to a tick can make it in
one and miss it in the other, and that frame then holds the stream's previous
sample. No `timeline` changes this. What `header` fixes is a message's age and
order, which come from the stamp it carries and so are the same in both.

## An observation and its answer

A frame holds the observations at its tick, and the action in force one tick
later. A policy learns what to do next from what it sees now, and that is as
soon as the runner can do it: it samples an observation at one tick and plays the
first action of the answer from the next. With the same distance in the
dataset, an action takes effect as long after its observation as it did in the
demonstration. LeRobot's record loop has the same order: it reads the
observation, then gets the action and sends it.

Whatever goes with the action comes from the later tick too: rewards, signals,
an intervention flag, the teleop input. So a frame is one step of the robot,
what it saw and what came of it. The last tick of a recording
completes the last frame and starts none, since nothing after it was recorded.

Actions go the other way, live only. `FrameLayout` splits the action vector,
the operators run in reverse, and an encoder builds the message.

## Where the contract stops

At the dataset. Frames come out in robot units, named and shaped the way the
dataset stores them. Normalization, batching and tokenization are the
framework's job and travel with the checkpoint. LeRobot saves its processors
next to the weights. So the contract keeps the robot side the same between
building and serving, and the checkpoint keeps the model side the same.

The contract also travels with the data. The recorder writes it into each
bag's metadata, and the porter writes the contract it was given into the
dataset (LeRobot's writer puts it at `meta/rosetta_contract.yaml`). A
checkpoint can carry it too: `rosetta-lerobot-train` copies it next to the
weights, and `policy_runner_node` started without a contract path runs on
that copy. That is as far as Rosetta goes. Where a checkpoint's training
data lives is the framework's business, so Rosetta never follows a
checkpoint back to its dataset, and a checkpoint from the Hub takes an
explicit contract path.

## Robots, data and policies

Three kinds of package plug into the core package `rosetta`. A robot
interface turns a robot's middleware into frames. A dataset backend turns
frames into training data, or reads training data back as frames. A policy
model turns an observation into actions, for the runner that drives the live
robot. Core imports none of them.

```text
robot ── middleware ── Rosetta ─┬─ data ───── dataset  (LeRobot, Rerun)
         (ROS 2)                └─ policies ─ policy   (LeRobot)
```

Data and policies are separate because they are separate choices. A LeRobot
policy can train from a LeRobot dataset that `rosetta_port` wrote, or from
`.rrd` recordings that `rerun_rosetta` reads straight off a Rerun catalog
server, with no dataset written at all. If one package had to provide both
halves, Rerun would need a policy model it has no use for, and porting to a
LeRobot dataset would pull in torch and LeRobot's inference code. So LeRobot
ships two packages: `lerobot_dataset_rosetta` writes its dataset format and
`lerobot_rosetta` runs its models. LeRobot is a framework, not a policy: its
one model serves every policy type LeRobot's `PolicyRunner` accepts, read
from the checkpoint it loads.

The same three names organize the code and the repository:
`rosetta.robots` and `robots/<middleware>/`, `rosetta.data` and
`data/<format>/`, `rosetta.policies` and `policies/<framework>/`.
`robots/<middleware>/` holds a middleware's robot interface and the
packages that come with it, such as the ROS 2 nodes and message
definitions. `policies/<framework>/` holds everything for running that
framework live on a Rosetta robot: its policy model, a policy runner if it
needs one of its own, and the plugins its own tools load to drive the robot. So `policies/lerobot/`
also holds LeRobot's `Robot` and `Teleoperator` plugins. Neither provides a
robot interface. They expose a Rosetta robot to LeRobot's command-line tools
and its teleoperation tools.

A robot interface such as `rosetta_ros` registers under
`rosetta.robot_interfaces`, named after the `robot_interface` value contracts
use. Loading a contract asks that interface which message types exist, which
timelines each carries and whether a `qos` parses, so a contract for an
interface that isn't installed fails to load. A dataset writer registers
under `rosetta.dataset_writers`, a policy runner under
`rosetta.policy_runners` and a policy model under `rosetta.policy_models`.
Under ROS 2, `rosetta_port` hands frames to a writer offline,
`policy_runner_node` hands them to a runner live, and `inference_node` hands
inference requests to a model, each looking it up by name. Core registers one
runner itself, `chunk`, and it is the one most frameworks need: it plays the
chunks any model answers with, so a framework ships a model and no runner.

The packages stay apart. `rosetta_ros` never imports a framework, and no
data or policy package imports ROS. When a framework hosts the run itself, as
LeRobot's own command-line tools do with the LeRobot `Robot` plugin, the
plugin opens the robot through the contract's robot interface
(`RobotInterface.connect`) and gets the same `FrameIO` a ROS host would hand
a policy runner. When a reader decodes recordings itself, as `rerun_rosetta`
does, it knows how each interface's recordings are laid out (a
`rerun_rosetta.layouts` entry point, with `ros2`'s built in) and decodes
them with the codecs that interface registered. Running a `ros2` contract still needs
`rosetta_ros` installed, because loading the contract asks it.

Inside core the same rule holds as layers. Base modules (errors, plugin
loading, the codec and operator registries) sit under the contract, the
contract sits under frames, and `rosetta.robots`, `rosetta.data` and
`rosetta.policies` sit on top, importing the lower layers and never each other.
A test, `rosetta/test/test_layering.py`, reads every core import and fails on
one that points up a layer, crosses between the three, or closes a cycle.

Entry points extend this. `rosetta.robot_interfaces` adds a middleware,
`rosetta.codecs` adds message types, `rosetta.operators` adds value
transforms, `rosetta.dataset_writers` adds a dataset format,
`rosetta.frame_readers` adds a recording format to train from,
`rosetta.policy_runners` adds a policy framework, and
`rosetta.policy_models` adds a framework's models to `inference_node`. A contract names its robot
interface, message types and operators but never a dataset format or a
framework.

A frame's arrays are numpy, with one exception: a value a transport
delivered in device memory. A ROS 2 Lyrical image or `ExperimentalTensor`
from a CUDA publisher arrives that way when the policy runner's
`buffer_backends` asks for it and the stream's decoder and operators handle
device memory. The value stays on its device through decode and `resize`, and
Rosetta reads it only through DLPack, so core never imports its array
library. Where it goes next is the policy runner's call, the same as
moving data to the model's device always was. The chunk runner sends each
observation to its inference node, and the request carries images in host
memory, so each contract-sized image is copied to the host once per request.
The LeRobot model takes features in device memory too: LeRobot's
`PolicyRunner` reads numpy only, so `lerobot_rosetta` overrides the one step
of it that converts the observation to tensors.

The split follows one rule. The host owns the wires: it watches
observations in, replies back and actions out, and declares a parameter for
each. Core owns the rules: what a frame is, when a run is warm, when to ask
for the next chunk, what to publish when the policy goes quiet. A plugin
owns its format or its framework and nothing else. When a rule turns up in
a host or a plugin, it moves.

## The runner and the inference node

A policy runs as two nodes. `policy_runner_node` owns the robot
side: the contract, the observation subscriptions, the frames, the
`run_policy` action, the safety commands and the action topics.
`inference_node` owns the model and nothing else. It loads a checkpoint, takes
an observation, and answers with a chunk of actions. It has no contract, so
the split follows the line the contract already draws: the contract keeps the
robot side the same, and the checkpoint keeps the model side the same.

Giving each node one job is what lets the model move. It can run on
whichever machine has the GPU, as long as it's in the same ROS 2 graph, with
no code change. Each node has its own lifecycle, parameters and logs, and a
launch file starts both. A reward classifier is the same pair: core's
`classifier` runner, which publishes one reward per tick on the contract's
rewards, and an inference node holding the classifier.

The two talk over a pair of topics, a request and a reply, rather than an
action or a service. A prediction takes tens to hundreds of milliseconds, and
a service or action callback would hold the inference node's executor for
all of it, so a lifecycle transition or a parameter read waits behind the
model. Over topics, the subscription only keeps the newest request, and a
worker thread of the node's own runs the model off the executor. Topics are
also what `ros2 topic echo` and a bag can see. Every array crosses as a copy
in host memory. Carrying device memory between processes without a copy
needs rosidl buffer backends, and is future work.

Scheduling is the robot side's job, and the robot side imports no
framework. The runner, core's `ChunkPolicyRunner`, decides when to ask for
the next chunk, where a chunk joins the queue, and when a run has to stop
because replies or observations are too late. Those rules are Rosetta's
own and fit in a few hundred lines of numpy: a chunk is planned from an
observation some ticks old, so its first rows are dropped and the rest
replaces the plan, and a queue that runs dry holds the robot until a chunk
planned from a robot that has stopped arrives. Its settings are
`chunk.refill_seconds` and `chunk.starvation_grace_s`. Each request carries
the actions the robot is still going to play, so a model that supports
real-time chunking can continue them, and the runner needs to know nothing
about it. Only the inference node imports the framework:
for LeRobot it uses LeRobot's `PolicyRunner` to turn an observation into a
chunk. That is what lets a ROS 2 machine run the robot
side with `rosetta` and `rosetta_ros` alone, and what makes a second
framework cost one policy model rather than a second runner. LeRobot's own
remote inference has a protocol that admits one robot and checks that it
and the model agree on feature names and units. Here the contract fixes the
features on both sides, and a launch file gives each runner its own
inference node.

## Port first, or read while training

Training data can take the contract at two times. A dataset writer applies
it once, at port time: `rosetta_port` decodes, selects, transforms and
resamples every bag and writes the result, and LeRobot's `lerobot-train`
reads finished files. By the time training runs, every contract decision is
baked into them, and Rosetta isn't in the training process at all. A
dataset reader applies it at training time instead: it reads the
recordings and serves contract frames as the trainer asks for them. Change
the contract and the next run sees it, with nothing to port again.

Training itself stays the framework's either way. The optimizer, the loss,
normalization and checkpoints belong to LeRobot, and a contract stops at the
data ([Where the contract stops](#where-the-contract-stops)). What changes is how the framework meets
Rosetta. With a writer they meet at a file format. With a reader they meet
inside the training process, at the framework's dataset API: for LeRobot,
the windows each policy's config asks for, `<key>_is_pad` at episode edges,
the task string and the dataset metadata.

That meeting is split in two so it scales. A reader (`rosetta.data.readers.FrameReader`)
knows its storage and no framework: `rerun_rosetta`'s `RerunReader` reads a
Rerun catalog, applying the contract's episode plan from core and leaving
the sampling grid to Rerun's dataloader (whose whole-nanosecond step differs
from the porter's exact grid at some rates; its README says by how much). A view knows one framework's dataset API and no
storage: `lerobot_dataset_rosetta.view.LeRobotView` serves any reader to
LeRobot, and `rosetta-lerobot-train` hands it to `lerobot-train`. A new
storage needs one reader and a new framework one view, not one of each per
pair. Readers register under `rosetta.frame_readers` and take options (where
the recordings are), so `rosetta-lerobot-train --rosetta.reader=rerun` picks
one by name.

Not every framework needs a view. starVLA trains from LeRobot-format
datasets through its own loaders, so a writer (early binding) fits it. A
checkpoint trained through a reader has no dataset to point back to, so
`rosetta-lerobot-train` stores the contract in the checkpoint itself, where
the chunk runner looks first.

## One numeric key on the live path

The porter writes one dataset feature per contract key. LeRobot's live path
does not: its feature builder produces one `observation.state` for all numeric
observations and one `action` for all actions. A contract with two numeric
observation keys, or two action keys, ports and trains fine, then fails when
the robot connects.

Rosetta checks this where LeRobot's live path is involved, in the `Robot`
plugin's `connect()`. The same check refuses a numeric stream without
`select`, because the live path names its features after the selected
fields. The contract loader doesn't check it, since the contract isn't tied
to LeRobot. If you hit the limit, merge the streams into one multi-source key.

The policy runner doesn't share the limit. It sends each contract key to the
inference node as its own feature, the way the porter wrote it, so a
checkpoint trained on several numeric keys gets them all. It still needs one
action key, because a chunk is one action vector per step.

## Unstamped messages

A message aligned on `header` with a stamp of `(0, 0)` is dropped. Rosetta
doesn't fill in the arrival time. If it did, a driver that forgets to stamp
would look fine in a dataset and behave differently live. The drop is logged
once, and so is recovery. A message honestly stamped at the epoch is lost
too.
