# Glossary

Terms as Rosetta and its docs use them, in alphabetical order.

Adjunct
: A channel the recorder records to the bag and nothing decodes, such as
  `/tf`. Declared under `adjunct` in the contract.

Align
: How a stream's samples land on ticks: the strategy `hold`, `asof` or `drop`,
  on a named timeline. Required on every source.

Apply
: The ordered list of operators run on a source's values: front to back when
  decoding, back to front through the inverses when encoding.

Channel
: The `channel` block of a source: topic, message type, QoS, and the codec
  and safety settings for that topic.

Codec
: A decoder (message to array) or an encoder (array to message), registered
  for one message type. The built-in codecs come with the robot interface.

Contract
: One YAML file per robot declaring every frame key, its sources, and how
  each source is aligned, selected and transformed. The same file drives
  recording, porting and deployment.

Dataset backend
: A package that writes frames as training data, or reads training data back
  as frames. `lerobot_dataset_rosetta` writes LeRobot datasets.
  `rerun_rosetta` reads `.rrd` recordings. Lives under `data/` and plugs into
  `rosetta.data`.

Dataset writer
: A class that writes ported frames in one dataset format, registered under
  `rosetta.dataset_writers`. `rosetta_port --format` picks it. `lerobot`
  comes from `lerobot_dataset_rosetta`.

Episode
: One recorded demonstration. One bag directory, and one episode in the
  ported dataset.

Frame
: The observations at one tick and the action and other keys at the next, as a
  flat `{key: value}` mapping. A live frame holds observations only. LeRobot calls it a frame too (one row of a dataset). It is not a
  tf coordinate frame.

Frame key
: The name of one entry in a frame, such as `observation.state` or `action`.
  LeRobot calls it a feature.

Operator
: A named transform an `apply` list can use, such as `rad2deg`, `clamp` or
  `resize`. Each has a forward direction and possibly an inverse.

Plugin
: A class or module that an installed package registers under an entry-point
  group, so Rosetta loads it by name without importing the package. The
  groups are listed under [Entry-point groups](packages.md#entry-point-groups).
  LeRobot has plugins of its own: `lerobot_robot_rosetta` and
  `lerobot_teleoperator_rosetta` are LeRobot plugins, which LeRobot finds by
  their package-name prefix.

Policy model
: A class that turns one observation into a chunk of actions, registered
  under `rosetta.policy_models` and hosted by `inference_node`. `lerobot`
  comes from `lerobot_rosetta`.

Policy runner
: A class that runs a policy against live frames, registered under
  `rosetta.policy_runners`. `chunk`, from `rosetta`, plays the chunks a
  policy model answers with, for any framework. Also the node that hosts it,
  `policy_runner_node` (node name `policy_runner`).

Port
: To turn bags into a training dataset through a contract, with
  `rosetta_port`.

Robot interface
: The package that binds Rosetta to a robot middleware, named by
  `robot_interface` in a contract. `ros2` comes from `rosetta_ros`. Unrelated
  to `rosetta_interfaces`, the ROS 2 package of Rosetta's action, message and
  service definitions.

Safety
: What an action channel publishes when actions stop or the node
  deactivates: `none`, `zeros` or `hold`.

Seam
: One of the three extension points of core: `rosetta.robots` (robot
  interfaces), `rosetta.data` (dataset backends) and `rosetta.policies`
  (policy runners and models). Each holds the protocols its plugins implement
  and the functions that load them by name. The seams import core's lower
  layers and never each other.

Select
: Which values a source takes from each message, in which order. It also
  sets the source's width.

Sidecar
: The copy of the contract stored with a dataset,
  `meta/rosetta_contract.yaml` in a LeRobot dataset, or with a checkpoint,
  `rosetta_contract.yaml` next to the weights.

Source
: One channel feeding a frame key, with its align, select, apply and kind. A
  key with several sources is a multi-source key.

Stream
: The messages on one topic, each arriving on its own clock. What a ROS 2
  robot publishes.

Teleop
: The contract section for a human device: `input` drives action topics,
  `events` maps buttons to named events, `feedback` sends observations back
  to the device.

Tick
: One point on the frame clock. Ticks are `1 / fps` apart.

Timeline
: A named timestamp a channel provides. In `ros2`, every type has `receive`
  (arrival time), and a type with a `std_msgs/Header` field named `header`
  also has `header`.

Warmup
: The interval before every observation source has delivered a sample.
  Porting skips ticks during warmup.

Watchdog
: The live check that publishes each action channel's safety action after
  more than two frame periods without a published action frame.
