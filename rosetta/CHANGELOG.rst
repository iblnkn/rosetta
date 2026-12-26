^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
Changes since 0.2.0, in today's names. ``rosetta`` is now the core alone: it
imports no robot middleware and no learning framework, and depends only on
``numpy`` and ``pyyaml``. The ROS 2 code is the new ``rosetta_ros`` package
and the human-in-the-loop manager the new ``rosetta_ros_hil``; their changes
since 0.2.0 are in their own changelogs, as are ``rosetta_interfaces``'.

* **Breaking: a frame holds the observations at its tick and everything else
  at the next one.** ``EpisodePlan.ticks_after`` is the rule. A frame's action
  was the command in force at the observation's own tick, sent before the robot
  was in that state, and the ``chunk`` runner plays the answer to an
  observation from the tick after it. So a policy acted a tick later than it
  was shown. Rewards, signals, info and teleop keys move with the action.
  Port recordings again before training: a dataset ported earlier pairs them
  the old way. A checkpoint trained on one runs as it did.
* A key written beside a YAML merge key (``qos: {<<: *base, depth: 50}``)
  overrides the merged one, as YAML specifies. The duplicate-key check
  counted the two as a duplicate and refused the contract.
* A contract with a non-string key (``1:``) is a ``ContractValidationError``
  naming the key, not a ``TypeError``.
* An ``apply`` operator that refuses its arguments names the entry and the
  operator's place in the list: ``'action' apply[0] clamp: ...``.
* **Breaking: an integer or ``bool`` ``dtype`` over a decoder that returns
  floats is a ``ContractValidationError`` at load.** The cast truncated and
  wrapped every value with nothing to say so: joint angles stored as
  ``uint8`` turned -99.06 degrees into 157, in the dataset and in what the
  runner sent the model. An integer decoder's values may still be stored as
  any numeric dtype, so ``std_msgs/msg/Int8`` as ``bool`` loads as before.
* **Breaking: ``InferenceLink`` has a ``cancel(session_id)`` member.** It
  ends a session: that session's ``infer()`` calls waiting now, and any it
  sends later, raise ``InterruptedError``. The ``chunk`` and ``classifier``
  runners call it from ``request_stop``, so a stopped run ends at once. The
  ``chunk`` runner waited up to 2 s for a reply it would drop, with the
  robot unsecured and the watchdog logging ``Action timeout``, and the
  ``classifier`` runner up to ``inference_timeout_s``. A link of your own
  needs the member.
* **Breaking: ``hold`` sends nothing before the first command.** It sent
  zeros, so a run that ended before its first action drove a
  position-controlled arm to its zero pose. The controller now keeps the
  setpoint it had.
* **Breaking: a value has one name.** ``register_decoder`` and
  ``register_encoder`` take ``canonical=``, a function giving each ``select``
  entry its message type's one spelling (``codecs.CANONICAL``, one per type
  whichever codec gave it), and contract load applies it. Feature
  names, groups and dataset ``names`` use that spelling, so a contract that
  wrote a bare or plural selector (``j1``, ``positions.j1``) records
  ``position.j1`` now. Two entries that are one value, and an entry the codec
  can't read, fail load. A channel with a custom decoder or encoder keeps its
  names as written.
* **Breaking: the ROS 2 code moved to ``rosetta_ros``.**
  ``rosetta.robots.ros2.X`` is ``rosetta_ros.X`` (the modules renamed on the
  way are listed in ``rosetta_ros``'s changelog), and the launch files,
  params, example contracts and executables moved with it
  (``ros2 launch rosetta_ros ...``, ``ros2 run rosetta_ros rosetta_port``).
  ``hil_episode_manager_node``, ``hil_launch.py`` and ``so_101_hil.yaml`` are in
  ``rosetta_ros_hil``.
* **Breaking: three seams, and core in layers.** Core's modules sit in
  layers: base modules, then ``rosetta.contract``, then ``rosetta.frames``,
  then the seams ``rosetta.robots``, ``rosetta.data`` and
  ``rosetta.policies``, which never import each other.
  ``test/test_layering.py`` fails on an import that points up a layer,
  crosses seams or closes a cycle. Entry-point group names are unchanged, so
  registered plugins keep loading.
* **Breaking: a declared public Python API.** The public modules and the
  names in each one's ``__all__`` are listed in
  ``docs/reference/python-api.md`` and pinned by ``test/test_public_api.py``;
  every other module is internal. A package's ``__init__`` imports nothing,
  so each name has one import path, the module that defines it. Imports that
  moved since 0.2.0:

  - ``DatasetWriter``: ``rosetta.data.protocols``.
    ``load_dataset_writer``, ``available_dataset_writers`` and
    ``DATASET_WRITER_GROUP``: ``rosetta.data.registry``.
  - ``PolicyRunner``, ``RunnerFeedback`` and ``RunnerResult``:
    ``rosetta.policies.protocols``. ``load_policy_runner``,
    ``available_policy_runners`` and ``POLICY_RUNNER_GROUP``:
    ``rosetta.policies.registry``. ``NodeLike`` is removed (see
    ``RunnerHost`` below).
  - ``rosetta.contract.errors``: ``rosetta.errors``.
    ``rosetta.contract.plugins``: ``rosetta.plugins``.
    ``rosetta.contract.operators``: ``rosetta.operators``.
  - The codec registry (``register_decoder``, ``register_encoder``,
    ``has_decoder``, ``has_encoder``, ``DecoderFn``, ``EncoderFn``,
    ``SUPPORTED_NUMERIC_DTYPES``, ``CODEC_ENTRY_POINT_GROUP``) from
    ``rosetta.frames.codecs``: ``rosetta.codecs``.
    ``rosetta.frames.codecs.discover_codecs``:
    ``rosetta.contract.robot_interface.discover_codecs``.
  - ``rosetta.frames.naming``: ``rosetta.contract.naming``, which keeps
    ``IMAGE_KEY_PREFIX`` only. ``camera_name`` and ``sanitize_field_name``
    had no caller and are removed.
  - ``rosetta.robots.registry``: removed. ``load_robot_interface`` is in
    ``rosetta.robots.protocols``; ``ROBOT_INTERFACE_GROUP`` and
    ``available_robot_interfaces`` are in ``rosetta.contract.robot_interface``.
  - ``FrameLayout.lerobot_features()``: ``FrameLayout.features()``.
    ``rosetta.frames.layout.build_feature`` is removed.
  - ``LEROBOT_CONTRACT_SIDECAR_PATH``: ``lerobot_dataset_rosetta.sidecar``.
    ``find_contract_for_pretrained``, ``resolve_repo_file`` and
    ``scan_inline_codec_paths`` are removed with their Hub lookups:
    ``rosetta.contract.sidecar.checkpoint_contract(pretrained)`` returns the
    ``rosetta_contract.yaml`` in a local checkpoint directory, or ``None``.
  - ``write_dataset``, from the bag porter: ``rosetta.data.porting``. It
    drives a ``DatasetWriter`` over episodes of frames from any source, with
    per-episode failure isolation.

* **Robot interfaces are plugins.** A contract's ``robot_interface`` names a
  class registered under ``rosetta.robot_interfaces``. Contract loading asks
  it the ``rosetta.contract.robot_interface.ContractInterface`` questions
  (message types, timelines, qos) and has it register its built-in codecs.
  ``rosetta.robots.protocols.RobotInterface`` adds ``connect``, for a
  framework that hosts a run itself, and ``load_robot_interface`` checks for
  it. Breaking: a contract for an interface that isn't installed no longer
  loads; before, the checks were skipped when ROS wasn't installed.
* **Breaking: ``PolicyRunner.setup(host, contract)``** takes a
  ``RunnerHost`` (``declare``, ``get``, ``logger``, ``inference_link``)
  instead of an rclpy node, so a runner imports no ROS. A runner whose output
  is the contract's rewards declares ``output = "rewards"``, and the host
  publishes that section in place of the actions.
* **Policy models and inference.** ``rosetta.policies.protocols.PolicyModel``
  is a model a host runs on its own, registered under
  ``rosetta.policy_models`` and loaded with ``load_policy_model``. A runner
  reaches one through ``RunnerHost.inference_link``, an ``InferenceLink``
  whose ``infer(request)`` sends an ``InferenceRequest`` and returns the
  ``InferenceReply`` (``rosetta.policies.inference``). The link owns its
  reply timeout, which the host sets. The request carries the robot's plan
  (``Plan``: the reply still playing, how far it had got at the request's
  observation, its rest from there, and how many rows will have played when
  the reply lands), in robot units, for a model that continues it. The
  reply's row 0 lines up with the plan's. ``rosetta.policies.link_io`` is
  what a runner sends its model and accepts back.
* **A source can be grouped.** ``group`` on a source names its slice of the
  key: the prefix of its feature names (in place of the one derived from
  the topic), and the part a framework that cuts the vector into parts
  sees. A key's sources are all grouped or none, under distinct names. One
  topic can feed two groups of a key by appearing twice with different
  ``select``. An image key's source and a teleop source take no group, and
  the ``rewards`` section's sources follow the rules together, since a
  reward-publishing runner sends them as one key. ``KeyLayout.groups()``
  gives every key's parts as ``Group(name, start, end, kind, names)``, each
  name an identifier: the declared group, else the derived namespace, else
  the key's last segment.
* ``rosetta.frames.layout.key_correspondence`` says whether one key's values
  are another's quantities in the same units, as a relative-action policy
  pairs action with state. Grouped keys pair by group: each group of the
  second key with the first key's group of the same name, which must have
  its width, units and dtype; a group of the first key with no namesake is
  fine. Names that differ within a pair are a warning, so a position facing
  an effort shows. ``by_position=True`` is for a consumer that subtracts by
  index: a pair must then also sit at one offset. Ungrouped keys pair
  position by position. Units are the pair's ``apply``, and the messages
  say so. ``relative_action_correspondence(layout, absolute=, by_position=)``
  runs it on a contract's ``action`` against its ``observation.state``,
  leaving out the positions a framework keeps absolute, and names either key
  when the contract lacks it.
* ``FrameReader.read`` takes ``keys=`` to read only some keys of each
  sample. Breaking: a frame reader must accept ``keys``.
* **A runner knows the model it drives.** ``PolicyModel.capabilities()`` and
  ``InferenceLink.capabilities()`` give a ``ModelCapabilities``
  (``rosetta.policies.inference``): observation frames, the steps of each
  chunk the robot plays, the text of the contract it was trained on, and a
  description. At run start both runners log it and refuse a model that asks
  for more than one observation frame or was trained on other frames
  (``rosetta.policies.link_io.check_model``). The chunk runner warns when
  ``chunk.refill_seconds`` is as long as a chunk plays. The trained contract
  is parsed without importing its inline codecs
  (``parse_contract(..., import_codecs=False)``), since it comes from the
  model's side. Breaking: a policy model must implement ``capabilities()``.
* **A model trained on other values shows.** ``check_model`` logs where the
  running contract names the values otherwise than the trained one:
  ``frame_name_changes(trained, running)`` in ``rosetta.contract.sidecar``,
  one line per key, so a model trained on positions shows on a contract that
  gives efforts. Names carry their group or derived prefix, so a part
  renamed or two parts swapped show too.
* ``rosetta.policies.protocols.ModelHost`` is what a policy model gets from
  its host: ``declare``, ``get`` and ``logger``. ``RunnerHost`` is a
  ``ModelHost`` with ``inference_link``. ``PolicyModel.setup`` takes a
  ``ModelHost``.
* ``RunnerFeedback.inference_s`` is how long the last request to the model
  took to answer.
* A reply to a request that a hold dropped counts toward the round trip
  that sets when the next chunk is asked for.
* ``rosetta.contract.sidecar.contract_digest`` hashes a contract file's values
  (formatting, comments and ``x-*`` keys don't change it), and
  ``frame_digest`` hashes what a policy sees from a contract: the fps and each
  stream's key, dtype, shape and ``apply``, not its channel, select names or
  alignment.
* **An action frame may carry what comes next.** ``FrameIO.publish_frame``
  takes ``(n, dim)`` rows, the action playing now and the ones planned after
  it, and the chunk runner publishes its queue that way each tick
  (``ChunkScheduler.pop`` returns it). An encoder registered with
  ``rows=True`` gets every row, so a trajectory controller plays the chunk on
  its own clock; every other encoder gets the action playing now. A decoder
  may return ``rosetta.codecs.Timed`` for a message that carries values in
  time (``Timed.on_ticks`` puts its schedule on the tick grid an encoder
  writes), and ``StreamBuffer`` serves each tick the row in force, so such a
  recording ports to the action playing at each tick.
* **The chunk runner is core's.** ``rosetta.policies.chunk_runner.ChunkPolicyRunner``,
  registered as ``chunk``, plays action chunks from a model behind an
  ``InferenceLink``, for any framework whose model answers an
  ``InferenceRequest``. ``rosetta.policies.chunking.ChunkScheduler`` decides
  when to ask for a chunk, drops the rows of a delivered chunk that already
  played and replaces the plan with the rest, opens each request with the
  plan it carries (``ChunkRequest.plan``), holds the robot when the queue
  runs dry, and ends the run when the hold outlasts its grace, in numpy on an
  injectable clock. Its settings are ``chunk.refill_seconds`` and
  ``chunk.starvation_grace_s``. It counts on the robot's clock, so a paused
  simulator pauses the hold grace; only the reply timeout is wall time. A
  request that fails for any other reason ends the run naming it. So a
  ROS 2 machine runs the robot side of a policy with ``rosetta`` and
  ``rosetta_ros`` alone.
* **The task follows the contract live, as it does when porting.** A frame
  carries ``task`` once one of the contract's task channels delivers a
  string (``FrameIO.sample_frame``), and the chunk and classifier runners
  send ``TaskSource``'s task on each request: the run's own task until then.
  ``TaskSource.take`` reads a task-topic message and warns once per topic
  about one with no string ``data``, for the porter and the live bridge
  alike, and ``TaskSource.clear`` forgets the topic's task.
* **Language and questions.** ``ModelCapabilities.query_kinds`` names the
  questions a model answers, in its own words. ``InferenceRequest`` gains
  ``query_kind`` and ``query_text``; ``rosetta.policies.protocols.AnswersQueries``
  is a runner that can ask its model during a run, and ``ChunkPolicyRunner``
  is one. It refuses a kind the model doesn't list without asking it, and
  answers every question exactly once, a question that reaches a run as it
  ends included. A question goes out between chunks, never beside one, and
  never moves the robot; ``link_io.check_answer`` refuses a reply that
  doesn't answer it.
  A reply carries the text the model predicted beside its actions,
  ``InferenceReply.language``, by annotation style, and
  ``RunnerFeedback.language`` is the text the model last predicted.
* **The classifier is its own runner.**
  ``rosetta.policies.classifier_runner.ClassifierRunner``, registered as
  ``classifier``, publishes one reward per tick on the contract's rewards and
  refuses a model that answers with a chunk.
* **Frame readers.** ``rosetta.data.readers.FrameReader`` applies the contract
  at training time. It serves samples from recordings by index, with the
  windows a trainer asks for (``Windows``), ``<key>_is_pad``, and task and
  index columns, so a framework can train on recordings without porting them.
  ``StreamingFrameReader`` adds ``stream(seed, epoch, worker)`` for a reader
  that reads faster in an order of its own. ``ReaderInfo`` describes a
  reader's episodes. Readers register under ``rosetta.frame_readers`` and load
  with ``rosetta.data.registry.load_frame_reader(name, **options)``, or
  ``frame_reader_class(name)`` for the class.
* **Normalization statistics.** ``rosetta.data.stats`` computes exact stats
  over contract frames (``count``, ``mean``, ``std``, ``min``, ``max`` and
  quantiles), per episode with ``sufficient_statistics`` and combined with
  ``merge_stats``.
* **The rules of an episode are core's.** ``rosetta.frames.recording`` holds
  the ``EpisodePlan`` a contract declares (recorded and policy streams, the
  warmup keys, the keys warned about when silent, the task topics, and what
  an unrecorded stream does), the warmup gate ``warmed_up``, the exact
  ``TickGrid``, ``episode_frame`` with its markers and task, ``TaskSource``,
  and ``recording_task``, which reads a recording's task under
  ``TASK_KEY`` (``rosetta.task``).
  ``rosetta.frames.ingest.StreamIngest`` (``rosetta.robots.ros2.ingest``
  before) takes the interface's timestamp extractor, which a source that
  only decodes leaves out. The porter, the live bridge and ``rerun_rosetta``
  all apply them.
* **Frames.** ``rosetta.frames.safety.safety_command`` is the one reading of a
  channel's ``safety``. ``rosetta.frames.pacing.Ticks`` paces a loop at the
  contract's fps on the robot's clock, simulated or not. ``frames.resample``
  is public, and ``StreamBuffer.push`` takes ``received_ns`` and keeps it as
  ``last_received``, whatever the sample's stamp, so an interface can tell
  how long a stream has been silent.
* **``FrameIO`` is what a policy runner needs and nothing else.** It gains
  ``clock``, a ``RobotClock`` that says whether the robot runs on a
  simulator's clock, and ``reset_state`` moves to the new ``Connection``
  (a ``FrameIO`` plus ``events``, ``reset_state`` and ``close``), which
  ``RobotInterface.connect`` opens for a framework that hosts a run.
* **Depth images.** An image key with ``dtype: depth`` is a ``(h, w, 1)``
  float32 depth map in metres; its source declares ``range: [min, max]`` in
  metres. Statistics bin a depth key on its range over 65536 bins
  (``image_histogram``, ``image_levels``, ``DEPTH_LEVELS``), leaving out
  pixels with no return.
  ``rosetta.contract.specs.IMAGE_DTYPES`` names each image dtype's pixel dtype
  and channel count.
* ``StreamSpec.is_depth`` and ``depth_range``, and ``KeyLayout.depth_range``,
  say whether a stream or key is a depth image and give its range. A depth
  key with no return in any pixel of any frame fails statistics naming the
  key, instead of an ``IndexError``.
* **Breaking: teleop event names are open.** Core accepts any name in
  ``teleop.events.select``, and ``TELEOP_EVENT_NAMES`` is removed. Each
  consumer acts on the names it knows.
* **Fixed: teleop columns are named like the source they drive.** A teleop
  input or feedback aimed at one source of a multi-source entry takes that
  source's namespace (e.g. ``arm.``), so leader-side names match the robot's.
  This changes the recorded ``teleop.input.*``/``teleop.feedback.*`` feature
  names for such contracts.
* Breaking: ``RunnerFeedback.status`` is removed, with the ROS feedback field
  it filled.
* Registry lookups such as ``has_decoder`` no longer run codec discovery;
  loading a contract still does. A missing plugin reads
  ``No dataset writer 'x' registered under entry-point group ...`` (or policy
  runner, policy model, frame reader, robot interface) instead of
  ``No framework 'x'``.
* Core's docstrings say "message" and "dataset dtype" where they said "ROS
  message" and "LeRobot dtype": the vocabulary is LeRobot-compatible by
  choice, and the codecs take any interface's messages.

0.2.0 (2026-07-24)
------------------
* **Breaking: new contract schema.** Sections are mappings keyed by frame key,
  not lists of entries. ``key``/``topic``/``type``/``selector``/``publish``
  are replaced by ``channel`` (``topic``, ``type``, ``qos``, ``safety``),
  ``align`` (``strategy``, ``timeline``), ``select``, and ``apply``. Contracts
  written against 0.1.0 do not load.
* **Breaking: package split into framework-agnostic core plus adapters.**
  ``rosetta.contract``, ``rosetta.frames``, and ``rosetta.policies`` never
  import ``rclpy`` or take ``*_msgs`` types; ROS 2 integration lives under
  ``rosetta.robots.ros2``.
* **Breaking: the LeRobot backend moved out** to the ``lerobot_rosetta``
  package. ``rosetta`` core imports no ML framework; dataset writers and policy
  runners are discovered through the ``rosetta.dataset_writers`` and
  ``rosetta.policy_runners`` entry-point groups.
* **Breaking: nodes and launch files renamed.** ``rosetta_client_node`` is now
  ``policy_runner_node`` (``rosetta_client_launch.py`` →
  ``policy_runner_launch.py``), and ``rosetta_hil_launch.py`` is now
  ``hil_launch.py``. Executables moved to
  ``rosetta.robots.ros2.nodes.*``; bag conversion is the ``rosetta_port`` CLI.
* **Breaking: build type changed** from ``ament_cmake`` to ``ament_python``.
* **Breaking:** ``max_duration_s`` moved from the contract to a ROS parameter
  and now defaults to no limit.
* Record raw, decode late: episodes are recorded as raw rosbag2 messages with
  the exact contract text embedded in bag metadata, so recordings survive
  contract evolution. Decoding happens at port or inference time.
* One ingest path shared by the live bridge and the offline porter, enforced
  frame-for-frame by ``test_bag_live_parity.py``.
* Operators gained invertibility tiers (forward-only, bidirectional, bijective)
  with round-trip gates, so a non-invertible transform on an action is refused
  at contract load.
* Operators and codecs are open registries via the ``rosetta.operators`` and
  ``rosetta.codecs`` entry-point groups.
* The contract travels: bags and datasets embed the contract text, and
  deployment resolves it from the checkpoint's training dataset when
  ``contract_path`` is empty.
* Recording is one stream per camera, pinned by the contract or a whitelist,
  otherwise preferring the compressed topic.
* The rosbag2 storage plugin is selectable as a launch argument.
* Contract validation is fully load-time in three layers (shape, timeline
  attestation, codec/operator resolvability); nothing downstream re-validates.
* Documentation rebuilt as a Diátaxis Sphinx site under ``doc/``, published to
  https://iblnkn.github.io/rosetta/ and via ``rosdoc2.yaml``.
* Declared ``tf2_msgs`` and ``rosgraph_msgs``, which are referenced by type
  string (bundled contracts and the recorder's ``/clock`` topic) rather than
  imported, so rosdep could not resolve them.
* CI moved to ``industrial_ci``; test isolation fixed for ``rclpy``.

0.1.0
-----
* Initial version. Never tagged or released.
