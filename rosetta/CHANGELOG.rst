^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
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
* **Breaking: a declared public Python API.** The public modules and the
  names in each one's ``__all__`` are listed in
  ``docs/reference/python-api.md`` and pinned by ``test/test_public_api.py``;
  every other module is internal.
* **Breaking: three seams, and core in layers.** ``rosetta.policies`` held
  both the offline ``DatasetWriter`` and the live ``PolicyRunner``. The writer
  is now ``rosetta.data``. Core's modules sit in layers (base, contract,
  frames, then the robots, data and policies seams, which never import each
  other), and ``test/test_layering.py`` fails on an import that points up a
  layer, crosses seams or closes a cycle. Entry-point group names are
  unchanged, so registered plugins keep loading; imports move:

  - ``DatasetWriter``: ``rosetta.data.protocols``.
    ``load_dataset_writer``, ``available_dataset_writers`` and
    ``DATASET_WRITER_GROUP``: ``rosetta.data.registry``.
  - ``rosetta.contract.errors``: ``rosetta.errors``
  - ``rosetta.contract.plugins``: ``rosetta.plugins`` (now public)
  - ``rosetta.contract.operators``: ``rosetta.operators``
  - ``rosetta.frames.arrays``: ``rosetta.arrays``
  - ``register_decoder``, ``register_encoder``, ``DecoderFn``, ``EncoderFn``,
    ``SUPPORTED_NUMERIC_DTYPES`` and ``CODEC_ENTRY_POINT_GROUP`` from
    ``rosetta.frames.codecs``: ``rosetta.codecs``
  - ``rosetta.frames.codecs.discover_codecs``:
    ``rosetta.contract.robot_interface.discover_codecs``.
  - ``rosetta.frames.naming``: ``rosetta.contract.naming``, which keeps
    ``IMAGE_KEY_PREFIX`` only. ``camera_name`` and ``sanitize_field_name``
    had no caller and are removed.
  - ``rosetta.robots.registry``: removed. ``load_robot_interface`` is in
    ``rosetta.robots.protocols``; ``ROBOT_INTERFACE_GROUP`` and
    ``available_robot_interfaces`` are in ``rosetta.contract.robot_interface``.
  - ``FrameLayout.lerobot_features()``: ``FrameLayout.features()``
  - ``rosetta.frames.layout.build_feature``: removed
  - ``LEROBOT_CONTRACT_SIDECAR_PATH`` from ``rosetta.contract.sidecar``:
    ``lerobot_dataset_rosetta.sidecar``.
    ``find_contract_for_pretrained``, ``resolve_repo_file`` and
    ``scan_inline_codec_paths`` are removed with their Hub lookups:
    ``rosetta.contract.sidecar.checkpoint_contract(pretrained)`` returns the
    ``rosetta_contract.yaml`` in a local checkpoint directory, or ``None``.
  - ``write_dataset``, from the bag porter: ``rosetta.data.porting``. It
    drives a ``DatasetWriter`` over episodes of frames from any source, with
    per-episode failure isolation.

  Registry lookups such as ``has_decoder`` no
  longer run codec discovery; loading a contract still does. ``frames.resample``
  is public. A missing writer or runner now reads ``No dataset writer 'x'`` or
  ``No policy runner 'x'`` instead of ``No framework 'x'``.
* **Breaking: the ROS 2 code moved to the new ``rosetta_ros`` package.**
  ``rosetta.robots.ros2.X`` is now ``rosetta_ros.X``, and the launch files,
  params, example contracts and the four executables moved with it
  (``ros2 launch rosetta_ros ...``, ``ros2 run rosetta_ros rosetta_port``).
  ``rosetta`` now depends only on ``numpy`` and ``pyyaml``.
* **Robot interfaces are plugins.** A contract's ``robot_interface`` names a
  class registered under ``rosetta.robot_interfaces``. Contract loading asks
  it the ``rosetta.contract.robot_interface.ContractInterface`` questions
  (message types, timelines, qos) and has it register its built-in codecs.
  ``rosetta.robots.protocols.RobotInterface`` adds ``connect``, for a
  framework that hosts a run itself, and ``load_robot_interface`` checks for
  it. Breaking: a contract for an interface that isn't installed no longer
  loads; before, the checks were skipped when ROS wasn't installed.
* **Breaking: ``PolicyRunner.setup(host, contract)``** takes a ``RunnerHost``
  (``declare``, ``get``, ``logger``) instead of an rclpy node, so framework
  adapters import no ROS. ``NodeLike`` is removed.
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
  is public.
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
  ``teleop.events.select`` and ``TELEOP_EVENT_NAMES`` is removed; each
  consumer acts on the names it knows.
* **Fixed: teleop columns are named like the source they drive.** A teleop
  input or feedback aimed at one source of a multi-source entry now takes that
  source's namespace (e.g. ``arm.``), so leader-side names match the robot's
  action and observation names. This changes the recorded
  ``teleop.input.*``/``teleop.feedback.*`` feature names for such contracts.
* **Breaking: the human-in-the-loop manager moved to its own package.**
  ``hil_episode_manager_node``, ``hil_launch.py`` and ``so_101_hil.yaml`` are in
  ``rosetta_ros_hil``.
* **Fixed: a failed bag write reported a successful recording.** The write
  exception is caught inside the subscription callback, so it never reached
  ``_record``'s handler: the loop exited normally and the goal SUCCEEDED while
  handing back a truncated bag. Now ``ABORTED`` with
  ``termination_reason: error`` naming the topic that failed.
* **Fixed: the cancel services now really cancel.** ``~/cancel_recording`` used
  to set a flag that ended the goal ``ABORTED``, so a dashboard button and a
  ``ros2 action`` cancel produced different terminal states for the same human
  gesture. The cancel services forward to the action server's own
  ``_action/cancel_goal``, so both paths end ``CANCELED``.
* ``PolicyRunnerNode``'s stop hook moved from ``_signal_stop`` to
  ``_unblock_stop``, which never runs while holding the work gate. It calls
  ``runner.request_stop()``, a foreign framework call that could block.
* ``RunnerFeedback.status`` removed along with the ROS feedback field it
  existed to fill (see ``rosetta_interfaces``), so adapters no longer invent an
  ``"executing"``/``"idle"`` label nothing reads.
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
