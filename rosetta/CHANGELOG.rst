^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* **Frame readers.** ``rosetta.data.FrameReader`` applies the contract at
  training time. It serves samples from recordings by index, with the windows
  a trainer asks for, ``<key>_is_pad``, and task and index columns, so a
  framework can train on recordings without porting them.
  ``StreamingFrameReader`` adds ``stream(seed, epoch, worker)`` for a reader
  that reads faster in an order of its own. ``ReaderInfo`` describes a
  reader's episodes. Readers register under ``rosetta.frame_readers`` and load
  with ``load_frame_reader(name, **options)``, or ``frame_reader_class(name)``
  for the class itself. ``Windows`` is the mapping a reader's ``prepare``
  takes, from frame key to tick offsets. ``rosetta.data.stats`` holds the
  exact normalization stats that were ``rerun_rosetta``'s.
* **Breaking: three seams, and core in layers.** ``rosetta.policies`` held
  both the offline ``DatasetWriter`` and the live ``PolicyRunner``. The writer
  is now ``rosetta.data``. Core's modules sit in layers (base, contract,
  frames, then the robots, data and policies seams, which never import each
  other), and ``test/test_layering.py`` fails on an import that points up a
  layer, crosses seams or closes a cycle. Entry-point group names are
  unchanged, so registered plugins keep loading; imports move:

  - ``rosetta.policies.DatasetWriter``, ``load_dataset_writer`` and
    ``available_dataset_writers``: ``rosetta.data``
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
  - ``LEROBOT_CONTRACT_SIDECAR_PATH`` and ``find_contract_for_pretrained`` from
    ``rosetta.contract.sidecar``: ``lerobot_dataset_rosetta.sidecar``

  ``PolicyRunner`` gains ``find_contract(pretrained, *, warn)``, which
  ``policy_runner_node`` calls when it has no ``contract_path``; a runner
  without it no longer loads. Registry lookups such as ``has_decoder`` no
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
* **Breaking: teleop event names are open.** Core accepts any name in
  ``teleop.events.select`` and ``TELEOP_EVENT_NAMES`` is removed; each
  consumer acts on the names it knows.
* **Added ``~/status`` and ``~/result`` topics** to the recorder and the policy
  runner: the action feedback and result fields, published for every run
  however it was started, so clients that start work through a service (such
  as Foxglove) can follow it and see how it ended. ``~/result`` is
  transient-local. New toolkit helpers ``copy_fields``, ``STATUS_QOS`` and
  ``RESULT_QOS`` in ``node_utils``.
* **Fixed: teleop columns are named like the source they drive.** A teleop
  input or feedback aimed at one source of a multi-source entry now takes that
  source's namespace (e.g. ``arm.``), so leader-side names match the robot's
  action and observation names. This changes the recorded
  ``teleop.input.*``/``teleop.feedback.*`` feature names for such contracts.
* **Breaking: the human-in-the-loop manager moved to its own package.**
  ``hil_manager_node``, ``hil_launch.py``, ``params/hil_manager.yaml`` and
  ``contracts/so_101_hil.yaml`` are now in ``rosetta_ros_hil``.
  ``ManageEpisode``/``StartHILEpisode`` stay in ``rosetta_interfaces``. Launch
  with ``ros2 launch rosetta_ros_hil hil_launch.py``.
* **Breaking: a declared public Python API.** Public modules list their names
  in ``__all__`` (see ``doc/reference/python-api.md``); everything else is
  internal. ``node_utils`` moved from ``rosetta.robots.ros2.nodes`` to
  ``rosetta.robots.ros2``, and ``RosettaLifecycleNode``'s hooks and helpers
  dropped their underscores (``setup``, ``teardown``, ``goal_work``,
  ``signal_stop``, ``on_goal``, ``on_cancel``, ...). New
  ``rosetta.robots.ros2.child_goals`` sends and cancels goals on other action
  servers.
* **Breaking: action results report how work ended, not whether it "succeeded".**
  ``bool success`` is gone from all three results (see ``rosetta_interfaces``);
  the terminal ``GoalStatus`` is the mechanics and ``termination_reason`` names
  the cause. ``ManageEpisode`` additionally reports ``outcome`` -- whether the
  robot did the task -- which no field carried before.
* **Breaking: ``hil_manager``'s ``~/stop_episode`` split in two.**
  ``~/end_episode`` (``SetBool``: true = success, false = failure) is the
  deliberate, labelled end, mirroring the ``end_success``/``end_failure``
  buttons; ``~/cancel_episode`` (``Trigger``) abandons the take. The single
  service could not say which was meant.
* **Fixed: a failed bag write reported a successful recording.** The write
  exception is caught inside the subscription callback, so it never reached
  ``_record``'s handler: the loop exited normally and the goal SUCCEEDED while
  handing back a truncated bag. Now ``ABORTED`` with
  ``termination_reason: error`` naming the topic that failed.
* **Fixed: a lifecycle deactivate was reported as a human stop.** The HIL
  feedback loop derived its reason from ``is_cancel_requested``, so everything
  that was not an action cancel came back as ``human_stop``.
* **Fixed: the cancel services now really cancel.** ``~/cancel_recording`` used
  to set a flag that ended the goal ``ABORTED``, so a dashboard button and a
  ``ros2 action`` cancel produced different terminal states for the same human
  gesture. The cancel services forward to the action server's own
  ``_action/cancel_goal``, so both paths end ``CANCELED``.
* Every stop signal now names itself. ``_signal_stop(reason)`` records the cause
  under the work gate, first writer wins, and work loops report the recorded
  reason instead of re-deriving it -- there was one stop event but nine stop
  causes, and inferring which had fired is what produced the two bugs above.
* ``PolicyRunnerNode``'s stop hook moved from ``_signal_stop`` to
  ``_unblock_stop``, which never runs while holding the work gate. It calls
  ``runner.request_stop()``, a foreign framework call that could block.
* ``RunnerFeedback.status`` removed along with the ROS feedback field it
  existed to fill (see ``rosetta_interfaces``), so adapters no longer invent an
  ``"executing"``/``"idle"`` label nothing reads.
* The ``TERMINATION_*``/``OUTCOME_*`` values in ``nodes/node_utils.py`` are now
  re-exported from the generated message constants rather than restated, so the
  ``.action`` files are their single source.
* Recordings now carry their provenance: the UUID of the ``RecordEpisode`` goal
  that produced a bag is written to ``rosetta.goal_id`` in the bag's
  ``metadata.yaml``, beside the prompt and contract text. A client that kept its
  goal id can find the bag later. Absent for service-started recordings, which
  have no goal.
* ``max_duration_s`` on a goal overrides the node's ``default_max_duration_s``
  for that one run (see ``rosetta_interfaces``). ``policy_runner`` gained a
  ``default_max_duration_s`` parameter to match the recorder's.
* **Breaking: ``hil_manager``'s ``default_episode_prompt`` renamed to
  ``default_prompt``**, and it now applies to every empty-prompt path -- the
  action goal and the start_episode service as well as the teleop button.
  ``episode_recorder`` and ``policy_runner`` gained the same parameter, so a
  caller with no prompt to give (a dashboard button, a bare ``"{}"`` goal)
  gets the node's configured one. Every goal field now has a zero-value
  default meaning "use the node's", so callers type only what they override.
* Added ``policy_runner`` services ``~/start_policy`` and ``~/cancel_policy``;
  the node previously had no service path at all, so clients that cannot call
  actions could not run or stop a policy.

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
