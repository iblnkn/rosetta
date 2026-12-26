^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta_ros
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
First release. The ROS 2 robot interface, its nodes, launch files, params,
example contracts, ``rosetta_port`` and the node toolkit, split out of
``rosetta``. Changes since ``rosetta`` 0.2.0, in today's names; earlier
history is in the ``rosetta`` changelog.

* **Breaking: ``rosetta_port`` pairs an observation with the action a tick
  after it**, and the rewards, signals, info and teleop keys with the action
  (see ``rosetta``'s changelog). The last tick completes the last frame, so an
  episode has one frame less.
* An action sent while the watchdog's safety command goes out no longer leaves
  the watchdog disarmed. The command and the record of it are one step now.
  The run publishes on its own thread, and an action that landed between the
  two was forgotten, so a run that then stalled left the robot on it.
* ``episode_keyboard_node`` reports a bag ``d`` couldn't delete, whichever
  answer comes first. ``d`` sends the delete and the stop together. When the
  recording's result came before the recorder refused the delete, the
  keyboard took the bag as deleted: it never printed ``Saved``, and a second
  ``d`` said there was no episode to discard.
* The launch files activate a node once, after its first configure. The
  activate handler fired on every configure, so a node cleaned up and
  configured again by hand, to reload its contract, went straight to active.
* ``policy_runner_node`` sets the result's ``published_actions`` from the
  runner's feedback after the run, on the action result and ``~/result``.
* A contract ``qos`` ``depth`` outside 0 to 2147483647 is an error at load.
  rclpy accepted -1 and ``10**12``, and creating the subscription then
  failed.
* ``rosetta_port`` names a failed bag once in ``-> FAILED <bag>: ...``. A bag
  too short to hold a frame says how long it is, where it listed no streams
  (``never produced a sample: []``). ``--raw-dir .`` takes the directory's
  name as the repo ID. It gave an empty one, and wrote the dataset into the
  root of ``$HF_LEROBOT_HOME``.
* ``rosetta_port`` reports the frames it zero-filled because a source had no
  sample at the tick, as ``<key> zero-filled at <n> of <m> frames``. It warns
  for an action zero-filled past 1 s of frames and for any key zero at every
  frame although its topic delivered.
  Before, an action whose first command came late, or a key whose every
  message the decoder dropped, ported as zeros with no warning.
* ``rosetta_port`` compares every bag's embedded contract with
  ``--contract``, not only the first bag's, and the warning names the bag.
  A ``metadata.yaml`` that isn't YAML, or isn't a mapping, fails its own
  episode. In the first bag it ended the whole port before any episode.
* ``rosetta_port`` fails an episode whose bag holds fewer messages than its
  ``metadata.yaml`` lists, as a recorder killed mid-write leaves it. The tick
  grid spans the recorded duration, so the missing end ported as held
  values: a half-truncated bag gave a full-length episode, half of it frozen.
* ``params/inference.yaml`` and ``params/policy_runner.yaml`` hold only
  the parameters their node declares. LeRobot's ``model.*`` and
  ``execution.*``, the chunk runner's ``chunk.*``, ``inference_node`` and
  ``inference_timeout_s`` take their defaults from the code that declares
  them, so another model or runner no longer logs them as ignored.
* ``rosetta_port --raw-dir`` follows symlinked directories, so a dataset
  can gather setups recorded elsewhere. A bag reached by two paths is ported
  once.
* ``RosInferenceLink.cancel(session_id)`` ends a session's request waiting
  for its reply, or for an inference node to subscribe, and refuses the
  session's later ones.
* A node warns at configure about parameters it was given and never
  declared. A stream is no longer logged missing while it warms up
  at the start of a run.
* ``policy_runner_node`` sends each action stream's safety command when a
  run ends, however it ends, instead of leaving it to the watchdog. Its
  feedback and ``~/status`` report ``inference_s``.
* ``live.read_events`` reports why a selector failed in ``errors``, by event.
* Breaking: the JointState, JointTrajectory, MultiDOFCommand and Joy codecs
  give each ``select`` entry one spelling, ``<field>.<name>`` with the field
  singular: ``j1`` and ``positions.j1`` are ``position.j1``, and a bare Joy
  index ``0`` is ``axes.0``. A JointState state and a JointTrajectory action
  name a joint's position alike. Feature names of contracts that spelled
  them otherwise change.
* Breaking: ``rosetta.robots.ros2.X`` is ``rosetta_ros.X``, with these modules
  renamed or split:

  - ``nodes.node_utils``: ``goals`` (the termination reasons,
    ``finish_goal``, ``copy_fields``, ``STATUS_QOS``, ``RESULT_QOS``) and
    ``lifecycle`` (``spin_lifecycle_node``, ``wait_until``,
    ``positive_rate_descriptor``). ``extract_qos_numeric_values`` and
    ``qos_to_rosbag2``: ``bag_topics``.
  - ``rclpy_utils``: ``topics`` (``qos_profile_from_dict``,
    ``prefixed_topic``) and ``lifecycle`` (``lifecycle_state_label``,
    ``require_transition_success``).
  - ``node_host.NodeHost``: ``embedded_node.EmbeddedNode``.
  - ``ingest``: core's ``rosetta.frames.ingest``, with this interface's
    ``get_message_timestamp_ns``.
  - ``offline.port.write_dataset``: core's ``rosetta.data.porting.write_dataset``.
  - ``rosetta.examples.stone_codecs``: ``rosetta_ros.examples.stone_codecs``.

* Breaking: a declared public Python API. The names in each public module's
  ``__all__`` are pinned by ``test/test_public_api.py``; every other module
  and name is internal.
* Registers the ``ros2`` robot interface (``interface.Ros2Interface``), and
  ``live.RosConnection`` is what its ``connect`` opens for a framework that
  hosts a run.
* ``goals.send_goal`` and ``goals.cancel_goal`` send and cancel goals on other
  action servers from inside a node's own work. A goal the server accepts
  after ``send_goal`` timed out is canceled when its response arrives, and
  its feedback no longer reaches the caller's ``feedback_callback``.
* Breaking: ``RosettaLifecycleNode``'s hooks and helpers drop their
  underscores (``setup``, ``teardown``, ``goal_work``, ``signal_stop``,
  ``on_goal``, ``on_cancel``, ...). Every stop names its cause:
  ``signal_stop(reason)`` records it under the work gate, first writer wins,
  and a work loop reports the recorded reason instead of re-deriving it.
* The termination reasons in ``goals`` are bound from the generated
  ``.action`` constants, so the ``.action`` files are their single source.
* Added ``~/status`` and ``~/result`` topics to the recorder and the policy
  runner: the action feedback and result fields for every run however it
  started, so a client that starts work through a service (such as Foxglove)
  can follow it. ``~/result`` is transient-local. Added ``policy_runner``
  services ``~/start_policy`` and ``~/cancel_policy``.
* ``inference_node`` latches its model's capabilities on ``~/capabilities``
  (``InferenceCapabilities``) at configure, with the contract the model
  reports it was trained on. The node reads no contract itself.
  ``RosInferenceLink.capabilities()`` reads them. Each run compares that
  contract with the runner's (``check_model``), wherever the inference node
  runs: a run on other frames (fps, or a stream's key, dtype, shape or
  ``apply``) ends before anything moves, and values named otherwise are
  logged. Channels may differ, so a policy still runs on another robot or
  controller.
* Fixed: ``inference_node`` dropped the text a model predicted when the
  model's reply carried another request id.
* Fixed: ``joint_trajectory_controller`` dropped ``JointTrajectory``
  commands. The point was due at its stamp, so by the time it arrived the
  trajectory had ended, and the controller rejects a stamped trajectory that
  ends in the past (in the SO-ARM101 sim, about 40% of commands). The first
  point is now due one tick (``1/fps``) after the stamp.
* A ``JointTrajectory`` action carries the rest of the chunk: one point per
  action, one tick apart, sent every tick on the schedule the chunk started
  with, so ``joint_trajectory_controller`` plays the chunk on its own clock
  instead of one point per tick from the runner, and a controller that starts
  late or gets the arm back from a teleop has it within a tick. The decoder
  reads every point, so a recording of such a run ports to the action
  playing at each tick. ``safety: hold`` holds the action that was playing;
  ``safety: none`` leaves the last trajectory playing.
* Fixed: the cancel services cancel. ``~/cancel_recording`` set a flag that
  ended the goal ``ABORTED``; the cancel services now forward to the action
  server's own ``_action/cancel_goal``, so both paths end ``CANCELED``.
* Fixed: a failed bag write reported a successful recording. The goal now
  ends ``ABORTED`` with ``termination_reason: error`` naming the topic.
* ``max_duration_s`` on a goal overrides the node's ``default_max_duration_s``
  for that run, and ``policy_runner`` gained ``default_max_duration_s``.
* ``RosettaLifecycleNode.arm_deadline(seconds)`` ends the work in progress
  with ``timeout``. ``goal_work`` disarms it on exit, and a deadline that
  fires after its work ended stops nothing. The recorder and the policy
  runner use it in place of a timer each. The recorder logs how each
  recording ended (``Finished (<termination_reason>): <message>``), as the
  policy runner does.
  ``episode_recorder`` and ``policy_runner`` gained ``default_task`` for a
  goal or service call with an empty task.
* Breaking: ``episode_keyboard_node``'s ``default_prompt`` parameter and
  launch argument is ``default_task``. A launch or params file that still
  sets ``default_prompt`` is ignored and episodes start with an empty task.
* Recordings carry their provenance: the ``RecordEpisode`` goal's UUID is
  ``rosetta.goal_id`` in the bag's ``metadata.yaml``, beside the task and
  the contract text.
* ``policy_runner_node`` takes questions for its model on ``~/query``
  (``PolicyQuery``) and answers on ``~/answer`` (``PolicyAnswer``), both
  reliable and volatile: topics, since the answer arrives on the node's one
  executor thread, which a waiting service callback would block.
* ``TopicBridge`` follows the contract's task channels (``task_channels``),
  so ``policy_runner_node`` sends the newest task-topic string with each
  request, as the porter stamps frames; a new run forgets it unless the
  channel is latched. It reads them with core's ``TaskSource``, which warns
  once per topic about a message with no string ``data``. ``~/status`` and ``RunPolicy`` feedback carry the text
  the model last predicted (``language``).
* ``std_msgs/msg/Int8`` decodes, widened to ``int32`` (the dtype vocabulary
  has no ``int8``).
* Depth images decode. On a ``dtype: depth`` key, ``sensor_msgs/Image``
  ``16UC1`` (millimetres) and ``32FC1`` (metres) decode to ``(h, w, 1)``
  float32 metres, on the host. A ``sensor_msgs/CompressedImage`` on a depth
  key decodes too: compressed_image_transport's ``16UC1`` PNG, and
  compressed_depth_image_transport's ``16UC1`` and ``32FC1`` PNGs behind
  its header, with no return as NaN. A depth encoding on an RGB key, a
  colour encoding on a depth key, ``mono16``, and the ``rvl`` codec are
  errors that name the fix. ``DepthEncodingNotSupported`` is gone. The
  inference request carries a float32 depth map as ``32FC1``.
* A ``16UC1`` depth pixel of zero is no return (REP 118) and decodes to NaN,
  raw or as a PNG, as a ``32FC1`` image says it. A big-endian depth image
  decodes to the same metres, and one shorter than it declares raises
  naming its size. ``32FC``, which is not a ``sensor_msgs`` encoding, is no
  longer taken for a depth map.
* Breaking: ``rosetta_port`` takes writer options as ``--writer-option
  NAME=VALUE`` (repeatable, the value read as YAML) and passes them to the
  writer's ``open``; ``--push-to-hub``, ``--hub-public``, ``--hub-tags``,
  ``--vcodec``, ``--streaming-encoding`` and the writer-specific flags are
  gone. ``--format`` defaults to the one installed writer and is required
  when several are. ``write_dataset`` is ``rosetta.data.porting.write_dataset``.
* The inference request transport carries the runner's arrays unchanged: a
  3-D uint8 image travels as ``mono8``, ``rgb8`` or ``rgba8`` by its channel
  count and comes back at that shape, a 1-D vector as float32, and any
  other array is refused by name. It no longer runs images through the
  robot interface's image decoder. The depth refusal in ``decoders.py``
  cites Rosetta's own image rule, ``(height, width, 3)`` uint8, not LeRobot.
* Breaking: ``iter_bag_frames(bag_dir, plan)`` takes an
  ``rosetta.frames.recording.EpisodePlan`` in place of ``specs``,
  ``warmup_keys``, ``task_topics`` and ``warn_empty_keys``; ``rosetta_port``
  builds it from the contract. Frames, markers, the warmup gate and the task
  fallback are unchanged; core now defines them.
* Breaking: ``policy_runner_node``'s ``is_classifier`` parameter is gone.
  ``runner: classifier`` selects core's classifier runner, and the node
  publishes the section the runner's ``output`` names.
* Breaking: the chunk runner has three settings. ``chunk.refill_seconds``
  and ``chunk.starvation_grace_s`` are the queue's (``inference.refill_seconds``
  and ``inference.action_starvation_grace_s`` before), and the reply timeout
  is the node's ``inference_timeout_s`` (``inference.action_timeout_s``
  before), declared by the host beside ``observation_timeout_s`` and applied
  by the link on wall time. ``blend_steps``, ``blend_weight``,
  ``blend_components`` and ``startup_timeout_s`` are gone.
  ``params/policy_runner.yaml`` follows.
* Breaking: the episode's language goal is ``task`` everywhere, as in
  LeRobot: the ``task`` goal and service field, ``default_task`` on every
  node, the ``t`` key's task editor in ``episode_keyboard_node``, and the bag
  key ``rosetta.task``, beside ``rosetta.contract_yaml`` and
  ``rosetta.goal_id``. ``rosetta_port`` reads only ``rosetta.task`` (core's
  ``recording_task``); a bag recorded under ``lerobot.operator_prompt`` ports
  with an empty task.
* ``policy_runner_node`` resets the bridge at the start of every run, so a
  run begins from fresh observations (``observation_timeout_s`` bounds the
  wait, as porting skips pre-warmup ticks), an empty hold cache and a disarmed
  action watchdog. Latched streams keep their value.
* **``policy_runner_node`` ends a run when an observation stream goes
  silent.** The node checks ``TopicBridge.observation_receipts()`` every two
  frame periods on the node clock, as the action watchdog does, and ends the
  run with ``termination_reason: error`` once a stream has gone
  ``observation_timeout_s`` (default 5) without a message, counted from the
  run start or the stream's last message, naming it in ``message``:
  ``Observation observation.images.top (/top/image_raw) has had no new data
  for 5.1 s; observation_timeout_s is 5 s``. Every ``align`` strategy
  counts, latched streams are exempt, and 0 disables it. Every policy runner
  gets it. A run the node ends this way carries the detail in ``message``.
  Breaking: it is on by default. A stream published only when its value
  changes, such as a gripper state or a ``hold`` stream fed by events, ends
  the run after 5 s without a change. Raise ``observation_timeout_s``, set it
  to 0, or declare the channel ``transient_local`` if it is latched.
* ``policy_runner_node`` with an empty ``contract_path`` reads
  ``rosetta_contract.yaml`` from the ``pretrained_name_or_path`` directory
  itself, and nowhere else: no Hub fetch, no walk to the training dataset,
  and no inline-codec warning. A missing file fails configure with
  ``contract_path parameter required: no rosetta_contract.yaml in
  pretrained_name_or_path='<value>'``.
* Breaking: ``policy_runner_node``'s ``framework`` parameter is ``runner``,
  the name of a ``rosetta.policy_runners`` entry, and defaults to ``chunk``,
  core's chunk runner. The robot side of a policy run needs no LeRobot
  package: ``inference_node`` keeps ``framework`` (default ``lerobot``) and
  is where the model's framework is installed.
* **``inference_node``** runs a ``rosetta.policy_models`` model, one request
  at a time, on ``~/request`` and ``~/reply``. It has no contract and no robot
  topics. A request waiting behind a busy model is replaced by a newer one,
  and the one replaced is answered at once with an error. A request the node
  can't serve because it isn't active, on arrival or when its prediction
  finishes, is answered with an error naming the node's state. A new session
  resets the model, a failed request gets a reply carrying the error, and a
  failure outside the model is logged while the node keeps serving. ``runner_host.RosRunnerHost``, the node's ``RunnerHost``, gives
  a runner a link to it with ``inference_link``.
* ``policy_runner_launch.py`` also starts the inference node, from the new
  ``inference_launch.py``, and passes it the runner's
  ``pretrained_name_or_path``. ``launch_inference_node:=false`` leaves it out,
  ``device`` sets its ``model.device`` and ``inference_params_file`` its
  params. Both nodes run with ``output="both"``. Breaking: the launch
  arguments ``policy_type``, ``policy_device``, ``server_address`` and
  ``launch_local_server`` are gone.
* The launch files' autostart activates a node only after it configures, so
  ``ros2 lifecycle set <node> deactivate`` sticks.
* A node shut down with ``ros2 lifecycle set <node> shutdown`` exits 0 when
  launch stops it, instead of 1.
* ``episode_recorder_node`` names the observation and action topics that
  recorded nothing in the result's ``message`` (``no messages on: <topics>``)
  and logs its per-topic summary as a warning. The bag is kept and the goal
  still ends with its usual state. Before, a recording that lost its joint
  states ended ``SUCCEEDED`` with an empty ``message``.
* ``episode_keyboard_node`` drives the recorder's ``RecordEpisode`` action
  (``recorder_action_name``, default ``/record_episode``) instead of its
  ``start_recording`` and ``cancel_recording`` services, and prints each
  goal's result. A recording that hit its time limit used to print nothing
  and leave the keyboard showing REC. ``d`` pressed before a recording's
  result arrives deletes that recording's bag and doesn't report it saved.
  ``delete_last_bag`` is still a service call. A refused stop leaves the
  keyboard recording, so ``s`` can be pressed again. After ``d``, the bag is
  deleted even if the stop is refused, and a second ``d`` is ignored.
* Breaking: ``rosetta_port`` exits 1 when some bags failed, after writing the rest, and
  names the failed bags. It exited 0, so a script couldn't tell a partial
  port from a complete one.
* ``rosetta_port`` warns when an action topic is in a bag but has no
  messages, since every action in that episode is zero. ``iter_bag_frames``
  takes ``warn_empty_keys`` for this. Its "not in bag" warning names the bag.
* ``rosetta_port`` checks its arguments up front: a ``--contract`` that is not
  a file, a ``--raw-dir`` that is not a directory, an unknown ``--format`` and
  a bad shard are usage errors.
* A live connection whose ROS context is shut down outside ``close()`` (by
  ``rclpy.shutdown()`` on it, or by rclpy's signal handler in a process that
  installs one) raises on its next call instead of serving its last frames
  and a stopped clock. Its ``close()`` then logs that the safety action could
  not be sent.
* A live connection that fails to start raises its own error when closing it
  afterwards fails too. The close error is attached as a note.
* The recorder hands the task, contract and goal id to rosbag2 as
  ``custom_data`` when it opens a bag, not only after it closes, so a storage
  plugin that keeps the metadata inside the recording (``rosbag2_storage_rrd``)
  records them too.
* Porting reads bags with ``read_next_ext()``. ``read_next()`` is deprecated
  on Lyrical and warned once per message.
* Breaking: ``rosetta_port --framework`` is now ``--format``. It picks a
  dataset writer, and LeRobot's comes from the new ``lerobot_dataset_rosetta``.
* ``episode_recorder_node`` subscribes raw and writes each message's
  serialized bytes as received, with no deserialize and serialize per message.
* Every lifecycle node spins on rclpy's single-threaded ``EventsExecutor``.
  The ``MultiThreadedExecutor`` cost the recorder about 3x the CPU and delayed
  its messages by tens of milliseconds.
* ``RosettaLifecycleNode.create_work_action_server`` serves an action whose
  goals run on their own thread, wired to ``on_goal`` and ``on_cancel``. The
  recorder and the policy runner use it, and no longer set callback groups.
* ``RosRunnerHost`` hosts a policy runner's settings as node parameters.
* ``policy_runner_launch.py output_prefix:=`` publishes every contract action
  and reward topic under a prefix, with remaps from
  ``launch_utils.contract_output_remaps``.
