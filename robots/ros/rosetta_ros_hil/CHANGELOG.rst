^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta_ros_hil
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
First release. Changes since ``rosetta`` 0.2.0, where the HIL manager was
``rosetta.robots.ros2.nodes.hil_manager_node``, in today's names.

* An episode's recording runs two frames past its end, on the node's clock,
  before the recorder is canceled. A label or reward that ends the episode
  then lands in the dataset's last frame. Before, it reached the bag a few
  milliseconds before the recording stopped and usually after the last
  frame tick, so ``next.reward`` lost it.
* ``contracts/so_101_hil.yaml`` publishes ``/reward`` reliably: a label is
  a single message.

* ``hil_episode_manager_node``, ``hil_launch.py``, ``params/hil_episode_manager.yaml`` and
  ``contracts/so_101_hil.yaml`` (the launch file's default contract) moved
  here from ``rosetta``: a ROS app built on ``rosetta_ros``, named like
  MoveIt's ``moveit_ros_*`` packages. The node uses only Rosetta's public
  Python API, and its interfaces stay in ``rosetta_interfaces``. Launch with
  ``ros2 launch rosetta_ros_hil hil_launch.py``.
* Breaking: ``~/label_episode`` (``rosetta_interfaces/srv/LabelEpisode``)
  replaces ``~/stop_episode``, ``~/set_reward_override`` and
  ``~/clear_reward_override``. It labels the episode ``success``, ``failure``
  or ``unlabeled`` (retracting a label and its reward, which goes back to 0
  on the reward stream), and with ``end_episode: true`` also
  ends it, ``stopped`` and ``SUCCEEDED``, with that verdict or none.
  ``~/cancel_episode`` (``Trigger``) abandons the episode instead: an action
  goal ends ``CANCELED``.
* Breaking: the node is ``hil_episode_manager`` (executable
  ``hil_episode_manager_node``, ``params/hil_episode_manager.yaml``), named
  for the ``ManageHILEpisode`` action it serves, as ``episode_recorder``
  serves ``RecordEpisode``. Its services are ``/hil_episode_manager/...`` and
  its action ``manage_hil_episode``.
* Breaking: ``default_episode_prompt`` is ``default_task``, and applies to
  every empty-task path: the action goal and ``~/start_episode`` as well as
  the ``start_episode`` button. ``default_max_duration`` is
  ``default_max_duration_s``.
* ``ManageHILEpisode`` reports ``outcome``, whether the robot did the task,
  beside ``termination_reason``, how the episode ended (see
  ``rosetta_interfaces``). Fixed: a lifecycle deactivate was reported as a
  human stop; every stop now names its own reason.
* ``contracts/so_101_hil.yaml`` records ``hil_intervention`` as the dataset's
  ``intervention`` column, a bool per frame, the way LeRobot's HIL datasets
  flag human-driven frames.
* ``hil_episode_manager_node`` reads teleop events with
  ``rosetta_ros.live.read_events``, and declares ``numpy``, which it already
  imported.
* ``params/reward_classifier.yaml`` selects ``runner: classifier`` in place
  of ``is_classifier: true``.
* ``hil_episode_manager_node`` reads and writes rewards through the contract's codec,
  as the forwarder does commands: the mux decodes the classifier's value
  through the reward's spec and a human override is encoded through it, so
  a reward channel's ``select`` and ``apply`` hold. Before, both paths
  touched the message's ``data`` field directly. Breaking: a reward topic
  two contract sources share is refused at configure, as a shared teleop
  topic is, since a label would reach it as two partial messages.
* ``hil_launch.py`` starts an inference node next to each policy runner, in
  the runner's namespace, loading the checkpoint the runner names. ``device``
  sets both inference nodes' device. Breaking: the launch arguments
  ``policy_type``, ``policy_device``, ``server_address`` and
  ``reward_classifier_server_address`` are gone.
* ``hil_episode_manager_node`` passes the recorder's ``message`` on as
  ``recorder: <message>`` in the episode's result, so a recording that missed
  an observation or action topic says so in ``ManageHILEpisode`` too.
* ``hil_episode_manager_node`` spins on ``EventsExecutor``: about a sixth of the CPU,
  and policy and teleop commands forward in about 1 ms instead of tens of
  milliseconds.
* Deactivating mid-episode sends child goals their cancels without waiting
  for their results, and waits up to 5 s (was 10 s) for the episode to stop.
* Breaking: ``hil_launch.py`` drops ``reward_classifier_policy_type``. The
  classifier is always a ``reward_classifier``.
* Breaking: ``action_remap_from`` and ``reward_remap_from`` are gone. The policy
  and the classifier publish every contract action and reward topic under
  ``policy_remap_prefix`` / ``reward_remap_prefix``, so takeover covers every
  action topic (before, only one was intercepted).
* Takeover forwarding lives in ``forwarding.OutputForwarder`` and works per
  topic: a topic shared by several sources is forwarded once, each teleop
  input resolves to exactly one action (an ambiguous target fails
  configure), and teleop commands and feedback carry a stamp. It also
  forwards the reward classifier's rewards unless a human label holds, and
  publishes a label's reward. A HIL contract without ``rewards`` configures.
* ``hil_intervention`` is transient-local and published on every change,
  between episodes too, as well as at the feedback rate during an episode.
  Breaking: it is the absolute ``/hil_intervention``, the topic
  ``contracts/so_101_hil.yaml`` records, wherever the node's namespace.
* A teleop event whose selector fails is warned about once with the reason,
  such as ``list index out of range``.
* ``hil_episode`` imports nothing from ROS.
* Imports the node toolkit from ``rosetta_ros`` and includes its launch files.
* Owns its teleop event names (``HIL_EVENT_NAMES``) and logs a warning at
  configure for contract event names it ignores.
* Ships ``contracts/so_101_hil.yaml``, the launch file's default contract.
* Added ``~/status`` and ``~/result`` topics (``ManageHILEpisodeStatus``,
  ``ManageHILEpisodeResult``): the action feedback and result fields for every
  episode, including ones started by service or button. ``~/result`` is
  transient-local.
* ``hil_launch.py`` includes Rosetta's ``policy_runner_launch.py`` and
  ``episode_recorder_launch.py`` instead of declaring those nodes itself. Their
  settings come from ``params/robot_policy.yaml``, ``reward_classifier.yaml``
  and ``episode_recorder.yaml`` (overridable with ``*_params_file:=``), layered
  over Rosetta's defaults. The tuning launch arguments ``actions_per_chunk``,
  ``chunk_size_threshold``, ``aggregate_fn_name``, ``obs_similarity_atol``,
  ``feedback_rate_hz`` and ``default_max_duration_s`` moved into those files.
* A teleop ``JointTrajectory`` forwarded to a ``JointTrajectory`` action is
  retimed onto the action's ticks: each point holds until it is due, and the
  trajectory ends when it did.
