^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rosetta_interfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* The ``RunPolicy`` result and ``RunPolicyResult`` carry ``published_actions``,
  the actions the run published. A run that ended before the model answered
  and one that drove the robot could both end ``timeout`` with no message.
  ``StartRecording`` and ``StartPolicy`` say they have no duration field.
* ``RunPolicy`` feedback and ``RunPolicyStatus`` carry ``inference_s``, the
  seconds the last inference request took to answer.
* **Added ``InferenceCapabilities``**, what an inference node's model is and
  takes (a description, observation frames, the rows of each chunk to play,
  the kinds of question it answers, and the contract it was trained on),
  latched on the node's ``~/capabilities``. ``InferenceRequest`` carries the
  ``stamp`` the runner sent it at.
* ``InferenceRequest`` can ask the model a question instead of asking for
  actions: ``query_kind``, a kind the model lists, and ``query_text``,
  answered on the reply's ``language`` under the kind. **Added
  ``PolicyQuery`` and ``PolicyAnswer``** for the policy runner's ``~/query``
  and ``~/answer`` topics. ``PolicyQuery`` declares LeRobot's kinds,
  ``QUERY_VQA`` and ``QUERY_NEXT_SUBTASK``.
* ``RunPolicy`` feedback and ``RunPolicyStatus`` carry ``language``
  (``diagnostic_msgs/KeyValue[]``), the text the model last predicted.
* ``InferenceReply`` carries the text a model predicted beside its actions:
  ``language``, a ``diagnostic_msgs/KeyValue[]`` keyed by annotation style
  (LeRobot's ``subtask``, ``plan``, ``memory``), empty for a model that
  predicts none. The package now depends on ``diagnostic_msgs``.
* Breaking: the HIL action is ``ManageHILEpisode`` (``ManageEpisode``
  before), with ``ManageHILEpisodeStatus`` and ``ManageHILEpisodeResult``,
  so it says which episode it manages, beside ``StartHILEpisode``.
* Breaking: the goals of ``RecordEpisode``, ``RunPolicy`` and
  ``ManageHILEpisode``, and the ``StartRecording``, ``StartPolicy`` and
  ``StartHILEpisode`` requests, take ``task`` (``prompt`` before), the word
  LeRobot and ``InferenceRequest`` use.
* Breaking: ``TERMINATION_CANCELED`` is ``"canceled"`` (``TERMINATION_CANCELLED``,
  ``"cancelled"`` before), spelled like ``action_msgs/GoalStatus.STATUS_CANCELED``.
* Breaking: ``messages_written`` is ``uint32`` everywhere, like the other counts.
* The status and result messages declare their action's named values:
  ``TERMINATION_*`` on each result, ``OUTCOME_*`` on ``ManageHILEpisodeResult``
  and ``ManageHILEpisodeStatus``, and the new ``CONTROL_POLICY`` and
  ``CONTROL_TELEOP`` for ``control_source`` on ``ManageHILEpisodeStatus`` and the
  ``ManageHILEpisode`` feedback. A client watching ``~/status`` or ``~/result``
  sees them with ``ros2 interface show``.
* The package builds no C++ of its own: the compile options and template lint
  comments are gone from ``CMakeLists.txt``. ``StartRecording`` has a header
  comment, and ``package.xml`` says it holds services too.
* **Added ``LabelEpisode``**, the HIL manager's ``~/label_episode`` service:
  an ``outcome`` (``success``, ``failure`` or ``unlabeled``) and whether to
  also end the episode, answered with ``accepted`` and ``message`` as
  ``StartHILEpisode`` is.
* ``ManageHILEpisode`` and ``StartHILEpisode``: ``max_duration_s`` 0.0 uses the
  node's ``default_max_duration_s``, not a contract default as the comment said.
* **Added ``InferenceRequest`` and ``InferenceReply``** for a policy runner
  and an inference node: one observation in the framework's feature names,
  and the chunk of actions predicted for it. The request also carries the
  plan the robot is still playing (``plan_reply_id``, ``plan_played``,
  ``plan_rows``, ``plan_remaining``, ``plan_delay``), in robot units, for a
  model that continues it. The package now depends on ``sensor_msgs``.
* ``RecordEpisode``, ``RecordEpisodeResult``, ``ManageHILEpisode`` and
  ``ManageHILEpisodeResult`` document what else ``message`` carries: the
  observation and action topics that recorded nothing, and for an episode,
  the recording's message as ``recorder: ...``.
* **Added ``RecordEpisodeStatus``/``RecordEpisodeResult`` and
  ``RunPolicyStatus``/``RunPolicyResult``** for the recorder's and policy
  runner's ``~/status`` and ``~/result`` topics: the action feedback and
  result fields, visible to clients that started work through a service.
* Added ``ManageHILEpisodeStatus``/``ManageHILEpisodeResult`` for the
  human-in-the-loop manager's ``~/status`` and ``~/result`` topics.
  ``ManageHILEpisode`` and ``StartHILEpisode`` stay here: one interface package
  for every Rosetta ROS 2 node, like ``nav2_msgs`` and ``moveit_msgs``.
* **Breaking: ``bool success`` removed from every action result.** It meant
  three different things at once -- did the goal run to term, did anything
  break, and did the robot do the task -- and disagreed with the goal's
  ``GoalStatus`` on the most common path: cancelling a recording, the only way
  to end an untimed one, reported the take as a failure. ``GoalStatus`` is now
  the sole mechanics signal.
* **Added ``string termination_reason``** to ``RecordEpisode``, ``RunPolicy``,
  and ``ManageHILEpisode``, with the legal values declared as string constants in
  each ``.action``. ``SUCCEEDED`` means the work reached a defined end,
  ``CANCELED`` that a client took it away, ``ABORTED`` that the server stopped
  it; ``termination_reason`` says which of those, exactly.
* **Added ``string outcome`` to ``ManageHILEpisode``** (result and feedback):
  whether the robot did the task, as ``success``, ``failure``, or
  ``unlabeled``. Independent of how the episode ended. Previously this was only
  implicit in ``final_reward``, where an unlabeled episode was
  indistinguishable from a classifier honestly reporting ``0.0``.
* ``RecordEpisode`` feedback gained ``elapsed_s`` and dropped
  ``seconds_remaining``. Time remaining needed a ``-1`` sentinel to describe the
  common case (no limit), and now that ``max_duration_s`` is on the goal a
  client that set one can subtract for itself.
* **Breaking: ``status`` removed from all three feedback messages.** It was a
  hardcoded constant at every publish site, advertising states ("starting",
  "stopping") that were never emitted. Feedback arriving at all is the "running"
  signal; ``GoalStatus`` and ``termination_reason`` cover the end.
* ``message`` now carries only the detail of something going wrong, and is empty
  on a clean end rather than restating ``termination_reason`` or
  ``messages_written``. A non-empty ``message`` is a signal.
* **Added ``float64 max_duration_s`` to the ``RecordEpisode`` and ``RunPolicy``
  goals** (``0.0`` = use the node default), matching ``ManageHILEpisode``. Duration
  was a node parameter only, so a timed recording needed a ``ros2 param set``
  first -- and two clients alternating between goals raced on that write.
  ``RunPolicy`` gained ``TERMINATION_TIMEOUT`` accordingly.
* Added ``StartPolicy`` so callers that cannot route to the hidden ``_action/*``
  services can start policy inference, matching ``StartRecording``. The
  ``StartRecording`` and ``StartPolicy`` take the node defaults and carry no
  duration: a caller that needs per-run control sends a goal.
  ``StartHILEpisode`` mirrors the whole ``ManageHILEpisode`` goal, duration and
  reward threshold included, since an episode started from a dashboard needs
  both.
* ``StartHILEpisode``'s note updated: an episode is ended through
  ``label_episode`` or abandoned through ``cancel_episode``; the single
  ambiguous ``stop_episode`` service is gone.

0.2.0 (2026-07-24)
------------------
* Version aligned with the rest of the Rosetta package set: a matching minor
  version denotes a compatible set. Supersedes the placeholder ``0.0.0``,
  which ``bloom`` rejects.
* ``StartHILEpisode`` returns once the episode has started rather than
  blocking for its duration, which would hold an executor thread. Results come
  from the ``ManageEpisode`` action result; stop through the
  ``stop_episode`` service.
* Added ``ManageEpisode`` and ``StartHILEpisode`` for human-in-the-loop
  episodes, and ``StartRecording`` for callers that cannot route to the hidden
  ``_action/*`` services (the Foxglove extension, the keyboard controller).
* CI moved to ``industrial_ci``.

0.0.0
-----
* Initial version. Never tagged or released.
