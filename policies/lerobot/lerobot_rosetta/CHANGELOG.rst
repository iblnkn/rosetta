^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package lerobot_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* The model serves the observations a request carries, at the shapes they
  arrive in, under the names the checkpoint was trained to read them by: the
  rename map ``lerobot-train --rename_map`` saved in its preprocessor. A
  SmolVLA fine-tuned from ``lerobot/smolvla_base`` onto ``camera1`` and
  ``camera2`` deploys with the cameras the robot has. A key the checkpoint
  doesn't take is left out, and the model logs what it serves. A request the
  policy can't take is refused with LeRobot's reason.
* A relative-action checkpoint whose stored contract groups its state and
  action in another order fails configure: LeRobot adds ``state[i]`` to
  ``action[i]``, so each action group must sit where its state group does.
* A relative-action checkpoint whose stored contract's state and action
  values differ in units fails configure. Without a stored contract it loads
  with a warning that nothing could be checked.
* ``LeRobotPolicyModel.capabilities()`` reports LeRobot's own for the loaded
  checkpoint: one observation frame, the chunk size, the kinds of question
  it answers with ``model.language`` on, and the contract stored with the checkpoint, read where a Hub id
  resolved to its snapshot.
* ``execution.rtc_mode`` (``guided`` or ``trained``) predicts each chunk with
  LeRobot's real-time chunking, continuing the plan the request carries. The
  model keeps the model-space actions of its recent replies and continues the
  one the plan names; nothing new crosses the wire. ``execution.rtc_horizon``
  sets how many queued actions a chunk continues. Off by default.
* ``LeRobotPolicyModel`` answers a request's question with LeRobot's
  ``PolicyRunner.query`` (``vqa``, ``next_subtask``), under the question's
  kind and with no actions, for a checkpoint with a text head and
  ``model.language`` on. The reward classifier refuses questions.
* Fixed: a reward classifier sees each image as it was trained on. The model
  runs the preprocessor ``lerobot-train`` saves in the checkpoint
  (``classifier_preprocessor.json``), which normalizes images with the
  training data's stats; before, it was given images scaled to [0, 1] but
  not normalized. Breaking: a classifier checkpoint without that file fails
  configure, naming it.
* ``model.language`` asks a checkpoint with a text head for the text it
  predicts beside its actions, which the reply carries by style
  (``subtask``, ``plan``, ``memory``). Off by default; a checkpoint without
  a text head fails configure.
* A checkpoint with a one-channel (depth) visual input is refused at
  configure with a message naming it: LeRobot 0.7.0 serves RGB inputs only.
* ``LeRobotPolicyModel`` loads a checkpoint with LeRobot's ``load_deployment``
  itself, where it had a copy of it. ``model.tf32``, ``execution.n_action_steps``
  and the warmup calls are LeRobot's.
* **Breaking: the model only.** ``LeRobotPolicyRunner`` and the ``lerobot``
  entry under ``rosetta.policy_runners`` are removed. Core's ``chunk`` runner
  plays LeRobot's chunks with the same ``inference.*`` parameters (minus
  ``chunk_merge``), and ``policy_runner_node`` runs it by default, so this package
  is needed only on the machine that runs ``inference_node``. The package no
  longer depends on ``lerobot_dataset_rosetta``.
* **Built on LeRobot 0.7, with the model in its own node.** Requires
  ``lerobot>=0.7,<0.8``. ``LeRobotPolicyRunner`` asks ``inference_node`` for
  action chunks through ``RunnerHost.inference_link`` and schedules them with
  LeRobot's ``ChunkRuntime``. ``LeRobotPolicyModel``, registered as ``lerobot``
  under ``rosetta.policy_models``, loads a checkpoint the way LeRobot's
  ``load_deployment`` does and predicts with LeRobot's ``PolicyRunner``. A
  ``reward_classifier`` checkpoint answers with one reward per observation.
  Breaking: ``policy_server.py``, ``classifier_server.py``, their console
  scripts and the ``grpcio`` dependency are removed, and the runner parameters
  ``server_address``, ``policy_type``, ``policy_device``,
  ``launch_local_server``, ``server_startup_timeout_sec``,
  ``actions_per_chunk``, ``chunk_size_threshold`` and ``aggregate_fn_name``
  are gone. LeRobot's chunking settings replace them as ``inference.*``
  parameters, and the model's as ``model.*`` and ``execution.*`` on
  ``inference_node``.
* The runner sends observations under the contract's keys, the feature names
  the porter wrote, so more than one numeric observation key reaches the
  model. A contract still needs one action key.
* A run ends with ``termination_reason: error`` when the model's action
  width differs from the contract's.
* An image of another size than the checkpoint's is refused by name instead
  of resized.
* The model takes features in device memory and copies them to the host,
  since LeRobot 0.7's ``PolicyRunner`` reads numpy. It predicts with the
  runner ``load_deployment`` returns, which carries the ``robot_type`` of the
  contract stored with the checkpoint into each batch.
* ``LeRobotPolicyRunner.find_contract`` follows a checkpoint to its training
  dataset's contract, which ``policy_runner_node`` uses when
  ``contract_path`` is empty. ``lerobot_rosetta`` now depends on
  ``lerobot_dataset_rosetta``, where that search lives.
* Breaking: the dataset writer moved to the new package
  ``lerobot_dataset_rosetta``. ``rosetta_port`` still finds it as ``lerobot``
  once that package is installed; code importing
  ``lerobot_rosetta.dataset_writer`` imports
  ``lerobot_dataset_rosetta.dataset_writer`` instead.

0.2.0 (2026-07-24)
------------------
* First release. The package was split out of ``rosetta`` so the core imports
  no ML framework; it enters the set at 0.2.0 because a matching minor version
  across the Rosetta packages denotes a compatible set.
* ``LeRobotDatasetWriter`` registered on the ``rosetta.dataset_writers``
  entry-point group, and ``LeRobotPolicyRunner`` on
  ``rosetta.policy_runners``.
* ``rosetta_policy_server``: preload-and-cache wrapper over LeRobot's stock
  async-inference policy server. The stock server reloads the checkpoint on
  every client handshake; this one loads it once and reuses it while the
  requested ``(policy_type, pretrained_name_or_path, device)`` is unchanged.
* ``rosetta_classifier_server``: the reward-classifier variant, scoped to
  ``reward_classifier`` and calling its real ``predict_reward()``.
* Both servers accept preload flags that load the model *before* the port is
  bound, so a socket-level readiness check implies the model is ready.
* The dataset writer embeds the contract as a sidecar
  (``meta/rosetta_contract.yaml``) when porting, so a checkpoint can resolve
  its own contract at deployment.
