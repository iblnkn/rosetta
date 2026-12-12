^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package lerobot_dataset_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* ``rosetta-lerobot-train`` refuses a contract with an action key other than
  ``action``, which LeRobot drops before a policy sees it, and names any
  numeric observation key other than ``observation.state`` and
  ``observation.environment_state``, which no LeRobot policy reads.
* ``rosetta-lerobot-train`` holds the contract against the checkpoint a run
  fine-tunes (``--policy.path``) before reading any data: an input the
  checkpoint takes and the contract doesn't give is refused, and a key it
  doesn't take, a width that differs and values named otherwise than in the
  checkpoint's stored contract are logged, and so are frames that differ from
  the stored contract's, since the result then deploys only on the new one.
* ``rosetta-lerobot-train`` refuses a relative-action policy on a contract
  that groups its state and action in another order: LeRobot subtracts
  ``state[i]`` from ``action[i]``, so each action group must sit where its
  state group does.
* A relative-action policy (``use_relative_actions``) trains without porting:
  the view computes its relative action stats with LeRobot's
  ``compute_relative_action_stats``, and ``rosetta-lerobot-train`` first
  refuses a contract whose state and action values differ in units. The view
  rebuilds each episode's frames from the samples' windows, so a reader that
  trims windows still counts the last frames of each episode.
* ``rosetta-lerobot-train`` copies the contract beside the EMA weights too
  (``pretrained_model_ema/``), so either set deploys with
  ``policy_runner_node``, and copies it on the main process only.
* Fixed: ``policy_windows`` is LeRobot's own ``resolve_delta_timestamps``,
  not a copy of it, so a policy that asks images and state for different
  histories (FLUX 3, LingBot-VLA v2) gets them. The copy gave state the
  image window.
* A ``dtype: depth`` key writes a LeRobot depth map: a ``video`` feature of
  one channel, encoded with ``DepthEncoderConfig`` within the contract's
  ``range`` (every depth key must share one). ``LeRobotView`` leaves depth
  stats in metres instead of dividing by 255.
* A depth pixel with no return (NaN) is written as the range's minimum:
  LeRobot's depth video has no code for it. ``LeRobotView`` marks a depth key
  with ``info.is_depth_map``, as LeRobot reads a depth map, so
  ``use_imagenet_stats`` no longer replaces its stats with RGB ones.
* The writer's options (``vcodec``, ``streaming_encoding``, ``push_to_hub``,
  ``hub_private``, ``hub_tags``) arrive through ``rosetta_port``'s
  ``--writer-option``; ``hub_tags`` also takes a comma-separated string. An
  option the writer doesn't take is refused by name. The
  default Hub tag is ``rosetta`` alone: the writer doesn't know where the
  frames came from.
* Breaking: ``find_contract_for_pretrained`` and ``resolve_repo_file`` are
  removed. ``policy_runner_node`` reads a checkpoint's contract from the
  checkpoint directory only, which ``rosetta-lerobot-train`` fills; a
  ``lerobot-train`` checkpoint takes a copy by hand or ``contract_path``.
  ``sidecar`` keeps ``LEROBOT_CONTRACT_SIDECAR_PATH`` and
  ``READER_DATASET_NAMESPACE``.
* Requires ``lerobot[training]>=0.7,<0.8``. LeRobot 0.7 replaces Weights &
  Biases with Trackio, so pass ``--trackio.enable=false`` where
  ``--wandb.enable=false`` went.
* ``rosetta-lerobot-train`` refuses ``--rosetta.shuffle=block`` with an eval
  split while it reads its arguments, before LeRobot's own check names a
  ``--dataset.streaming`` the user never typed.
* ``LeRobotView`` serves any ``rosetta.data.readers.FrameReader`` as a LeRobot
  training dataset: each policy's windows, ``<key>_is_pad``, task and index
  columns, and metadata with the reader's stats. It is read by index, as a
  ported ``LeRobotDataset`` is, so LeRobot's own sampler picks the order.
  ``LeRobotView.select`` gives a view over some episodes, and
  ``train_eval_views`` and ``split_episodes`` apply ``--dataset.episodes`` and
  ``--dataset.eval_split`` per task, as LeRobot does. ``LeRobotStreamView``
  streams a reader in its own order instead.
* ``rosetta-lerobot-train`` runs ``lerobot-train`` on a frame reader
  (``--rosetta.reader``, ``--rosetta.contract``, and the reader's options as
  ``--rosetta.*``), and copies the contract into each checkpoint.
  ``--rosetta.shuffle=block`` streams, and refuses an eval split and
  ``--dataset.episodes``. ``--dataset.streaming=true`` without it is refused,
  since LeRobot would read an indexed view in episode order.
* ``rosetta-lerobot-train`` sets ``--dataset.repo_id`` to
  ``rosetta-lerobot-train/<reader>`` unless one is given.
  ``find_contract_for_pretrained`` never looks a repo in that namespace
  (``READER_DATASET_NAMESPACE``) up on the Hub, and warns to pass
  ``contract_path``. A model pushed to the Hub doesn't carry its contract.
* Needs ``lerobot[training]<0.6.2``, for the accelerate ``lerobot-train``
  uses, so installing it to port datasets also installs LeRobot's training
  dependencies.
* ``find_contract_for_pretrained`` reads a checkpoint's own
  ``rosetta_contract.yaml`` before following ``train_config.json``.
* First release. ``LeRobotDatasetWriter`` moved here from ``lerobot_rosetta``,
  so the data side installs without the policy runner's gRPC and inference
  dependencies. It is still registered on ``rosetta.dataset_writers`` as
  ``lerobot``. Import it from ``lerobot_dataset_rosetta.dataset_writer``.
* ``lerobot_dataset_rosetta.sidecar`` holds the contract sidecar helpers
  (``LEROBOT_CONTRACT_SIDECAR_PATH``, ``find_contract_for_pretrained`` and
  ``resolve_repo_file``), moved from ``rosetta.contract.sidecar``.
  ``find_contract_for_pretrained`` tries the training dataset's ``root``, then
  its ``repo_id``, and warns for every missing link.
