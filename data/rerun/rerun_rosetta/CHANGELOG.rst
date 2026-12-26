^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package rerun_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* Breaking: a sample's action is the one in force a tick after its
  observations, as ``rosetta_port`` pairs them (see ``rosetta``'s changelog).
  An episode has one sample less, and a saved manifest must be deleted to
  rebuild it. A stats layer written earlier counts one frame more per episode.
* A window that looks back no longer reaches ticks from before every
  observation had a sample. An episode whose camera started late gave its
  first samples states or actions that no ported frame holds.
* Requires ``rerun-sdk>=0.41,<0.42``. ``rerun-sdk`` 0.46 no longer exports
  ``rerun.experimental.dataloader.Manifest``, which the reader imports.
* ``RerunReader.read`` and ``ContractFrames.read`` take ``keys=`` (keyword
  only) and fetch only those keys' fields. A key the contract doesn't give
  raises ``ValueError``.
* Breaking: the package ``__init__`` imports nothing. Import from the
  modules: ``rerun_rosetta.dataset`` (``contract_dataset``,
  ``ContractFrames``), ``rerun_rosetta.reader`` (``RerunReader``),
  ``rerun_rosetta.query`` (``compile_contract``, ``CompiledQuery``),
  ``rerun_rosetta.layout`` (``RecordingLayout``, ``load_layout``) and
  ``rerun_rosetta.stats`` (``write_stats_layer``, ``load_stats``,
  ``stats_layer_name``).
* The ``ros2`` recording layout is built in: ``rerun_rosetta.ros2_layout``
  (``Rosbag2RrdLayout``, ``MessageView``), registered by this package under
  ``rerun_rosetta.layouts``, describes bags written by
  ``rosbag2_storage_rrd``. It was ``rosetta_ros.offline.rrd_layout``. Every
  other reader of a rosbag2 bag goes through rosbag2; this package reads the
  ``.rrd`` files directly, so it owns their layout. ``rosetta_ros`` no longer
  registers into ``rerun_rosetta.layouts``. The package declares ``pyyaml``,
  which the layout imports.
* Stats layers hold a depth key's 65536-bin histogram, merged through core.
* A stats layer is named by core's ``contract_digest``, not a hash of the
  contract file's text, so editing a comment no longer recomputes it. Layers
  written before are computed again once under their new name.
* The reader takes each episode's task from the recording layout
  (``RecordingLayout.task_column`` and ``task``). The ``ros2`` layout reads
  the task the recorder stored under ``rosetta.task``, with core's
  ``recording_task``. Stats layers merge through core's ``merge_stats``.
* The reader applies the contract's episode plan from core
  (``rosetta.frames.recording``): the streams it reads, the warmup gate and
  what an unrecorded stream does come from there, as they do for the
  porter. A recorded message that fails to decode is now dropped with a
  warning, as the porter drops it, instead of ending the epoch.
* ``RerunReader``, the ``rerun`` frame reader: ``rosetta-lerobot-train
  --rosetta.reader=rerun`` trains any LeRobot policy on a Rerun catalog. It
  serves samples by index through Rerun's map-style dataset, one catalog query
  per batch, or streams them in the order of its ``shuffle`` (``sample``,
  ``block`` with ``shuffle_buffer``, or ``none``). ``frame_index`` and
  ``timestamp`` count from an episode's first frame after warmup, as the port
  numbers them. ``index`` counts only the sample starts Rerun keeps, so where
  windows trim it runs behind a ported dataset's. Each episode's task is the
  task stored in the recording. Windows are trimmed at episode
  edges, so ``<key>_is_pad`` is always false, and a recording too short for
  the windows isn't an episode. A contract with a ``tasks`` section is
  refused.
* Window offsets go to Rerun in whole steps of ``round(1e9 / fps)``. As
  ``k / fps`` seconds, an observation history at a rate such as 15 fps put
  every sample a nanosecond before its tick, so it was numbered one frame low
  and missed a message stamped on the tick. Breaking: a saved manifest for a
  windowed contract at 15, 30 or 60 fps no longer matches. Delete it to
  rebuild.
* ``RerunReader``, ``write_stats_layer`` and ``load_stats`` skip a segment
  with no data for an observation stream, with a warning, as the porter skips
  such an episode. ``layout.observation_starts`` does the check.
  ``load_stats`` takes ``segments``, by default those segments.
* ``ContractFrames`` gains ``read(rows)``, ``positions()``, ``reseed(seed)``
  and ``index_name``. ``ContractFrames(positions=True)`` adds each sample's
  segment and tick.
* A windowed field's decoded values are cached per window tick, up to
  ``DEFAULT_CACHE_BYTES`` per stream and worker, so a tick is decoded once
  rather than once for every sample whose window covers it. Every sample gets
  its own copy of a cached value.
* Breaking: ``rerun_rosetta.stats`` no longer defines ``QUANTILES`` and
  ``quantile_name``. Import them from ``rosetta.data.stats``, which now holds
  the stats math.
* Breaking: ``examples/train_act.py`` is removed. ``rosetta-lerobot-train``
  replaces it for every LeRobot policy.
