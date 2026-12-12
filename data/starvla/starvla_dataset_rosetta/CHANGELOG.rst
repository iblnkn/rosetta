^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package starvla_dataset_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* First release, experimental. ``rosetta-starvla-modality`` writes starVLA's
  ``meta/modality.json`` into a Rosetta LeRobot port, from its embedded
  contract. ``rosetta-starvla-train`` runs starVLA's own trainer on such
  ports, registering them with starVLA's registries. The modality groups
  are the contract's: a source's ``group``, else a name derived from its
  topic or key. Every numeric observation key is a state group under its
  own column.
* A contract with an action key other than ``action`` is refused: starVLA
  trains on one action vector and would never learn the other. So is one
  with a depth camera, which starVLA would read as RGB video.
* ``rosetta-starvla-train`` trains on ports of one robot type and layout,
  since starVLA keeps every new embodiment's statistics under one tag, and
  writes ``rosetta_contract.yaml`` and ``rosetta_modality.json`` into the
  run directory. Its DataConfig gives each group's width, which starVLA's
  server needs to split groups of different widths.
* ``rosetta-starvla-serve`` runs starVLA's own policy server on such a run:
  it registers the run's layout again, normalizes each request's state as
  training did (or drops it when the run trained without state), and adds
  the contract and the contract keys the checkpoint takes to the metadata
  a client gets when it connects. Written against starVLA commit
  ``312fac8``, and run once there: train, serve and ``inference_node``.
* The task goes under starVLA's flat annotation key,
  ``human.action.task_description``, and ``rosetta-starvla-modality``
  removes starVLA's step cache (``meta/steps_data_index.pkl``), whose key
  leaves the modality out.
