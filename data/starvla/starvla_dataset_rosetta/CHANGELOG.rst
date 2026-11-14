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
  trains on one action vector and would never learn the other.
