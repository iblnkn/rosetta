^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package starvla_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* First release, experimental. ``StarVLAPolicyModel``, registered as
  ``starvla`` under ``rosetta.policy_models``, asks a starVLA policy server
  for each chunk over its websocket protocol. A reply that times out ends
  its connection, so it can't answer the next request: the next request
  opens a new one. Tested against a fake server, not yet against a real
  checkpoint.
