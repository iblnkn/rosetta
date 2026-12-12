^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package starvla_rosetta
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Forthcoming
-----------
* First release, experimental. ``StarVLAPolicyModel``, registered as
  ``starvla`` under ``rosetta.policy_models``, asks a starVLA policy server
  for each chunk over its websocket protocol, written against starVLA
  commit ``312fac8``. The images, the state keys and the contract come from
  what ``rosetta-starvla-serve`` sends at connect, or from
  ``model.image_keys`` and ``model.state_keys``. A state of another width
  than the checkpoint's, and a depth image, are refused. A dropped
  connection is opened again and the request sent once more. A reply that
  times out ends its connection, so it can't answer the next request.
  ``server.reply_timeout_s`` defaults to 5 s, the runner's
  ``inference_timeout_s``. Keepalive pings are off, since the server
  answers none while it infers. Needs ``websockets>=15``.
