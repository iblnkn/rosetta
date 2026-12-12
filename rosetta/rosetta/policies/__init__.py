# Copyright 2025 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
The policy seam: running a trained policy against a live robot.

A policy runner, to Rosetta, implements :class:`~.protocols.PolicyRunner`: it drives a
policy against a live robot through a
:class:`~rosetta.frames.protocols.FrameIO` (inference). ``policy_runner_node``
loads the runner it names and hosts it through a :class:`~.protocols.RunnerHost`.

Runners are resolved by name from setuptools entry points, so this package
never imports a framework, and no framework ever imports the robot side.
Core registers one, ``chunk`` (:class:`~.chunk_runner.ChunkPolicyRunner`): it plays action
chunks from a model in another process, for any framework whose model
answers an :class:`~.inference.InferenceRequest`, so the robot needs no framework
installed. A framework that runs its policy on the robot itself registers
its own. The registered object must be a class with a zero-argument
constructor implementing the protocol; the loader validates this
structurally at load time and fails fast otherwise. A package registers
itself like so::

    # in the package's setup.py / pyproject.toml
    entry_points={
        'rosetta.policy_runners': [
            'myframework = myframework_rosetta.policy_runner:MyPolicyRunner',
        ],
    }

This seam imports only lower layers of core (:mod:`rosetta.contract`,
:mod:`rosetta.frames`), never :mod:`rosetta.robots` or :mod:`rosetta.data`.
A framework that hosts a live run itself opens its robot through
:func:`rosetta.robots.protocols.load_robot_interface` and ``connect``; it
never imports a robot interface package.

A runner whose framework runs the model elsewhere reaches it through an
:class:`~.inference.InferenceLink` from its host. The model on the other end is a
:class:`~.protocols.PolicyModel`, registered under ``rosetta.policy_models`` and hosted
by ``inference_node``, so inference is its own job and process.

Modules: :mod:`.protocols` is what a runner *implements* (the protocol and
the value types it exchanges); :mod:`.registry` is how the hosting node
*resolves* one (or a model) by name at runtime; :mod:`.inference` holds the
request and reply types a runner and a model exchange, and the link between
them; :mod:`.chunking` schedules action chunks on the robot,
:mod:`.chunk_runner` is the runner built on it, and :mod:`.classifier_runner`
publishes one reward per tick instead; :mod:`.link_io` is what a runner sends
its model and accepts back. This ``__init__`` imports nothing; import from the
modules directly.
"""
