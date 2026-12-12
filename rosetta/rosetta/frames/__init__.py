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
Frames: the shared language every part of Rosetta speaks.

A *frame* is one synchronized sample of every contract key at a single
instant: a dict ``{contract_key: array | str}`` covering all modalities
at once (images, joint state, ...), emitted once per tick of the clock set by
the contract's ``fps``. Arrays are numpy, except that an image the transport
delivered in device memory stays there (:mod:`rosetta.arrays`). This is
the LeRobot sense of the word (one row of a ``LeRobotDataset``,
``add_frame()``), NOT a ROS/tf coordinate frame
(``base_link``, ``map``, ...). This package has nothing to do with spatial
transforms.

The frame dict is the only value exchanged between a robot and a dataset or
a policy. This package owns everything they must agree on, with no ROS or
learning-framework dependencies:

- :mod:`.layout` (``FrameLayout``): contract keys <-> flat vectors. The single
  source of truth for frame assembly and splitting.
- :mod:`.resample` (``StreamBuffer``): async messages -> fixed-rate frames.
  Live inference and offline bag conversion share it, so recorded and live
  frames match sample-for-sample by construction.
- :mod:`.codecs`: running decoders and encoders (message <-> array); the
  registry itself is :mod:`rosetta.codecs`.
- :mod:`.protocols` (``FrameIO``, ``Connection``, ``RobotClock``): the
  duck-typed surface a live robot presents to a policy.
- :mod:`.pacing` (``Ticks``): one loop turn per frame period on the robot's
  clock, simulated or not, for a runner's tick loop or a framework's.

With :mod:`rosetta.contract`, this package is Rosetta's waist. The seams
(:mod:`rosetta.robots`, :mod:`rosetta.data`, :mod:`rosetta.policies`) import
these packages and the base modules, never each other. A framework hosting a
live run itself opens a :class:`~.protocols.Connection` through the robot
interface registry, without importing any middleware.

Import from the concrete modules; this ``__init__`` imports nothing.
"""
