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

"""The one contract key convention: an image key starts with ``observation.images.``.

Frame dicts are keyed by contract keys (``observation.images.cam``,
``observation.state``, ``action``, ...). The prefix is the only spelling the
contract reads a meaning from, and it is LeRobot's by choice. A key's role
(state vs action) never comes from its spelling. It comes from the spec's
type, via ``KeyLayout.is_action`` in :mod:`rosetta.frames.layout`.
"""

__all__ = ["IMAGE_KEY_PREFIX"]

#: Contract-key prefix marking an image stream.
IMAGE_KEY_PREFIX = "observation.images."
