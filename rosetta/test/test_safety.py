# Copyright 2026 Isaac Blankenau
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

"""What an action stream publishes when the policy goes quiet, by its contract's ``safety``."""

import numpy as np
import pytest

from rosetta.contract.schema import parse_contract
from rosetta.contract.specs import iter_action_specs
from rosetta.frames.safety import safety_command

CONTRACT = """
robot_type: test
robot_interface: fake
fps: 10
observations:
  observation.state:
    channel: {topic: /joint_states, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [j1]
actions:
  action:
    - channel: {topic: /a, type: fake/Vector, safety: none}
      align: {strategy: hold, timeline: arrival}
      select: [a1, a2]
    - channel: {topic: /b, type: fake/Vector, safety: zeros}
      align: {strategy: hold, timeline: arrival}
      select: [b1]
    - channel: {topic: /c, type: fake/Vector, safety: hold}
      align: {strategy: hold, timeline: arrival}
      select: [c1]
"""


@pytest.fixture
def specs(fake_interface):
    none, zeros, hold = iter_action_specs(parse_contract(CONTRACT))
    return none, zeros, hold


def test_none_publishes_nothing(specs):
    none, _, _ = specs
    assert safety_command(none, np.array([1.0, 2.0])) is None


def test_zeros_publishes_action_space_zeros_whatever_was_sent(specs):
    _, zeros, _ = specs
    assert safety_command(zeros, np.array([5.0])).tolist() == [0.0]
    assert safety_command(zeros, None).tolist() == [0.0]


def test_hold_resends_the_last_command_and_nothing_before_any(specs):
    # Zeros before the first command would drive a position-controlled arm to
    # its zero pose whenever a run ends before its first action.
    _, _, hold = specs
    assert safety_command(hold, np.array([0.7])).tolist() == [0.7]
    assert safety_command(hold, None) is None
