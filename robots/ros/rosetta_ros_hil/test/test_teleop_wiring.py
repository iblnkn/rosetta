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

"""Shipped contracts' teleop wiring works in the HIL manager.

Teleop input goes through the real OutputForwarder (decode with the teleop
source, encode with its target action), so a width or unit mismatch in a
shipped contract fails here instead of on every message at runtime.
"""

import pytest
from forwarder_fakes import SO_101_HIL, STAMP_NS, STONE, forwarder
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8

from rosetta.contract.schema import load_contract
from rosetta.contract.specs import iter_specs, iter_teleop_input_specs
from rosetta.frames.codecs import decode_value
from rosetta.frames.layout import FrameLayout
from rosetta_ros_hil.hil_episode import Control, ignored_events


@pytest.fixture(params=[STONE, SO_101_HIL], ids=lambda path: path.name)
def contract(request):
    return load_contract(request.param)


def _positions(msg: JointState) -> dict[str, float]:
    return dict(zip(msg.name, msg.position, strict=True))


def test_teleop_input_reaches_the_action_topic_in_its_units(contract):
    node, control = forwarder(contract)
    control.now = Control.TELEOP
    for tis, spec in zip(contract.teleop.input, iter_teleop_input_specs(contract), strict=True):
        names = sorted(path.split(".", 1)[1] for path in spec.source.select)
        leader = JointState(name=names, position=[0.1 * (i + 1) for i in range(len(names))])
        node.deliver(spec.source.channel.topic, leader)
        (command,) = node.published[tis.target]
        assert _positions(command) == pytest.approx(_positions(leader))
        # Stamped when forwarded, not with the leader's (here zero) stamp.
        assert command.header.stamp.sec * 1_000_000_000 + command.header.stamp.nanosec == STAMP_NS


def test_every_event_hil_launch_wires_is_one_the_manager_acts_on():
    """so_101_hil.yaml is the contract hil_launch defaults to; a typo'd event name would never fire."""
    assert ignored_events(load_contract(SO_101_HIL).teleop.events.select) == []


def test_the_hil_contract_records_who_drove_as_lerobots_intervention_column():
    """LeRobot's HIL datasets flag human-driven frames in a bool ``intervention`` column (its dagger rollout).

    The manager announces who drives on hil_intervention as an Int8 (1: human),
    so a ported HIL episode carries the same column, one bool per frame.
    """
    contract = load_contract(SO_101_HIL)
    specs = [s for s in iter_specs(contract) if s.key == "intervention"]
    assert [s.source.channel.topic for s in specs] == ["/hil_intervention"]
    assert FrameLayout(specs).features()["intervention"] == {"dtype": "bool", "shape": (1,), "names": None}
    assert decode_value(Int8(data=1), specs[0]).tolist() == [True]
    assert decode_value(Int8(data=0), specs[0]).tolist() == [False]
