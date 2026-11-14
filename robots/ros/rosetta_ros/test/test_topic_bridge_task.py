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

"""A live frame carries the contract's task the way a ported frame does.

The porter stamps each frame with the latest string on a task topic
(``test_task_from_topic.py``). Live, the bridge follows the same channels by
the rule core's ``TaskSource`` applies: a string is the task from then on, a
message without a string ``data`` is ignored, and before any string the frame
has no ``task`` so the run's own task applies. Between runs the task clears,
unless its channel is latched, as observation streams do.
"""

from types import SimpleNamespace

import pytest
from rclpy.lifecycle import LifecycleNode
from std_msgs.msg import String

from rosetta.contract.schema import Channel
from rosetta_ros.topic_bridge import TopicBridge

VOLATILE = Channel(topic="/task", type="std_msgs/msg/String")
LATCHED = Channel(topic="/task", type="std_msgs/msg/String", qos={"durability": "transient_local", "depth": 1})


@pytest.fixture
def bridge_on(rclpy_ctx):
    made = []

    def make(channel):
        node = LifecycleNode("bridge_task_host")
        bridge = TopicBridge([], [], fps=10, task_channels=[channel])
        bridge.setup(node)
        made.append((bridge, node))
        return bridge

    yield make
    for bridge, node in made:
        bridge.teardown()
        node.destroy_node()


def test_the_frame_carries_the_latest_string_on_a_task_channel(bridge_on):
    bridge = bridge_on(VOLATILE)
    assert "task" not in bridge.sample_frame()  # nothing yet: the run's own task applies
    bridge._on_task(SimpleNamespace(data=3), channel=VOLATILE)  # not a string: ignored, as the porter does
    assert "task" not in bridge.sample_frame()
    bridge._on_task(String(data="pick up the cube"), channel=VOLATILE)
    bridge._on_task(String(data="place it in the bin"), channel=VOLATILE)
    assert bridge.sample_frame()["task"] == "place it in the bin"
    assert bridge.sample_frame()["task"] == "place it in the bin"  # held


@pytest.mark.parametrize(("channel", "kept"), [(VOLATILE, False), (LATCHED, True)], ids=["volatile", "latched"])
def test_a_new_run_forgets_the_task_unless_its_channel_is_latched(bridge_on, channel, kept):
    bridge = bridge_on(channel)
    bridge._on_task(String(data="pick up the cube"), channel=channel)
    bridge.reset_state()
    assert ("task" in bridge.sample_frame()) is kept
