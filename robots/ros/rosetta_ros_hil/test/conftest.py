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

"""Shared rclpy context for the whole test session, and HILEpisodeManagerNode fixtures.

rclpy.init() is global-context and process-wide — calling it a second time
before a prior call's rclpy.shutdown() raises, so test modules must not
initialize their own contexts in the shared pytest process. autouse=True so
it applies session-wide without every test file (pytest-native or
unittest.TestCase) needing to request it explicitly; unittest-style tests
can't take fixture parameters.
"""

import os
from types import SimpleNamespace

import pytest
import rclpy
from forwarder_fakes import FakePublisher
from std_msgs.msg import Int8

from rosetta_interfaces.msg import ManageHILEpisodeResult, ManageHILEpisodeStatus
from rosetta_ros_hil.hil_episode_manager_node import HILEpisodeManagerNode

# This package's tests run on their own domain, so a robot or sim on this
# machine, or another package's tests run in parallel by colcon, never shares
# their topics. Set at import, before any test creates a context.
os.environ["ROS_DOMAIN_ID"] = "82"


@pytest.fixture(scope="session", autouse=True)
def rclpy_ctx():
    rclpy.init()
    yield
    rclpy.try_shutdown()


class RecordingForwarder:
    """Stands in for the OutputForwarder setup() would create: records the human rewards published."""

    def __init__(self):
        self.rewards = []

    def publish_reward(self, value):
        self.rewards.append(value)


@pytest.fixture
def make_node(rclpy_ctx):
    """Build HILEpisodeManagerNodes with the publishers and forwarder setup() would create.

    No contract is loaded, only its fps, high so the recording's two frames
    past an episode's end cost a test nothing. Each node is destroyed after
    the test.
    """
    nodes = []

    def make(**kwargs):
        node = HILEpisodeManagerNode(**kwargs)
        node._contract = SimpleNamespace(fps=1000)
        node._status_pub = FakePublisher(ManageHILEpisodeStatus)
        node._result_pub = FakePublisher(ManageHILEpisodeResult)
        node._intervention_pub = FakePublisher(Int8)
        node._forwarder = RecordingForwarder()
        nodes.append(node)
        return node

    yield make
    for node in nodes:
        node.destroy_node()


@pytest.fixture
def node(make_node):
    return make_node()


@pytest.fixture
def child_tasks(node, monkeypatch):
    """Every child goal (recorder, policy, classifier) is accepted without a server; returns the tasks sent."""
    tasks = []
    monkeypatch.setattr(
        node,
        "_send_child_goal",
        lambda _c, goal, *a, **k: tasks.append(goal.task) or SimpleNamespace(accepted=True),
    )
    monkeypatch.setattr(node, "_cancel_child", lambda *a, **k: None)
    return tasks
