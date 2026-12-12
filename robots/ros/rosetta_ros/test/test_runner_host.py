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

"""RosRunnerHost: a runner's settings are the hosting node's parameters."""

import time

import pytest
from rclpy.node import Node
from rclpy.parameter import Parameter

from rosetta.policies.inference import InferenceRequest
from rosetta_ros.runner_host import RosRunnerHost


@pytest.fixture
def node():
    n = Node("runner_host_test")
    yield n
    n.destroy_node()


def test_declaring_an_existing_name_is_a_no_op(node):
    """Hosts declare shared settings first, and setup() may run again after cleanup."""
    host = RosRunnerHost(node)
    host.declare("steps", 50)
    host.declare("steps", 99)
    assert host.get("steps") == 50


def test_read_only_reaches_the_parameter(node):
    RosRunnerHost(node).declare("device", "cpu", read_only=True)
    (result,) = node.set_parameters([Parameter("device", value="cuda")])
    assert not result.successful
    assert node.get_parameter("device").value == "cpu"


def test_a_link_waits_the_hosts_inference_timeout_read_at_each_request(node):
    """The host declares inference_timeout_s when it hands out a link, and the link applies the current value."""
    host = RosRunnerHost(node)
    link = host.inference_link("/nobody")
    try:
        assert node.get_parameter("inference_timeout_s").value == 5.0
        node.set_parameters([Parameter("inference_timeout_s", value=0.2)])
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="No inference node is listening on /nobody/request"):
            link.infer(InferenceRequest("s", "r1", "", {}))
        assert time.monotonic() - started < 2.0  # the 0.2 s, not the default 5 s
    finally:
        host.close()
