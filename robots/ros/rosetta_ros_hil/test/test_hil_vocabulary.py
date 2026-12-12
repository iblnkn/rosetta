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

"""ManageHILEpisode declares every reason and outcome the HIL manager produces, and LabelEpisode the outcomes it takes.

The shared reasons come from Rosetta's node toolkit; ManageHILEpisode must spell
them the same way, and add its own on top.
"""

from rosetta_interfaces.action import ManageHILEpisode
from rosetta_interfaces.srv import LabelEpisode
from rosetta_ros import goals
from rosetta_ros_hil import hil_episode

PRODUCED = {
    goals.TERMINATION_STOPPED,
    goals.TERMINATION_TIMEOUT,
    goals.TERMINATION_CANCELED,
    goals.TERMINATION_NODE_DEACTIVATED,
    goals.TERMINATION_ERROR,
    hil_episode.TERMINATION_TIMEOUT,
    hil_episode.TERMINATION_REWARD_THRESHOLD,
}


def _declared(prefix):
    return {getattr(ManageHILEpisode.Result, n) for n in dir(ManageHILEpisode.Result) if n.startswith(prefix)}


def test_every_reason_the_manager_produces_is_declared():
    assert PRODUCED <= _declared("TERMINATION_")


OUTCOMES = {hil_episode.OUTCOME_SUCCESS, hil_episode.OUTCOME_FAILURE, hil_episode.OUTCOME_UNLABELED}


def test_outcome_vocabulary():
    assert _declared("OUTCOME_") == OUTCOMES
    labels = {getattr(LabelEpisode.Request, n) for n in dir(LabelEpisode.Request) if n.startswith("OUTCOME_")}
    assert labels == OUTCOMES


def test_control_vocabulary():
    """The control_source values a client sees are the ones the manager publishes."""
    declared = {
        getattr(ManageHILEpisode.Feedback, n) for n in dir(ManageHILEpisode.Feedback) if n.startswith("CONTROL_")
    }
    assert declared == {c.value for c in hil_episode.Control}
