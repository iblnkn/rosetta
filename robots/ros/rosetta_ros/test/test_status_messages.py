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

"""The ~/status and ~/result messages carry exactly the action's feedback and result fields.

They are what clients that can't use actions see instead, so they must not
drift from the action definitions. This is the one drift check for every
message/action pair in rosetta_interfaces, rosetta_ros_hil's included.
"""

import pytest

from rosetta_interfaces.action import ManageHILEpisode, RecordEpisode, RunPolicy
from rosetta_interfaces.msg import (
    ManageHILEpisodeResult,
    ManageHILEpisodeStatus,
    RecordEpisodeResult,
    RecordEpisodeStatus,
    RunPolicyResult,
    RunPolicyStatus,
)

PAIRS = [
    (RecordEpisodeStatus, RecordEpisode, RecordEpisode.Feedback),
    (RecordEpisodeResult, RecordEpisode, RecordEpisode.Result),
    (RunPolicyStatus, RunPolicy, RunPolicy.Feedback),
    (RunPolicyResult, RunPolicy, RunPolicy.Result),
    (ManageHILEpisodeStatus, ManageHILEpisode, ManageHILEpisode.Feedback),
    (ManageHILEpisodeResult, ManageHILEpisode, ManageHILEpisode.Result),
]


@pytest.mark.parametrize(("message", "action", "action_part"), PAIRS)
def test_message_matches_the_action(message, action, action_part):
    assert message.get_fields_and_field_types() == action_part.get_fields_and_field_types()
