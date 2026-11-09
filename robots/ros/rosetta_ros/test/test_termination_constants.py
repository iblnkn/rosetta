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

"""Each action must declare every reason its own server can produce.

A reason a client cannot name is a reason it cannot branch on. The .action
files are the single source of these values -- ``goals`` binds them
rather than restating them -- so what is left to check is coverage: that
``RecordEpisode`` declares everything the recorder can report, and so on.
"""

import pytest

from rosetta_interfaces.action import ManageHILEpisode, RecordEpisode, RunPolicy
from rosetta_ros import goals

# What each action's server can produce, as the node code decides it.
PRODUCED = {
    RecordEpisode.Result: {
        goals.TERMINATION_STOPPED,
        goals.TERMINATION_TIMEOUT,
        goals.TERMINATION_CANCELED,
        goals.TERMINATION_NODE_DEACTIVATED,
        goals.TERMINATION_ERROR,
    },
    RunPolicy.Result: {
        goals.TERMINATION_COMPLETED,
        goals.TERMINATION_TIMEOUT,
        goals.TERMINATION_CANCELED,
        goals.TERMINATION_NODE_DEACTIVATED,
        goals.TERMINATION_ERROR,
    },
}


def _declared(result_type, prefix):
    return {getattr(result_type, name) for name in dir(result_type) if name.startswith(prefix)}


@pytest.mark.parametrize(
    "result_type", [RunPolicy.Result, ManageHILEpisode.Result], ids=["RunPolicy", "ManageHILEpisode"]
)
def test_a_shared_reason_has_the_same_value_in_every_action(result_type):
    # Each .action declares its own string literals, so `timeout` could easily
    # become `timed_out` in one of them. goals binds each shared name from
    # RecordEpisode (`completed` from RunPolicy), so comparing RecordEpisode
    # with it proves nothing; this stops the other actions drifting from it.
    # ManageHILEpisode is here because the HIL manager reports goals' values.
    for name in dir(result_type):
        if not name.startswith("TERMINATION_") or not hasattr(goals, name):
            continue
        assert getattr(result_type, name) == getattr(goals, name), (
            f"{result_type.__name__}.{name} disagrees with goals.{name}"
        )


@pytest.mark.parametrize(("result_type", "produced"), list(PRODUCED.items()))
def test_every_reason_a_server_produces_is_declared(result_type, produced):
    assert produced <= _declared(result_type, "TERMINATION_")
