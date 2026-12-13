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

"""qos_profile_from_dict: contract-qos translation, delegated to rclpy.

Policy values parse via rclpy's own short-key lookup (no private vocabulary);
reliability, durability, history, and depth are accepted. A qos typo must still
die with a ValueError (surfaced as ContractValidationError at load), never
silently become the default policy. No rclpy.init needed — QoSProfile is plain
construction.
"""

import pytest
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    LivelinessPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

from rosetta_ros.topics import qos_profile_from_dict


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (None, QoSProfile(depth=10)),
        ({}, QoSProfile(depth=10)),
        ({"depth": 5}, QoSProfile(depth=5)),
        # Integral floats coerce: YAML writers produce 5.0.
        ({"depth": 5.0}, QoSProfile(depth=5)),
        # liveliness is a real (enum) policy too, delegated the same way.
        ({"liveliness": "manual_by_topic"}, QoSProfile(depth=10, liveliness=LivelinessPolicy.MANUAL_BY_TOPIC)),
        (
            {"reliability": "best_effort", "history": "keep_all", "durability": "transient_local", "depth": 1},
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_ALL,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        ),
    ],
)
def test_valid_mappings(d, expected):
    assert qos_profile_from_dict(d) == expected


@pytest.mark.parametrize(
    ("d", "match"),
    [
        ({"reliablity": "reliable"}, "Unknown qos key"),  # typo in the key
        ({"reliability": "best-effort"}, "Invalid qos reliability"),
        ({"history": "keep-all"}, "Invalid qos history"),
        ({"durability": "transient-local"}, "Invalid qos durability"),
        ({"depth": "ten"}, "Invalid qos depth"),
        ({"depth": "10"}, "Invalid qos depth"),
        # Past what DDS holds: rclpy accepts them, then creating the subscription fails.
        ({"depth": -1}, r"Invalid qos depth -1: must be an integer from 0 to 2147483647"),
        ({"depth": 2**31}, r"Invalid qos depth 2147483648: must be an integer from 0 to 2147483647"),
        ({"depth": 5.5}, "Invalid qos depth"),
        ({"depth": True}, "Invalid qos depth"),
        # Exact short names only: no case folding or stripping.
        ({"reliability": "BEST_EFFORT"}, "Invalid qos reliability"),
        ({"reliability": " best_effort"}, "Invalid qos reliability"),
    ],
)
def test_invalid_mappings_raise(d, match):
    with pytest.raises(ValueError, match=match):
        qos_profile_from_dict(d)
