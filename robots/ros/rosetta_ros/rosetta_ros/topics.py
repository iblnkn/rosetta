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

"""Topic names and QoS: the prefix rule every remap shares, and contract ``qos`` parsing.

Contract loading validates ``qos`` mappings through
:meth:`~rosetta_ros.interface.Ros2Interface.validate_qos` without a running
node, so this module needs rclpy's QoS types but no node.
"""

from __future__ import annotations

from typing import Any

from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    LivelinessPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

__all__ = [
    "prefixed_topic",
    "qos_profile_from_dict",
]


def prefixed_topic(prefix: str, topic: str) -> str:
    """``topic`` moved under ``prefix``: the one rule every remap and mux side shares.

    ``("/hil/policy", "/cmd_vel")`` and ``("/hil/policy/", "cmd_vel")`` both give
    ``/hil/policy/cmd_vel``. An empty ``prefix`` leaves ``topic`` unchanged.
    """
    if not prefix:
        return topic
    return f"{prefix.rstrip('/')}/{topic.lstrip('/')}"


# Contract qos maps straight onto rclpy's QoS policies, and the value strings
# ARE rclpy's own short keys, so parsing delegates to rclpy rather than keeping
# a private vocabulary in sync. Every short-key (enum) QoS policy is accepted.
# reliability and durability gate whether a subscription connects at all
# (best_effort sensors, latched config). history and depth shape the queue.
# liveliness covers publisher-liveliness assertion. The three Duration-valued
# policies (deadline, lifespan, liveliness_lease_duration) are deliberately
# omitted. They have no short-key form, so accepting them would mean inventing
# a seconds-to-Duration convention, which is the custom handling this avoids.
_QOS_ENUMS = {
    "reliability": ReliabilityPolicy,
    "durability": DurabilityPolicy,
    "history": HistoryPolicy,
    "liveliness": LivelinessPolicy,
}
_ALLOWED_QOS_KEYS = _QOS_ENUMS.keys() | {"depth"}
QOS_DEPTH_MAX = 2**31 - 1
"""The deepest history a DDS QoS holds: its depth is a signed 32-bit int. 0 asks for the system default."""


def qos_profile_from_dict(d: dict[str, Any] | None) -> QoSProfile:
    """
    Convert a contract ``qos`` mapping to a ROS QoS profile.

    Accepted keys are the four short-key (enum) QoS policies plus ``depth``:
    ``reliability`` (reliable/best_effort), ``durability``
    (volatile/transient_local), ``history`` (keep_last/keep_all),
    ``liveliness`` (automatic/manual_by_topic), and ``depth`` (int, default
    10). Policy values parse via rclpy's own short-key lookup, so there is no
    private QoS vocabulary to keep in sync. ``None`` and ``{}`` yield
    ``QoSProfile(depth=10)`` (rclpy's default profile).

    Raises
    ------
        ValueError: On an unknown key, an unrecognized policy value, or a
            non-integer depth. Contract loading runs this on every declared
            qos mapping and catches ValueError, so a typo dies at load with
            contract context instead of silently becoming the default policy.
            A mistyped ``reliability`` key would otherwise leave a best_effort
            sensor on the reliable default and receive nothing.

    """
    d = d or {}
    unknown = sorted(d.keys() - _ALLOWED_QOS_KEYS)
    if unknown:
        raise ValueError(f"Unknown qos key(s) {unknown}. Allowed: {sorted(_ALLOWED_QOS_KEYS)}")

    policies = {}
    for key, enum_cls in _QOS_ENUMS.items():
        if key in d:
            # Exact short names only: get_from_short_key alone would accept any case.
            value = d[key]
            if value not in enum_cls.short_keys():
                raise ValueError(f"Invalid qos {key} {value!r}. Valid: {enum_cls.short_keys()}")
            policies[key] = enum_cls.get_from_short_key(value)

    depth = d.get("depth", 10)
    if isinstance(depth, float) and depth.is_integer():
        depth = int(depth)
    if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= QOS_DEPTH_MAX:
        raise ValueError(f"Invalid qos depth {depth!r}: must be an integer from 0 to {QOS_DEPTH_MAX}")
    return QoSProfile(depth=depth, **policies)
