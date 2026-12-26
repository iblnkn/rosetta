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

"""Watchdog and safety-action TopicBridge tests against a real rclpy graph.

The safety path is the one part of the bridge that commands hardware when
something else has already gone wrong, so every branch is pinned here:
watchdog fire/disarm, the clock-reset gate, the zeros/hold/none
behavior matrix, and the invariants that back them (``_last_sent`` only holds
commands that reached the wire; ``reset_state`` forgets the previous episode).

Determinism notes: the watchdog is driven by rewinding ``_last_action_ns`` and
calling ``_on_watchdog()`` directly (established private-call style, see
test_topic_bridge_state). "Nothing was published" is asserted with a
sentinel frame on the same publisher -- per-publisher ordering means any
earlier (wrong) safety message would arrive before the sentinel -- never with
a wait-and-see window.
"""

import dataclasses
import threading

import numpy as np
import pytest
from bridge_helpers import act_spec, bridge_on_graph, obs_spec, spin_until, subscribe
from sensor_msgs.msg import JointState

from rosetta.contract.schema import SafetyBehavior
from rosetta_ros.topic_bridge import WATCHDOG_PERIODS, TopicBridge

FPS = 30
TRAJECTORY = "trajectory_msgs/msg/JointTrajectory"
TIMEOUT_NS = int(WATCHDOG_PERIODS * 1e9 / FPS)


def _rewind_past_timeout(bridge):
    assert bridge._last_action_ns is not None, "watchdog was never armed"
    bridge._last_action_ns -= 2 * TIMEOUT_NS


# -------------------- watchdog --------------------


def test_watchdog_fires_zeros_and_disarms():
    with bridge_on_graph(
        "wd_zeros", [], [act_spec("action", ["position.j1", "position.j2"], "/arm_cmd", SafetyBehavior.ZEROS)]
    ) as (
        bridge,
        _node,
        fixture_node,
        executor,
    ):
        assert bridge._watchdog_timer is not None
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])

        bridge.publish_frame({"action": np.array([1.0, 2.0])})
        _rewind_past_timeout(bridge)
        bridge._on_watchdog()
        bridge._on_watchdog()  # disarmed until the next published frame: no second send

        def sentinel_seen():
            bridge.publish_frame({"action": np.array([9.0, 9.0])})
            return [9.0, 9.0] in received["/arm_cmd"]

        assert spin_until(executor, sentinel_seen)
        assert received["/arm_cmd"].count([0.0, 0.0]) == 1, received


def test_an_action_sent_beside_a_safety_command_keeps_the_watchdog_armed():
    # The watchdog sends zeros on the executor's thread as the run, late but
    # alive, publishes on its own. The run's action is what the robot is left
    # with, so if the run then stalls the watchdog must fire again.
    with bridge_on_graph("wd_race", [], [act_spec("action", ["position.j1"], "/arm_cmd", SafetyBehavior.ZEROS)]) as (
        bridge,
        _node,
        fixture_node,
        executor,
    ):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])
        bridge.publish_frame({"action": np.array([1.0])})
        run = threading.Thread(target=bridge.publish_frame, args=({"action": np.array([2.0])},))
        spec, publisher = bridge._act_publishers[0]

        class PublisherWithARunBesideIt:
            is_activated = True

            def publish(self, msg):
                publisher.publish(msg)
                if run.ident is None:  # the safety command just went out, and is not recorded yet
                    run.start()
                    run.join(timeout=0.2)

        bridge._act_publishers[0] = (spec, PublisherWithARunBesideIt())
        _rewind_past_timeout(bridge)
        bridge._on_watchdog()
        run.join(timeout=5.0)
        assert not run.is_alive()
        bridge._act_publishers[0] = (spec, publisher)

        _rewind_past_timeout(bridge)  # the run stalls
        bridge._on_watchdog()

        assert spin_until(executor, lambda: received["/arm_cmd"][-3:] == [[0.0], [2.0], [0.0]]), received


def test_watchdog_hold_republishes_last_sent_command():
    with bridge_on_graph(
        "wd_hold", [], [act_spec("action", ["position.j1", "position.j2"], "/arm_cmd", SafetyBehavior.HOLD)]
    ) as (
        bridge,
        _node,
        fixture_node,
        executor,
    ):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])

        bridge.publish_frame({"action": np.array([1.0, 2.0])})
        _rewind_past_timeout(bridge)
        bridge._on_watchdog()

        # The real command and its held safety copy: [1, 2] exactly twice.
        assert spin_until(executor, lambda: received["/arm_cmd"].count([1.0, 2.0]) == 2), received


def test_hold_after_a_trajectory_holds_the_action_that_was_playing():
    # A trajectory channel gets the rows planned ahead; holding them would keep the arm moving.
    from trajectory_msgs.msg import JointTrajectory

    spec = _trajectory_spec("action", ["position.j1", "position.j2"], "/arm_traj")
    with bridge_on_graph("wd_traj_hold", [], [spec]) as (bridge, _node, fixture_node, executor):
        received = []
        fixture_node.create_subscription(
            JointTrajectory, "/arm_traj", lambda m: received.append([list(p.positions) for p in m.points]), 10
        )
        assert spin_until(executor, lambda: bridge._act_publishers[0][1].get_subscription_count() > 0)

        bridge.publish_frame({"action": np.array([[1.0, 2.0], [3.0, 4.0]])})
        _rewind_past_timeout(bridge)
        bridge._on_watchdog()

        assert spin_until(executor, lambda: len(received) == 2), received
        assert received == [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0]]]


def _trajectory_spec(name, names, topic):
    spec = act_spec(name, names, topic, SafetyBehavior.HOLD)
    return dataclasses.replace(
        spec, source=dataclasses.replace(spec.source, channel=dataclasses.replace(spec.source.channel, type=TRAJECTORY))
    )


def _stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def _due_ns(msg):
    """When each point is due, on the clock its stamp is on."""
    return [_stamp_ns(msg) + p.time_from_start.sec * 1_000_000_000 + p.time_from_start.nanosec for p in msg.points]


def test_a_trajectory_resends_the_rest_of_its_plan_each_tick_on_the_plans_schedule():
    # Each resend is the same schedule, so tick jitter never reaches the
    # controller. A new chunk starts a new plan. A channel that carries one
    # action gets row 0 every tick.
    from trajectory_msgs.msg import JointTrajectory

    traj = _trajectory_spec("action", ["position.j1"], "/arm_traj")
    grip = act_spec("action", ["position.g"], "/grip_cmd", SafetyBehavior.HOLD)
    with bridge_on_graph("traj_resend", [], [traj, grip]) as (bridge, _node, fixture_node, executor):
        sent = []
        fixture_node.create_subscription(JointTrajectory, "/arm_traj", sent.append, 10)
        ticks = []
        fixture_node.create_subscription(JointState, "/grip_cmd", lambda m: ticks.append(m.position[0]), 10)
        assert spin_until(executor, lambda: all(pub.get_subscription_count() > 0 for _, pub in bridge._act_publishers))

        plan = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        for k in range(3):
            bridge.publish_frame({"action": plan[k:]})  # the runner plays one row per tick
        bridge.publish_frame({"action": np.array([[7.0, 70.0], [8.0, 80.0]])})  # a new chunk arrived

        assert spin_until(executor, lambda: len(ticks) == 4 and len(sent) == 4), (ticks, sent)
        assert [[p.positions[0] for p in m.points] for m in sent] == [[1.0, 2.0, 3.0], [2.0, 3.0], [3.0], [7.0, 8.0]]
        assert ticks == [10.0, 20.0, 30.0, 70.0]
        first = _due_ns(sent[0])  # each resend is the same schedule, to the 1 ns of tick rounding
        assert all(abs(a - b) <= 1 for a, b in zip(_due_ns(sent[1]), first[1:], strict=True))
        assert all(abs(a - b) <= 1 for a, b in zip(_due_ns(sent[2]), first[2:], strict=True))
        assert _stamp_ns(sent[3]) > _stamp_ns(sent[0])


def test_a_controller_that_subscribes_mid_chunk_gets_the_rest_of_it_within_a_tick():
    # A controller started late, or one a HIL forward hands back mid-chunk,
    # never saw the trajectory the plan began with.
    from trajectory_msgs.msg import JointTrajectory

    with bridge_on_graph("traj_late", [], [_trajectory_spec("action", ["position.j1"], "/arm_traj")]) as (
        bridge,
        _node,
        fixture_node,
        executor,
    ):
        plan = np.array([[1.0], [2.0], [3.0], [4.0]])
        bridge.publish_frame({"action": plan})  # nobody listening yet

        sent = []
        fixture_node.create_subscription(JointTrajectory, "/arm_traj", sent.append, 10)
        assert spin_until(executor, lambda: bridge._act_publishers[0][1].get_subscription_count() > 0)
        bridge.publish_frame({"action": plan[1:]})

        assert spin_until(executor, lambda: len(sent) == 1), sent
        assert [p.positions[0] for p in sent[0].points] == [2.0, 3.0, 4.0]


def test_watchdog_never_armed_never_fires():
    with bridge_on_graph("wd_unarmed", [], [act_spec("action", ["position.j1"], "/arm_cmd", SafetyBehavior.ZEROS)]) as (
        bridge,
        _node,
        fixture_node,
        executor,
    ):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])

        bridge._on_watchdog()  # no action ever published: early return

        # Sentinel: anything the watchdog (wrongly) published would precede it.
        def sentinel_seen():
            bridge.publish_frame({"action": np.array([9.0])})
            return bool(received["/arm_cmd"])

        assert spin_until(executor, sentinel_seen)
        assert all(msg == [9.0] for msg in received["/arm_cmd"]), received


def test_watchdog_clock_reset_disarms_without_publishing():
    with bridge_on_graph("wd_reset", [], [act_spec("action", ["position.j1"], "/arm_cmd", SafetyBehavior.ZEROS)]) as (
        bridge,
        node,
        fixture_node,
        executor,
    ):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])

        # A last-action stamp in the future = the sampling clock was reset.
        bridge._last_action_ns = node.get_clock().now().nanoseconds + int(10e9)
        bridge._on_watchdog()
        assert bridge._last_action_ns is None

        def sentinel_seen():
            bridge.publish_frame({"action": np.array([9.0])})
            return bool(received["/arm_cmd"])

        assert spin_until(executor, sentinel_seen)
        assert all(msg == [9.0] for msg in received["/arm_cmd"]), received


@pytest.mark.parametrize(
    ("safeties", "expected"),
    [
        ([], False),
        ([SafetyBehavior.NONE, SafetyBehavior.NONE], False),
        ([SafetyBehavior.NONE, SafetyBehavior.ZEROS], True),
    ],
)
def test_should_use_watchdog_matrix(safeties, expected):
    specs = [act_spec("action", [f"position.j{i}"], f"/cmd_{i}", s) for i, s in enumerate(safeties)]
    assert TopicBridge([], specs, fps=FPS)._should_use_watchdog() is expected


# -------------------- send_safety_action and state invariants --------------------


def test_safety_skips_none_channels():
    specs = [
        act_spec("action", ["position.j1"], "/arm_cmd", SafetyBehavior.ZEROS),
        act_spec("action", ["position.grip"], "/grip_cmd", SafetyBehavior.NONE),
    ]
    with bridge_on_graph("sa_skip_none", [], specs) as (bridge, _node, fixture_node, executor):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd", "/grip_cmd"])

        bridge.send_safety_action()

        # Sentinel on both channels; the NONE channel must show only it.
        def sentinels_seen():
            bridge.publish_frame({"action": np.array([9.0, 9.0])})
            return received["/arm_cmd"] and received["/grip_cmd"]

        assert spin_until(executor, sentinels_seen)
        assert [0.0] in received["/arm_cmd"], received
        assert all(msg == [9.0] for msg in received["/grip_cmd"]), received


def test_publish_frame_on_inactive_node_records_nothing():
    """Inactive lifecycle publishers silently drop -- the hold cache and the
    watchdog arm must not pretend those commands reached the wire."""
    with bridge_on_graph(
        "pf_inactive", [], [act_spec("action", ["position.j1"], "/arm_cmd", SafetyBehavior.HOLD)], activate=False
    ) as (bridge, _node, _fixture_node, _executor):
        bridge.publish_frame({"action": np.array([1.0])})
        assert bridge._last_sent == [None]
        assert bridge._last_action_ns is None


def test_reset_state_forgets_previous_episode():
    """After reset_state, safety 'hold' must not replay episode N's last
    command, and the observation buffers must need re-warming."""
    obs = [obs_spec("observation.state", ["position.j1"], "/js")]
    act = [act_spec("action", ["position.j1", "position.j2"], "/arm_cmd", SafetyBehavior.HOLD)]
    with bridge_on_graph("reset", obs, act) as (bridge, _node, fixture_node, executor):
        received = subscribe(bridge, fixture_node, executor, ["/arm_cmd"])

        js_pub = fixture_node.create_publisher(JointState, "/js", 10)
        msg = JointState()
        msg.name = ["j1"]
        msg.position = [0.5]

        def warmed():
            js_pub.publish(msg)
            return bridge.warmed_up

        assert spin_until(executor, warmed)
        bridge.publish_frame({"action": np.array([1.0, 2.0])})

        bridge.reset_state()
        assert not bridge.warmed_up  # buffers cleared: next episode re-warms

        bridge.send_safety_action()  # hold source gone -> nothing, not [1, 2]
        # Per-publisher order holds, so this arrives after anything sent before it.
        bridge.publish_frame({"action": np.array([3.0, 4.0])})
        assert spin_until(executor, lambda: [3.0, 4.0] in received["/arm_cmd"]), received
        assert received["/arm_cmd"] == [[1.0, 2.0], [3.0, 4.0]], received


def test_setup_twice_raises():
    with bridge_on_graph("double_setup", [], [act_spec("action", ["position.j1"], "/arm_cmd")]) as (
        bridge,
        node,
        _fixture_node,
        _executor,
    ):
        with pytest.raises(RuntimeError, match="setup"):
            bridge.setup(node)
