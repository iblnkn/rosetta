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

"""EmbeddedNode contract: start/stop lifecycle, rollback, and spin-death poisoning.

If make_node() fails, start() must roll back via stop() before re-raising.
Otherwise the initialized rclpy Context stays live, and a retry on the same
EmbeddedNode overwrites the reference, leaking it and its DDS participant for the
life of the process.
"""

import pytest
import rclpy

from rosetta_ros.embedded_node import EmbeddedNode


def test_start_rolls_back_context_on_failure():
    embedded = EmbeddedNode()

    with pytest.raises(RuntimeError):
        embedded.start(lambda ctx: (_ for _ in ()).throw(RuntimeError("boom")))

    assert embedded.node is None
    # The leak itself: nothing public exposes the context, and a live one
    # holds a DDS participant for the life of the process.
    assert embedded._context is None

    # A retry on the same instance must get a fresh context, not reuse or
    # leak the failed one.
    node = embedded.start(lambda ctx: rclpy.create_node("test_embedded_node_retry", context=ctx))
    assert node is not None
    assert embedded.node is node

    embedded.stop()
    assert embedded.node is None
    embedded.stop()  # stopping a stopped embedded is a no-op


def test_start_is_idempotent():
    embedded = EmbeddedNode()
    try:
        node = embedded.start(lambda ctx: rclpy.create_node("test_embedded_node_idem", context=ctx))

        def fail_factory(_ctx):
            raise AssertionError("second start() must not invoke the factory")

        assert embedded.start(fail_factory) is node
    finally:
        embedded.stop()


def test_spin_thread_death_poisons_node_access():
    """A callback exception must not leave a embedded that looks healthy.

    The executor re-raises callback exceptions out of spin(), killing the
    spin thread. Accessing embedded.node afterwards must raise (chained to the
    original error) instead of serving a node whose subscriptions, timers,
    and watchdog have all silently stopped. stop() still tears down and
    resets the embedded.
    """

    def make(ctx):
        node = rclpy.create_node("test_embedded_node_spin_death", context=ctx)
        node.create_timer(0.01, lambda: (_ for _ in ()).throw(RuntimeError("callback boom")))
        return node

    embedded = EmbeddedNode()
    embedded.start(make)
    embedded._spin_thread.join(timeout=5.0)  # bounded wait for the timer exception to kill it

    with pytest.raises(RuntimeError, match="spin thread died") as excinfo:
        _ = embedded.node
    assert "callback boom" in str(excinfo.value.__cause__)

    # start()'s idempotency early-return must consult the same poison: a
    # retry must fail loudly, not silently receive the dead node.
    with pytest.raises(RuntimeError, match="spin thread died"):
        embedded.start(lambda ctx: rclpy.create_node("never_built", context=ctx))

    embedded.stop()
    assert embedded.node is None
