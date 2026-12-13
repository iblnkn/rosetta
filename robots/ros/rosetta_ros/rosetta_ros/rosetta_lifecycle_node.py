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

"""The single lifecycle-node idiom for rosetta.

:class:`RosettaLifecycleNode` owns the lifecycle transitions. It gives every
rosetta node one discipline: fail-loud configure, one teardown path shared by
cleanup/shutdown/error, and a work gate that keeps goal acceptance coherent
with deactivation. Subclasses implement ``setup()`` and ``teardown()``, and
where relevant extend ``unblock_stop()`` and ``send_safety_action()``. They
never override the lifecycle callbacks themselves.

:class:`BridgeLifecycleNode` adds :class:`TopicBridge` ownership for nodes
whose specs are known at construction time (the live connection
:meth:`~rosetta_ros.interface.Ros2Interface.connect` opens).
Nodes that resolve their resources from ROS parameters at configure time
subclass :class:`RosettaLifecycleNode` directly.
"""

from __future__ import annotations

import threading
import traceback
from collections.abc import Callable
from contextlib import contextmanager

from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.exceptions import InvalidHandle
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.task import Future

from rosetta.contract.specs import ActionStreamSpec, ObservationStreamSpec
from rosetta_ros.goals import (
    TERMINATION_CANCELED,
    TERMINATION_NODE_DEACTIVATED,
    TERMINATION_TIMEOUT,
    request_cancel_all,
)
from rosetta_ros.lifecycle import LIFECYCLE_CONFIGURED_LABELS, lifecycle_state_label, wait_until
from rosetta_ros.topic_bridge import TopicBridge

__all__ = [
    "BridgeLifecycleNode",
    "RosettaLifecycleNode",
]


class RosettaLifecycleNode(Node):
    """Base class for lifecycle nodes built on rosetta.

    **Override** (never the ``on_configure``/``on_deactivate``/... callbacks):

    - :meth:`setup`: create everything on configure. Raise on failure; the
      base logs the traceback and returns ERROR so ``on_error`` runs
      :meth:`teardown` on the partial state.
    - :meth:`teardown`: destroy everything :meth:`setup` created, tolerating
      partial state. Shared by cleanup, shutdown and error.
    - :meth:`unblock_stop` (optional): wake work blocked in I/O after a stop.
    - :meth:`send_safety_action` (optional): secure hardware after work stops.

    **Run one piece of work at a time** (a goal, a recording, an episode):

    - Serve goals with :meth:`create_work_action_server`. Its goal callback,
      :meth:`on_goal`, claims the work slot; its cancel callback,
      :meth:`on_cancel`, routes a cancel by goal id, so a stale cancel never
      stops the goal that replaced it. Each goal runs on its own thread.
    - Wrap execution in ``with self.goal_work(goal_handle) as stop_event:``.
      It yields the stop event to poll and releases the slot on every exit.
      Inside it, :meth:`arm_deadline` ends the work with ``timeout`` after a
      duration.
    - End the goal with :func:`goals.finish_goal`, reporting
      :attr:`stop_reason` when set.
    - For service-started work, :meth:`handle_start_service` claims the slot
      and runs the work on a thread; :meth:`handle_cancel_service` cancels it.
    - :meth:`signal_stop` asks the current work to stop and records why.
      The first reason wins, and the work loop reports it rather than guessing.

    Deactivate closes acceptance, stops in-progress work (waiting up to
    :attr:`STOP_WORK_TIMEOUT_SEC`), then calls :meth:`send_safety_action`.

    The node spins on one executor thread (see
    :func:`lifecycle.spin_lifecycle_node`), so callbacks never block: both
    ways to start work, goals and start services, run the work on its own
    thread. Hooks and helpers are called from the executor thread and from
    work threads; the work-gate state is guarded by one lock inside the base.
    """

    #: Bounded wait for in-progress work to end during deactivate/shutdown.
    STOP_WORK_TIMEOUT_SEC: float = 5.0

    def __init__(self, node_name: str, **kwargs):
        super().__init__(node_name, enable_logger_service=True, **kwargs)
        # One lock guards all work-gate state below. threading.Lock is not
        # reentrant, so reads from outside a claim (the `busy` property,
        # _stop_and_secure's wait, on_cleanup) go through the property, while
        # code already holding the gate touches the fields directly.
        self._work_gate = threading.Lock()
        self._busy = False  # True while a claim is in progress
        self._accepting_work = False
        self._stop_event: threading.Event | None = None
        # Why the current claim was asked to stop, latched first-writer-wins by
        # _record_stop and cleared by the next claim. Deliberately the same
        # lifetime as _stop_event: the signal and the reason for it are one
        # thing, so one look at try_claim_work tells you the reason belongs to
        # this claim and no other.
        self._stop_reason: str | None = None
        self._stop_detail: str = ""
        self._active_goal = None  # bound by goal_work for cancel routing
        self._deadline: threading.Timer | None = None  # armed by arm_deadline, disarmed by goal_work

    # -------------------- Subclass hooks --------------------

    def setup(self) -> None:
        """Create all resources on configure.

        :raises Exception: on any failure. The base catches it and routes to
            ``on_error`` for teardown, so raising is the way to report a failed
            configure.
        """
        raise NotImplementedError

    def teardown(self) -> None:
        """Destroy everything ``setup()`` created.

        Must tolerate partial state, since ``on_error`` calls it after a
        configure that raised partway through, and cleanup/shutdown/error all
        share this one path.
        """
        raise NotImplementedError

    def signal_stop(self, reason: str, detail: str = "") -> None:
        """Ask in-progress work to stop, recording why.

        The recorded reason is what the work loop reports at terminal time;
        nothing downstream re-derives the cause. First writer wins, so the thing
        that actually decided the outcome is what gets reported, not the last
        thing to notice.

        :param reason: one of the ``TERMINATION_*`` values in
            :mod:`rosetta_ros.goals`.
        :param detail: optional human-readable specifics for the result's
            ``message`` (for example which topic's bag write failed).
        """
        with self._work_gate:
            self._record_stop(reason, detail)
        self.unblock_stop()

    def _record_stop(self, reason: str, detail: str = "") -> None:
        """Latch the stop reason and set the stop event. Caller holds the gate.

        Only the two base paths that already hold :attr:`_work_gate` call this
        directly (:meth:`on_cancel`, :meth:`_stop_and_secure`); they pair it
        with :meth:`unblock_stop` after releasing. Everyone else calls
        :meth:`signal_stop`. The gate is not reentrant, and those two paths
        must not release it mid-decision -- ``on_cancel`` releasing between the
        goal-id match and the signal would reopen the stale-cancel race the
        routing exists to close.
        """
        if self._stop_reason is None:
            self._stop_reason = reason
            self._stop_detail = detail
        ev = self._stop_event
        if ev is not None:
            ev.set()

    def unblock_stop(self) -> None:
        """Best-effort nudge for work blocked in I/O, after the stop event is set.

        No-op by default. Extend to add a further stop signal such as
        ``runner.request_stop()``, which unblocks a run parked in a socket read
        so it observes the stop event promptly. Never called while holding
        :attr:`_work_gate`, so an override may block; it must be safe to call
        with no work active.
        """

    def publish_output(self, publisher, msg) -> None:
        """Publish work output (status, result) from a work thread.

        ``on_shutdown`` tears down after a bounded wait even when work is still
        winding down, so the publisher may already be gone. Then the message is
        logged instead of raising, so the work's own outcome still reaches the log.
        """
        if publisher is not None:
            try:
                publisher.publish(msg)
                return
            except InvalidHandle:
                pass
        self.get_logger().warning(f"Node torn down, not published: {msg}")

    def send_safety_action(self) -> None:
        """Secure the robot after work has stopped.

        No-op unless the node commands hardware. See
        :class:`BridgeLifecycleNode` for the hardware-commanding override.
        """

    # -------------------- Work gate --------------------

    def try_claim_work(self) -> str | None:
        """Claim the single work slot under the gate, all-or-nothing.

        Checks acceptance, claims ``_busy``, and arms a fresh stop event as one
        atomic step under :attr:`_work_gate`.

        A fresh event is armed per claim and never cleared or nulled. That is
        what makes a cancel or deactivate landing in the accept->start window
        reliable. There is always an event for :meth:`signal_stop` to set, and
        a stale set event from finished work can never leak into new work.

        :returns: None on success, otherwise the rejection reason. Handlers put
            the returned string in their response instead of re-deriving it
            from unsynchronized state.
        """
        with self._work_gate:
            if not self._accepting_work:
                return "node not active"
            if self._busy:
                return "already busy"
            self._busy = True
            self._stop_event = threading.Event()
            # Cleared alongside arming the event: a reason latched against the
            # previous claim, or against a deactivate that landed while idle,
            # must never be read as the reason this claim ended.
            self._stop_reason = None
            self._stop_detail = ""
            return None

    def on_goal(self, _goal_request) -> GoalResponse:
        """Default action goal callback. Accept only if the work slot is claimable.

        :param _goal_request: the incoming goal, unused (acceptance depends on
            the work slot, not on goal contents).
        :returns: ACCEPT when :meth:`try_claim_work` succeeds, else REJECT.
        """
        reason = self.try_claim_work()
        if reason is not None:
            self.get_logger().warning(f"Goal rejected: {reason}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_cancel(self, goal_handle) -> CancelResponse:
        """Default action cancel callback. Stop work only if the cancel targets the bound goal.

        The cancel is routed by goal id. Goals end on their own threads, so a
        cancel for goal A can arrive after A finished and goal B claimed the slot.
        An unconditional ``signal_stop()`` would then kill B, which is the
        stale-cancel race. A cancel landing in the accept->bind window finds no
        bound goal and skips the signal here; :meth:`goal_work` re-checks
        ``is_cancel_requested`` after binding, which closes that window.

        This is the one place a cancel reason is recorded, and it covers the
        cancel services too: they forward to this server's own
        ``_action/cancel_goal``, so their cancels arrive here like any other.

        :param goal_handle: the goal the cancel request targets.
        :returns: ACCEPT always. Acceptance acknowledges the request; whether
            work actually stops depends on the goal-id match.
        """
        with self._work_gate:
            active = self._active_goal
            routed = active is not None and goal_handle.goal_id == active.goal_id
            if routed:
                self._record_stop(TERMINATION_CANCELED)
        # Outside the gate: an unblock_stop override may block on framework I/O.
        if routed:
            self.unblock_stop()
        return CancelResponse.ACCEPT

    def create_work_action_server(self, action_type, name: str, execute: Callable) -> ActionServer:
        """Serve ``action_type`` as ``name``, running each goal as this node's work.

        Goals are accepted by :meth:`on_goal` and canceled through
        :meth:`on_cancel`. ``execute(goal_handle)`` runs on its own thread and
        the action server awaits it, so the executor thread keeps delivering
        messages, cancels and transitions while a goal runs. ``execute`` wraps
        itself in :meth:`goal_work` and returns the result message.
        """

        async def execute_on_thread(goal_handle):
            done = Future()

            def work():
                try:
                    done.set_result(execute(goal_handle))
                except BaseException as e:
                    done.set_exception(e)

            threading.Thread(target=work, name=f"{name}_goal", daemon=True).start()
            return await done

        return ActionServer(
            self,
            action_type,
            name,
            execute_callback=execute_on_thread,
            goal_callback=self.on_goal,
            cancel_callback=self.on_cancel,
        )

    @contextmanager
    def goal_work(self, goal_handle):
        """Bind claimed work for cancel routing, yield its stop event, release on exit.

        Wraps the execution of work already claimed via
        :meth:`try_claim_work`. Releasing ``_busy`` in the ``finally`` on every
        exit path, including exceptions, is what keeps a crashed execution from
        rejecting all subsequent work until restart.

        :param goal_handle: the action goal handle, or None for
            service/button-initiated work that has no cancel routing.
        :yields: the stop event armed by the claim, for the work loop to poll.
        """
        with self._work_gate:
            self._active_goal = goal_handle
            stop_event = self._stop_event
        # A cancel accepted in the accept->bind window found _active_goal
        # unbound and skipped the signal. Re-check and honor it now.
        if goal_handle is not None and goal_handle.is_cancel_requested:
            self.signal_stop(TERMINATION_CANCELED)
        try:
            yield stop_event
        finally:
            with self._work_gate:
                deadline, self._deadline = self._deadline, None
                self._active_goal = None
                self._busy = False
            if deadline is not None:
                deadline.cancel()

    def arm_deadline(self, seconds: float) -> None:
        """End the work in progress with ``timeout`` after ``seconds``. Zero or less never does.

        Called inside :meth:`goal_work`, which disarms it on exit. The deadline
        is a signalled stop like any other, so it ends the work loop and names
        itself, and the first reason still wins. It belongs to the claim it was
        armed for: one that fires after that work ended stops nothing, even
        when other work holds the slot by then.
        """
        if seconds <= 0.0:
            return
        with self._work_gate:
            claim = self._stop_event

        def fire() -> None:
            with self._work_gate:
                if self._stop_event is not claim or not self._busy:
                    return
                self._record_stop(TERMINATION_TIMEOUT)
            self.unblock_stop()

        timer = threading.Timer(seconds, fire)
        timer.daemon = True
        with self._work_gate:
            self._deadline = timer
        timer.start()

    def cancel_current_work(self, cancel_client) -> None:
        """Cancel in-progress work on behalf of a service caller.

        The cancel services exist so clients that can call services but not
        actions -- Foxglove, most of all -- can still drive the control plane.
        Forwarding to the action server's own ``_action/cancel_goal`` is what
        makes their cancel a real one: the goal enters CANCELING and ends
        CANCELED, exactly as if a `ros2 action` client had asked. Faking it with
        a bare stop signal used to end the goal ABORTED, so the same human
        gesture produced two different terminal states depending on which
        button was pressed.

        Work started through a *service* has no goal handle for a cancel request
        to match, so it falls back to signalling the reason directly. Deciding
        between the two up front matters: the forwarded request is asynchronous,
        so signalling as well would latch its reason first and win.

        :param cancel_client: client for ``<action_name>/_action/cancel_goal``.
        """
        with self._work_gate:
            has_goal = self._active_goal is not None
        if has_goal:
            request_cancel_all(cancel_client, warn=self.get_logger().warning)
        else:
            self.signal_stop(TERMINATION_CANCELED)

    # -------------------- Service proxies for action operations --------------------
    # Every node exposes ~/start_* and ~/cancel_* services so clients that can
    # call services but not actions -- Foxglove, most of all -- can still drive
    # the control plane. The three nodes' handlers differ only in what noun they
    # put in the message and what work they start, so the bodies live here.

    def handle_start_service(self, response, target, args: tuple, *, what: str):
        """Claim the work slot and run ``target`` on a background thread.

        The service returns as soon as the work is *started*, never when it
        finishes: ROS 2 services are for short calls, and one that blocked for
        the length of a recording or a policy run would hold an executor thread
        for as long as the work lasted.

        :param response: the service response to fill (needs ``accepted``/``message``).
        :param target: callable to run on the background thread.
        :param args: positional arguments for ``target``.
        :param what: lowercase noun for the message ("recording", "episode").
        :returns: the response, so handlers can ``return`` this directly.
        """
        reason = self.try_claim_work()
        if reason is not None:
            response.accepted = False
            response.message = f"Rejected: {reason}"
            self.get_logger().warning(f"{what.capitalize()} not started: {reason}")
            return response

        threading.Thread(target=target, args=args, daemon=True).start()
        response.accepted = True
        response.message = f"{what.capitalize()} started"
        return response

    def handle_cancel_service(self, response, cancel_client, *, what: str):
        """Cancel in-progress work for a plain ``Trigger`` caller.

        Reports success False when nothing is running, so a caller can tell
        "there was nothing to cancel" from "the cancel is on its way" without
        parsing the message.

        :param response: the ``Trigger`` response to fill.
        :param cancel_client: client for ``<action_name>/_action/cancel_goal``.
        :param what: lowercase noun for the message ("recording", "episode").
        :returns: the response, so handlers can ``return`` this directly.
        """
        if not self.busy:
            response.success = False
            response.message = f"No active {what}"
            return response

        self.get_logger().info(f"Cancel requested via service: stopping {what}")
        self.cancel_current_work(cancel_client)
        response.success = True
        response.message = "Cancel requested"
        return response

    def _stop_and_secure(self, wait_timeout: float | None = None) -> None:
        """Close acceptance, stop work, wait bounded, then secure, in that order.

        The safety action must be the LAST command on the wire. Sending it
        before the work loop stops would let one more command land over it and
        leave the robot unsecured. Callers run this before
        ``super().on_deactivate()`` so lifecycle publishers are still active for
        the safety send.

        :param wait_timeout: seconds to wait for work to stop before securing
            anyway. Defaults to :attr:`STOP_WORK_TIMEOUT_SEC` when None.
        """
        if wait_timeout is None:
            wait_timeout = self.STOP_WORK_TIMEOUT_SEC
        with self._work_gate:
            self._accepting_work = False
            self._record_stop(TERMINATION_NODE_DEACTIVATED)
        self.unblock_stop()
        if not wait_until(lambda: not self.busy, timeout=wait_timeout):
            self.get_logger().warning(f"Work did not stop within {wait_timeout:.1f}s; sending safety action anyway")
        self.send_safety_action()

    # -------------------- Lifecycle callbacks (final) --------------------

    def on_configure(self, _state: State) -> TransitionCallbackReturn:
        """Build resources via ``setup()``. Route any failure to ``on_error``.

        :returns: SUCCESS if ``setup()`` completed, else ERROR.
        """
        try:
            self.setup()
        except Exception:
            # rclpy swallows exceptions raised from transition callbacks and
            # just returns ERROR with no log, so this is the only place the
            # traceback can surface. ERROR routes through on_error, which tears
            # down whatever setup() partially built.
            self.get_logger().error(f"Configure failed:\n{traceback.format_exc()}")
            return TransitionCallbackReturn.ERROR
        self._warn_undeclared_parameters()
        return TransitionCallbackReturn.SUCCESS

    def _warn_undeclared_parameters(self) -> None:
        """Name every parameter given to this node that it never declared.

        rclpy drops those without a word, so a misspelled key or one from an
        older params file would otherwise look applied. Checked after
        ``setup()``, which declares the last of them. rclpy has no public
        view of the overrides a node was given.
        """
        unused = sorted(
            name
            for name in self._parameter_overrides
            if not self.has_parameter(name) and not name.startswith("qos_overrides.")
        )
        if unused:
            self.get_logger().warning(f"Ignoring parameters this node doesn't declare: {', '.join(unused)}")

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        """Activate publishers, then open work acceptance.

        Acceptance opens only after ``super().on_activate()`` activates the
        lifecycle publishers, so no accepted goal can run before its output
        publishers are live. "Activated" is logged once work is accepted:
        "Configured" alone is no sign of readiness, because ``ros2 launch``
        activates later, after it sees the node reach inactive.

        :returns: the base transition result, unchanged.
        """
        result = super().on_activate(state)
        if result == TransitionCallbackReturn.SUCCESS:
            with self._work_gate:
                self._accepting_work = True
            self.get_logger().info("Activated")
        return result

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        """Stop and secure work, then deactivate publishers.

        :meth:`_stop_and_secure` runs first so the safety action goes out while
        the lifecycle publishers are still active.

        :returns: the base transition result.
        """
        self._stop_and_secure()
        return super().on_deactivate(state)

    def on_cleanup(self, _state: State) -> TransitionCallbackReturn:
        """Tear down resources once idle. Refuse while work is in progress.

        :returns: FAILURE if work is still in progress (tearing down under live
            work is a bug to surface, not to work around), ERROR if
            ``teardown()`` raised, else SUCCESS.
        """
        if self.busy:
            # Never yank resources out from under live work. A goal that
            # outlived deactivate's bounded wait is a real bug, so surface it
            # instead of tearing down around it. Shutdown still proceeds.
            self.get_logger().error("Cleanup refused: work still in progress")
            return TransitionCallbackReturn.FAILURE
        try:
            self.teardown()
        except Exception:
            self.get_logger().error(f"Cleanup failed:\n{traceback.format_exc()}")
            return TransitionCallbackReturn.ERROR
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, _state: State) -> TransitionCallbackReturn:
        """Secure then tear down, tolerating a shutdown straight from active.

        The two steps fail independently on purpose. The process is dying, and
        ``teardown()`` must still release external resources (for example a
        policy-server subprocess) even when the safety send itself is what
        broke.

        :returns: SUCCESS if both steps succeeded, ERROR if either raised.
        """
        # Stop/wait/secure before teardown so the robot's last input is the
        # safety action, not a stale command. Cheap when already idle.
        result = TransitionCallbackReturn.SUCCESS
        try:
            self._stop_and_secure()
        except Exception:
            self.get_logger().error(f"Stop/secure failed during shutdown:\n{traceback.format_exc()}")
            result = TransitionCallbackReturn.ERROR
        try:
            self.teardown()
        except Exception:
            self.get_logger().error(f"Shutdown teardown failed:\n{traceback.format_exc()}")
            result = TransitionCallbackReturn.ERROR
        ok = result == TransitionCallbackReturn.SUCCESS
        self.get_logger().info(f"Shutdown transition finished{'' if ok else ' with errors (see above)'}")
        return result

    def on_error(self, state: State) -> TransitionCallbackReturn:
        """Recover from a failed transition by securing and tearing down.

        The return value decides the node's fate under the lifecycle contract.
        SUCCESS sends it to unconfigured, where it can be reconfigured. FAILURE
        finalizes it. Teardown success is the deciding condition: a node whose
        entities may have leaked is not safely reconfigurable, so a failed
        teardown returns FAILURE rather than pretending recovery succeeded.

        :returns: SUCCESS when ``teardown()`` succeeded (node recoverable to
            unconfigured), FAILURE when it raised (node finalized).
        """
        self.get_logger().error(f"Error in state '{state.label}', tearing down")
        try:
            self._stop_and_secure()
        except Exception:
            # Logged and carried on. A failed stop/secure must not block the
            # teardown that makes the node recoverable.
            self.get_logger().error(f"Stop/secure failed during error handling:\n{traceback.format_exc()}")
        try:
            self.teardown()
        except Exception:
            self.get_logger().error(f"Teardown failed during error handling:\n{traceback.format_exc()}")
            return TransitionCallbackReturn.FAILURE
        return TransitionCallbackReturn.SUCCESS

    # -------------------- Lifecycle state --------------------

    @property
    def busy(self) -> bool:
        """True while a claimed piece of work is in progress.

        Reads ``_busy`` under the work gate, so it never races the claim or
        release in :meth:`try_claim_work` and :meth:`goal_work`. Callers must
        not already hold the gate, since the lock is not reentrant. The internal
        claim/release paths touch ``self._busy`` directly instead.
        """
        with self._work_gate:
            return self._busy

    @property
    def accepting_work(self) -> bool:
        """True while the node is active and takes new work.

        It turns false the moment a deactivate starts, before the transition
        waits for work to stop, so a work thread can see the transition coming
        and stop waiting on futures the transition's executor would complete.
        Same "caller must not hold the gate" rule as :attr:`busy`.
        """
        with self._work_gate:
            return self._accepting_work

    @property
    def stop_reason(self) -> str | None:
        """Why the current claim was asked to stop, or None if nobody asked.

        A work loop that ended on its own (a timeout, a control loop finishing)
        reads None here and reports its own reason instead. Same
        "caller must not hold the gate" rule as :attr:`busy`.
        """
        with self._work_gate:
            return self._stop_reason

    @property
    def stop_detail(self) -> str:
        """Human-readable specifics recorded alongside :attr:`stop_reason`."""
        with self._work_gate:
            return self._stop_detail

    @property
    def is_active(self) -> bool:
        return lifecycle_state_label(self) == "active"

    @property
    def is_configured(self) -> bool:
        return lifecycle_state_label(self) in LIFECYCLE_CONFIGURED_LABELS


class BridgeLifecycleNode(RosettaLifecycleNode):
    """Lifecycle node owning a :class:`TopicBridge` (``self.bridge``).

    For nodes whose specs are known at construction time, such as the
    connection ``Ros2Interface.connect`` opens for a framework. Nodes that need
    extra ROS entities subclass this and extend the ``setup()`` and
    ``teardown()`` hooks via ``super()`` (see :mod:`rosetta_ros.live`).
    """

    def __init__(
        self,
        node_name: str,
        observation_specs: list[ObservationStreamSpec],
        action_specs: list[ActionStreamSpec],
        fps: int,
        **kwargs,
    ):
        super().__init__(node_name, **kwargs)
        self.bridge = TopicBridge(observation_specs, action_specs, fps)

    def setup(self) -> None:
        """Create the bridge's ROS entities on configure. Subclasses extend via super()."""
        self.bridge.setup(self)

    def teardown(self) -> None:
        """Destroy the bridge's ROS entities. Subclasses extend via super()."""
        self.bridge.teardown()

    def send_safety_action(self) -> None:
        """Publish the bridge's safety action, which also disarms its watchdog."""
        self.bridge.send_safety_action()
