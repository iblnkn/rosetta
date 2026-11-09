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

"""Action goals, served and sent: the termination vocabulary, ending a goal legally, and child goals.

Serving: the termination reasons every node reports, the QoS of a node's
``~/status`` and ``~/result`` topics, ``finish_goal`` (the terminal state a
reason maps to), and canceling a server's own goals.

Sending: ``send_goal`` and ``cancel_goal`` drive other action servers from
inside a node's own work, for apps that orchestrate servers as children (a
manager that runs the episode recorder and a policy runner for each
episode). Waiting polls futures that only the node's executor completes, so
call these from a work thread (a goal run by ``create_work_action_server``,
or a service-started thread), never from a callback, and don't wait while a
lifecycle transition holds the executor.
"""

from __future__ import annotations

from collections.abc import Callable

from action_msgs.srv import CancelGoal
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from rosetta_interfaces.action import RecordEpisode, RunPolicy
from rosetta_ros.lifecycle import wait_until

__all__ = [
    "RESULT_QOS",
    "STATUS_QOS",
    "TERMINATION_CANCELED",
    "TERMINATION_COMPLETED",
    "TERMINATION_ERROR",
    "TERMINATION_NODE_DEACTIVATED",
    "TERMINATION_STOPPED",
    "TERMINATION_TIMEOUT",
    "cancel_goal",
    "copy_fields",
    "finish_goal",
    "request_cancel_all",
    "send_goal",
]


# The .action files are the single source of these values: they are what
# non-Python clients read. Re-exported under short names because every node uses
# them. RecordEpisode declares every shared reason; ``completed`` only a policy
# run can produce. Apps built on rosetta declare their own extra reasons in
# their own actions. test_termination_constants.py checks that each action
# declares every reason its own server can produce.
#
# The goal's terminal GoalStatus is the coarse view -- SUCCEEDED when the work
# reached a defined end, CANCELED when a client took it away, ABORTED when the
# server stopped it. These values say which of those, exactly.
TERMINATION_STOPPED = RecordEpisode.Result.TERMINATION_STOPPED
TERMINATION_TIMEOUT = RecordEpisode.Result.TERMINATION_TIMEOUT
TERMINATION_COMPLETED = RunPolicy.Result.TERMINATION_COMPLETED
TERMINATION_CANCELED = RecordEpisode.Result.TERMINATION_CANCELED
TERMINATION_NODE_DEACTIVATED = RecordEpisode.Result.TERMINATION_NODE_DEACTIVATED
TERMINATION_ERROR = RecordEpisode.Result.TERMINATION_ERROR

#: Reasons that must not report the work as having reached a defined end.
#: Everything else succeeds.
#:
#: ``node_deactivated`` is here because a lifecycle deactivate IS the server
#: choosing to stop a goal, which the ROS 2 action docs define as an abort.
#:
#: ``canceled`` is here only as a fallback. The normal cancel path never
#: reaches it -- ``is_cancel_requested`` is checked first and wins -- so this
#: catches the anomaly where the reason was latched but the goal never entered
#: CANCELING. Succeeding there would report a clean finish for work somebody
#: asked to cancel.
_ABORT_REASONS = frozenset(
    {
        TERMINATION_ERROR,
        TERMINATION_NODE_DEACTIVATED,
        TERMINATION_CANCELED,
    }
)


#: QoS for a node's ``~/status`` topic: progress while work runs.
STATUS_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

#: QoS for a node's ``~/result`` topic: how the last work ended, kept for late
#: subscribers (a client that connects after the work finished still gets it).
RESULT_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def copy_fields(src, dst):
    """Set every field of message ``dst`` from the same-named field of ``src``; return ``dst``.

    Turns a status into action feedback, or an action result into a result
    message, without listing the fields twice.
    """
    for name in dst.get_fields_and_field_types():
        setattr(dst, name, getattr(src, name))
    return dst


def finish_goal(goal_handle, result) -> None:
    """Set an action goal's terminal state from ``result.termination_reason``.

    Legality first, then meaning. ``canceled()`` is legal only from CANCELING
    (``is_cancel_requested`` True), so that branch decides on its own -- and it
    is reachable from every cancel path, because the cancel services forward to
    the action server's own ``_action/cancel_goal`` rather than faking a stop.
    ``succeed()``/``abort()`` are legal from both EXECUTING and CANCELING, so a
    cancel racing in after the check cannot produce an illegal transition.

    ``result`` must carry a ``termination_reason`` field, already set by the
    work loop (true for all three rosetta action results). This function never
    writes it: the loop is its single writer, so the terminal state and the
    reported reason cannot disagree.

    The result travels with the transition: rclpy answers a client's pending
    result request as soon as the goal turns terminal, before the execute
    callback returns, so a transition without it sends an empty result.
    """
    if goal_handle.is_cancel_requested:
        goal_handle.canceled(result)
    elif result.termination_reason in _ABORT_REASONS:
        goal_handle.abort(result)
    else:
        goal_handle.succeed(result)


def request_cancel_all(cancel_client, *, warn: Callable[[str], None] | None = None) -> bool:
    """Ask an action server to cancel every goal it is running.

    ``CancelGoal.Request()`` is the action spec's cancel-all wildcard (an
    all-zero goal id and stamp), so the goal enters CANCELING and ends
    CANCELED exactly as for an action client's cancel.

    Fire-and-forget: awaiting the response from inside a service callback
    starves a thread-limited executor and deadlocks a single-threaded one.

    Returns:
        True when the request was dispatched, False when the cancel service was
        not available (``warn`` is called with a message).

    """
    if not cancel_client.service_is_ready():
        if warn is not None:
            warn("cancel service not available; nothing was canceled")
        return False
    cancel_client.call_async(CancelGoal.Request())
    return True


# =============================================================================
# Sending goals to child action servers
# =============================================================================

_POLL_SEC = 0.01


def send_goal(
    client,
    goal,
    *,
    name: str,
    logger,
    feedback_callback=None,
    server_timeout: float = 10.0,
    response_timeout: float = 10.0,
):
    """Send ``goal`` through ``client`` and return the accepted goal handle, or None.

    Returns None, after logging an error naming ``name``, when the server is
    not available, the response times out, or the goal is rejected. A goal
    the server accepts after the response timed out has no owner, so it is
    canceled when that response arrives, and its feedback no longer reaches
    ``feedback_callback``.
    """
    if not client.wait_for_server(timeout_sec=server_timeout):
        logger.error(f"{name} action server not available")
        return None
    owned = [True]
    on_feedback = None
    if feedback_callback is not None:

        def on_feedback(msg):
            if owned[0]:
                feedback_callback(msg)

    future = client.send_goal_async(goal, feedback_callback=on_feedback)
    if not wait_until(future.done, response_timeout, poll=_POLL_SEC):
        owned[0] = False
        logger.error(f"{name} goal send timed out")
        future.add_done_callback(lambda late: _cancel_unowned(late, name=name, logger=logger))
        return None
    handle = future.result()
    if not handle.accepted:
        logger.error(f"{name} goal rejected")
        return None
    logger.info(f"{name} started")
    return handle


def _cancel_unowned(future, *, name: str, logger) -> None:
    """Cancel the goal ``future`` accepted after :func:`send_goal` gave up on it."""
    try:
        handle = future.result()
    except Exception:
        return  # never sent: nothing runs
    if handle is not None and handle.accepted:
        logger.warning(f"{name} accepted the goal after the send timed out; canceling it")
        cancel_goal(handle, name=name, logger=logger)


def cancel_goal(
    handle,
    *,
    name: str,
    logger,
    wait_result: bool = False,
    result_timeout: float = 10.0,
    abandon: Callable[[], bool] | None = None,
):
    """Cancel a goal, best effort. ``handle`` may be None, which is a no-op.

    The cancel request is sent at once, and a server that refuses it is
    reported (with a warning) when its response arrives. Without
    ``wait_result`` that is all. With it, wait until the goal has finished and
    return its result message (None on timeout), so the server's work slot is
    free before the next goal. ``abandon`` ends that wait early, returning
    None, as soon as it returns true: pass one that turns true when a
    lifecycle transition starts, since the transition holds the executor that
    completes the wait. Failures are logged, never raised.
    """
    if handle is None:
        return None
    try:
        handle.cancel_goal_async().add_done_callback(lambda future: _report_refusal(future, name, logger))
        if not wait_result:
            logger.info(f"{name} cancel requested")
            return None
        result_future = handle.get_result_async()
        stop = result_future.done if abandon is None else (lambda: result_future.done() or abandon())
        wait_until(stop, result_timeout, poll=_POLL_SEC)
        if not result_future.done():
            if abandon is not None and abandon():
                logger.warning(f"{name} result not awaited: the node is deactivating")
            else:
                logger.warning(f"{name} result timed out after cancel")
            return None
        logger.info(f"{name} canceled")
        return result_future.result().result
    except Exception as e:
        logger.warning(f"Failed to cancel {name}: {e}")
        return None


def _report_refusal(future, name: str, logger) -> None:
    """Warn when a child's server answered a cancel request without canceling anything."""
    try:
        response = future.result()
    except Exception as e:
        logger.warning(f"{name} cancel failed: {e}")
        return
    if response is not None and not response.goals_canceling:
        logger.warning(f"{name} refused the cancel (return code {response.return_code}); it may still be running")
