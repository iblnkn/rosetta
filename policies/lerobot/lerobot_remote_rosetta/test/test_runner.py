# Copyright 2026 Rosetta contributors
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from functools import partial
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from lerobot.inference import FeatureSpec
from lerobot.inference.factory import RemoteInferenceConfig
from lerobot.remote_inference import ProtocolError, RemoteClient
from lerobot_remote_rosetta.runner import RemotePolicyRunner


def active_engine():
    engine = Mock(failed=False)
    engine.client.capabilities.features = ()
    engine.get_action.return_value = torch.tensor([0.25])
    engine.dispatch_allowed.return_value = True
    engine.runtime.queue.qsize.return_value = 0
    return engine


class TestRemoteRunner(TestCase):
    def setUp(self):
        self.runner = RemotePolicyRunner()
        self.runner.config = RemoteInferenceConfig(deployment="test", semantics="joint-positions")
        self.runner.fps = 4

    def test_setup_rejects_classifier_mode(self):
        host = Mock()
        host.get.side_effect = {"is_classifier": True}.__getitem__
        with self.assertRaisesRegex(ValueError, "is_classifier"):
            self.runner.setup(host, Mock())

    def test_misordered_axes_refused_before_open(self):
        self.runner.observations = {}
        self.runner.action = {"shape": (2,), "dtype": "float32", "names": ["joint_b", "joint_a"]}
        expected = FeatureSpec("action", (2,), "float32", names=("joint_a", "joint_b"), semantics="radians")
        client = SimpleNamespace(capabilities=SimpleNamespace(features=(), action_feature=expected))
        client.admit = partial(RemoteClient.admit, client)
        with self.assertRaisesRegex(ProtocolError, "names.*differs"):
            self.runner._admit(client)

    def test_single_step_fault_closes_predictor_and_releases_session(self):
        self.runner.config.chunk_merge = "append"
        client = Mock(descriptor={"limits": {"max_input_chars": 64}})
        client.capabilities.execution_steps = client.capabilities.prediction_steps = 1
        client.capabilities.features = ()
        client.infer.side_effect = [SimpleNamespace(canonical_actions=torch.tensor([[0.25]])), TimeoutError("late")]
        with patch.object(RemoteClient, "connect", return_value=client), patch.object(self.runner, "_admit"):
            with self.runner.single_step_session("hold") as predict:
                self.assertEqual(predict({}, capture_time=time.monotonic()).tolist(), [0.25])
                with self.assertRaisesRegex(TimeoutError, "late"):
                    predict({}, capture_time=time.monotonic())
                with self.assertRaisesRegex(RuntimeError, "faulted"):
                    predict({}, capture_time=time.monotonic())
        client.close.assert_called_once()
        first, second = [call.args[0] for call in client.infer.call_args_list]
        self.assertEqual((first.continuation.cursor, second.continuation.cursor), (0, 1))
        self.assertNotEqual(first.request_id, second.request_id)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            predict({}, capture_time=time.monotonic())

    def test_single_step_sends_only_admitted_features_as_host_arrays(self):
        self.runner.config.chunk_merge = "append"
        state = np.array([0.5], dtype=np.float32)

        class Buffer:
            def __dlpack__(self, **kwargs):
                return state.__dlpack__(**kwargs)

            def __dlpack_device__(self):
                return state.__dlpack_device__()

        client = Mock(descriptor={"limits": {"max_input_chars": 64}})
        client.capabilities.execution_steps = client.capabilities.prediction_steps = 1
        client.capabilities.features = (FeatureSpec("observation.state", (1,), "float32", semantics="position"),)
        client.infer.return_value = SimpleNamespace(canonical_actions=torch.tensor([[0.25]]))
        frame = {"observation.state": Buffer(), "observation.extra": object()}
        with patch.object(RemoteClient, "connect", return_value=client), patch.object(self.runner, "_admit"):
            with self.runner.single_step_session("hold") as predict:
                predict(frame, capture_time=time.monotonic())
        features = client.infer.call_args.args[0].observation.features
        self.assertEqual(tuple(features), ("observation.state",))
        np.testing.assert_array_equal(features["observation.state"], state, strict=True)

    def test_cancel_during_admission_releases_late_session(self):
        entered = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        client = Mock(descriptor={"limits": {"max_input_chars": 64}})
        client.close.side_effect = closed.set
        frames = Mock()

        def admit(_client):
            entered.set()
            release.wait(3)

        with patch.object(RemoteClient, "connect", return_value=client), patch.object(self.runner, "_admit", admit):
            outcomes = []
            stop = threading.Event()

            def run():
                outcomes.append(self.runner.run(frames, task="hold", stop_event=stop))

            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(entered.wait(2))
                self.runner.request_stop()
                thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertTrue(outcomes[0].success)
                self.assertEqual(frames.mock_calls, [])
            finally:
                release.set()
                thread.join(3)
            self.assertTrue(closed.wait(1))
            client.close.assert_called_once()

    def test_cancel_reports_failure_to_publish_final_safety_action(self):
        stop = threading.Event()
        frames = Mock()
        frames.clock.now_ns.return_value = 0
        frames.sample_frame.return_value = {}
        frames.publish_frame.side_effect = lambda _: stop.set()
        frames.send_safety_action.side_effect = RuntimeError("safety publisher failed")
        engine = active_engine()
        with (
            patch.object(self.runner, "_open_session", return_value=Mock()),
            patch("lerobot_remote_rosetta.runner.RemoteInferenceEngine", return_value=engine),
        ):
            result = self.runner.run(frames, task="", stop_event=stop)
        self.assertFalse(result.success)
        self.assertIn("safety publisher failed", result.message)
        frames.send_safety_action.assert_called_once()
        engine.stop.assert_called_once()

    def test_tick_grid_preserves_rate_and_skips_missed_ticks(self):
        self.runner.fps = 30
        frames = Mock()
        frames.sample_frame.return_value = {}
        frames.clock.now_ns.return_value = 0
        # 100 Hz clock for the first second, then a jump and two more clock updates.
        clock_updates_ms = iter([*range(10, 1000, 10), 2040, 2050, 2070])
        stop = threading.Event()
        published_ms = []

        def advance_clock(_timeout):
            next_ms = next(clock_updates_ms, None)
            if next_ms is None:
                stop.set()
            else:
                frames.clock.now_ns.return_value = next_ms * 1_000_000

        def publish(_frame):
            published_ms.append(frames.clock.now_ns.return_value // 1_000_000)

        frames.publish_frame.side_effect = publish
        with patch.object(stop, "wait", side_effect=advance_clock):
            self.runner._drive(frames, active_engine(), stop)
        self.assertEqual(published_ms[:4], [0, 40, 70, 100])
        self.assertEqual(sum(stamp < 1000 for stamp in published_ms), 30)
        self.assertEqual(published_ms[30:], [2040, 2070])

    def test_stop_while_sim_clock_is_paused(self):
        sampled = threading.Event()
        frames = Mock()
        frames.clock.now_ns.return_value = 10
        frames.sample_frame.side_effect = lambda **_: sampled.set() or {}
        engine = Mock(failed=False)
        engine.client.capabilities.features = ()
        engine.get_action.return_value = None
        engine.dispatch_allowed.return_value = False
        engine.runtime.queue.qsize.return_value = 0
        stop = threading.Event()
        with (
            patch.object(self.runner, "_open_session", return_value=Mock()),
            patch("lerobot_remote_rosetta.runner.RemoteInferenceEngine", return_value=engine),
        ):
            thread = threading.Thread(target=self.runner.run, args=(frames,), kwargs={"task": "", "stop_event": stop})
            thread.start()
            try:
                self.assertTrue(sampled.wait(2))
                self.runner.request_stop()
                thread.join(1)
                self.assertFalse(thread.is_alive())
                frames.publish_frame.assert_not_called()
                engine.stop.assert_called_once()
            finally:
                stop.set()
                thread.join(2)
