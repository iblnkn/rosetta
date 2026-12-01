# Copyright 2026 Rosetta contributors
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from functools import partial
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from lerobot.inference import FeatureSpec
from lerobot.inference.factory import RemoteInferenceConfig
from lerobot.remote_inference import ProtocolError, RemoteClient
from lerobot_remote_rosetta.runner import RemotePolicyRunner


class TestRemoteRunner(TestCase):
    def setUp(self):
        self.runner = RemotePolicyRunner()
        self.runner.config = RemoteInferenceConfig(deployment="test", semantics="joint-positions")
        self.runner.fps = 4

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
