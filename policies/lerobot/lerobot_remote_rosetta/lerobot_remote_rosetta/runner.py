# Copyright 2026 Rosetta contributors
# SPDX-License-Identifier: Apache-2.0

"""Run an exclusive LeRobot remote session for each Rosetta RunPolicy goal."""

import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import yaml
from lerobot.inference import FeatureSpec
from lerobot.inference.contracts import ExecutionMode, ObservationSnapshot
from lerobot.inference.execution import ChunkRequest
from lerobot.inference.factory import RemoteInferenceConfig
from lerobot.policies.rtc.action_queue import QueueSnapshot
from lerobot.remote_inference.client import RemoteClient
from lerobot.remote_inference.engine import RemoteInferenceEngine

from rosetta.arrays import to_host
from rosetta.contract.model import SafetyBehavior
from rosetta.contract.specs import iter_action_specs, iter_observation_specs
from rosetta.frames.layout import FrameLayout
from rosetta.frames.resample import num_ticks, tick_ns
from rosetta.policies import RunnerFeedback, RunnerResult


def _feature(name, schema, semantics):
    rgb = schema["dtype"] == "video"
    return FeatureSpec(
        name=name,
        kind="rgb" if rgb else "tensor",
        shape=tuple(schema["shape"]),
        dtype="uint8" if rgb else schema["dtype"],
        names=() if rgb else tuple(schema["names"] or ()),
        semantics=semantics,
    )


def _observation_features(frame, features):
    return {feature.name: to_host(frame[feature.name]) for feature in features}


class RemotePolicyRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = None
        self._feedback = RunnerFeedback()

    def find_contract(self, pretrained, *, warn):
        warn("Remote checkpoints live on the server. Set contract_path to the local robot contract.")

    def setup(self, host, contract):
        host.declare("is_classifier", False, "Publish the contract's reward streams as output", read_only=True)
        if host.get("is_classifier"):
            raise ValueError("The remote runner requires is_classifier=false and a deployment that produces actions")
        host.declare("remote_config_path", "", "Local LeRobot RemoteInferenceConfig YAML", read_only=True)
        config_path = host.get("remote_config_path")
        if not config_path:
            raise ValueError("Set remote_config_path to the client configuration YAML")
        self.configure(contract, RemoteInferenceConfig(**yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))))

    def configure(self, contract, config: RemoteInferenceConfig):
        """Configure the contract and deployment for a caller that owns the control loop."""
        self.config = config
        self.fps = contract.fps
        self.observations = FrameLayout(list(iter_observation_specs(contract))).features()
        actions = FrameLayout(list(iter_action_specs(contract)))
        if actions.keys != ("action",) or not actions["action"].names:
            raise ValueError("Remote inference requires a named action vector under the 'action' key")
        if any(spec.source.channel.safety == SafetyBehavior.NONE for spec in actions.specs):
            raise ValueError("Set channel.safety to hold or zeros for each remote action stream")
        self.action = actions.features()["action"]

    @contextmanager
    def single_step_session(self, task: str):
        """Yield a blocking predictor for a serial caller that owns each control tick.

        Each returned action belongs to the supplied frame. The caller applies its
        own robot-clock freshness limit before dispatch. An unsuccessful exchange
        invalidates the session, including when the caller handles the error.
        """
        if self.config.mode != "chunk" or self.config.chunk_merge != "append":
            raise ValueError("Single-step inference requires chunk mode with append merging")
        client = RemoteClient.connect(self.config)
        try:
            if client.capabilities.execution_steps != 1 or client.capabilities.prediction_steps != 1:
                raise ValueError("Single-step inference requires a one-step checkpoint")
            if len(task) > client.descriptor["limits"]["max_input_chars"]:
                raise ValueError("Task exceeds the deployment's text limit")
            self._admit(client)
            cursor = 0
            active = True

            def predict(frame, *, capture_time):
                nonlocal cursor, active
                if not active:
                    raise RuntimeError("Single-step session is closed or faulted")
                active = False
                submitted = time.monotonic()
                if not 0 <= submitted - capture_time <= self.config.max_observation_age_s:
                    raise ValueError("Single-step capture timestamp is stale or outside the local monotonic clock")
                request = ChunkRequest(
                    observation=ObservationSnapshot(
                        _observation_features(frame, client.capabilities.features),
                        capture_time,
                        task,
                        observation_id=uuid4().hex,
                    ),
                    continuation=QueueSnapshot(0, cursor, cursor, None, None, ()),
                    request_id=uuid4().hex,
                    generation=0,
                    mode=ExecutionMode.CHUNK,
                    delay=0,
                    submitted_at=submitted,
                )
                result = client.infer(request).canonical_actions[0].cpu().numpy()
                if time.monotonic() - capture_time > self.config.max_observation_age_s:
                    raise TimeoutError("Single-step observation exceeded its wall-clock age limit")
                cursor += 1
                active = True
                return result

            yield predict
        finally:
            active = False
            client.close()

    def _admit(self, client):
        caps = client.capabilities
        features = []
        for expected in caps.features:
            if expected.name not in self.observations:
                raise ValueError(f"Robot contract lacks deployment feature {expected.name!r}")
            features.append(_feature(expected.name, self.observations[expected.name], expected.semantics))
        client.admit(
            features=tuple(features),
            action_feature=_feature("action", self.action, caps.action_feature.semantics),
            semantics=self.config.semantics,
            action_interval=1.0 / self.fps,
            mode=self.config.mode,
        )

    def _open_session(self, task, stop):
        # Discovery and admission are synchronous in 0.7. The handshake thread
        # owns the transport until it hands it to this goal. It never touches
        # the robot, including when cancellation precedes a late OPEN reply.
        ready = Future()

        def connect():
            client = None
            try:
                client = RemoteClient.connect(self.config)
                if stop.is_set():
                    return
                if len(task) > client.descriptor["limits"]["max_input_chars"]:
                    raise ValueError("Goal prompt exceeds the deployment's text limit")
                self._admit(client)
                with self._lock:
                    if not ready.cancelled():
                        ready.set_result(client)
                        client = None
            except Exception as exc:
                with self._lock:
                    if not ready.cancelled():
                        ready.set_exception(exc)
            finally:
                if client is not None:
                    client.close()

        threading.Thread(target=connect, name="RosettaRemoteHandshake", daemon=True).start()
        while not ready.done():
            if stop.wait(0.02):
                with self._lock:
                    if ready.cancel():
                        return None
        return ready.result()

    def run(self, frames, *, task, stop_event):
        with self._lock:
            self._stop = stop_event
            self._feedback = RunnerFeedback()
        client = engine = None
        try:
            if not stop_event.is_set():
                client = self._open_session(task, stop_event)
            if client is not None and not stop_event.is_set():
                engine = RemoteInferenceEngine(client, self.config, task=task)
                engine.start()
                engine.resume()
                self._drive(frames, engine, stop_event)
            return RunnerResult(True, "Stopped")
        except Exception as exc:
            return RunnerResult(False, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if engine is not None:
                    engine.stop()
                elif client is not None:
                    client.close()
            finally:
                with self._lock:
                    self._stop = None
                    self._feedback = RunnerFeedback(published_actions=self._feedback.published_actions)

    def _drive(self, frames, engine, stop):
        features = engine.client.capabilities.features
        # A lifecycle shutdown may request another hold after the goal exits.
        # Keep that goal's last target until the next goal starts sampling.
        frames.reset_state()
        clock = frames.clock
        start = previous = next_tick = clock.now_ns()
        published = 0
        holding = False
        sampled = False
        try:
            while not stop.is_set():
                now = clock.now_ns()
                if now < previous:
                    raise RuntimeError("Robot clock moved backwards during remote inference")
                previous = now
                if engine.failed:
                    raise RuntimeError(engine.failure_traceback)
                if now < next_tick:
                    # Remote request and observation deadlines use monotonic wall
                    # time even if the simulator has stopped advancing /clock.
                    engine.dispatch_allowed()
                    stop.wait(min((next_tick - now) / 1e9, 0.02))
                    continue
                # The first grid tick after now skips missed ticks and preserves the phase after a late wake-up.
                next_tick = tick_ns(start, num_ticks(now - start, self.fps), self.fps)
                captured = time.monotonic()
                frame = frames.sample_frame(fill_missing=False)
                if all(feature.name in frame for feature in features):
                    engine.submit_observation(_observation_features(frame, features), captured)
                    sampled = True
                elif sampled:
                    raise RuntimeError("Required observation missing during remote inference")
                action = engine.get_action(None)
                with self._lock:
                    if stop.is_set():
                        break
                    if not engine.dispatch_allowed():
                        if published and not holding:
                            frames.send_safety_action()
                            holding = True
                        engine.acknowledge_hold()
                    elif action is not None:
                        frames.publish_frame({"action": action.cpu().numpy()})
                        published += 1
                        holding = False
                    self._feedback = RunnerFeedback(engine.runtime.queue.qsize(), published)
        finally:
            if published and not holding:
                frames.send_safety_action()

    def feedback(self):
        with self._lock:
            return self._feedback

    def request_stop(self):
        with self._lock:
            if self._stop is not None:
                self._stop.set()

    def teardown(self):
        self.request_stop()
