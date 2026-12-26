# Add a policy runner

Run your framework's policies on a Rosetta robot. Most frameworks need only
a policy model: a class that `inference_node` loads to turn one observation
into a chunk of actions. Core's `chunk` runner, the default of
`policy_runner_node`, plays those chunks on the robot, and it imports no
framework, so the robot side stays as it is. Write a policy runner only when
your framework has to run in `policy_runner_node`'s own process, next to the
robot, with its own control loop.

Neither a model nor a runner imports ROS: the robot reaches a runner only
through frames, and a model sees only inference requests. Where your
framework hosts a run itself, open the robot with
`load_robot_interface(contract.robot_interface).connect(...)` from
`rosetta.robots.protocols` instead, as `lerobot_robot_rosetta` does. To write
your framework's dataset format as well, write a dataset writer too
([Add a dataset writer](add-a-dataset-writer.md)). The
[Python API](../reference/python-api.md) lists the names you can import.

## Write a policy model

`inference_node` calls `setup` and then `capabilities` at configure,
`predict` once per request, `reset` before the first request of a new
session, and `teardown` at cleanup or shutdown:

```python
# my_framework/model.py
import numpy as np

from rosetta.contract.sidecar import checkpoint_contract
from rosetta.policies.inference import InferenceReply, ModelCapabilities


class MyModel:
    def setup(self, host):
        host.declare("pretrained_name_or_path", "", "Checkpoint to load", read_only=True)
        checkpoint = host.get("pretrained_name_or_path")
        self._model = load_my_model(checkpoint)
        stored = checkpoint_contract(checkpoint)
        self._contract = stored.read_text() if stored is not None else ""

    def predict(self, request):
        actions = np.asarray(self._model(request.features), np.float32)  # (steps, action_dim)
        return InferenceReply(request.request_id, actions, self._model.chunk_size)

    def capabilities(self):
        return ModelCapabilities(
            execution_steps=self._model.chunk_size, contract=self._contract, description="my model"
        )

    def reset(self):
        self._model.reset()

    def teardown(self):
        self._model = None
```

`load_my_model` stands for your framework's loading code. What the model
has to handle:

- `request.features` maps the contract's keys to arrays, the feature names
  `rosetta_port` wrote into the dataset. Images arrive as HWC uint8 RGB,
  numeric keys as float32 vectors, and string keys are left out.
- `request.task` is the run's task. `request.session_id` names the run.
  `request.plan` is what the robot is still playing, in robot units, or
  `None`. A model that predicts each chunk afresh ignores it. One that
  continues the plan starts from row `plan.delay` of `plan.remaining`, and
  keeps any earlier output it needs in its own space itself, found by
  `plan.reply_id` and `plan.played`.
- `InferenceReply.actions` is `(steps, action_dim)` float32 in robot units,
  in the order of the contract's action `select`. Row 0 is the action for the
  tick after the observation, as in a ported frame. The runner plays the first
  `execution_steps` rows, one per tick, and publishes each on the contract's
  action topics.
- `capabilities` says what the model is and takes, for the runner's log and
  checks. Leave `observation_frames` at 1: Rosetta sends the current frame
  only. Report the contract stored with the checkpoint, so the runner can
  refuse a contract that gives other frames: the node reads none itself.
  `checkpoint_contract` finds it in a checkpoint directory. A model that
  resolves a Hub id passes the directory it downloaded to. The node puts the
  framework and the checkpoint in front of `description`.
- Raise for a request the model can't serve. The node answers with the error
  in the reply, and the run ends with `Inference failed: <error>`.
- `host` holds the model's settings, as parameters of `inference_node`.
  Declare each one with a default, then read it with `host.get`. `declare`
  does nothing for a name that already exists.

Register the class under `rosetta.policy_models` in your package's
`setup.py`:

```python
entry_points={
    "rosetta.policy_models": ["myfw = my_framework.model:MyModel"],
},
```

Install the package into the Python environment `rosetta_ros` runs in, or
build it in a colcon workspace you source, and rebuild or reinstall it after
adding the entry point. The nodes find only the models installed there.
Check that Rosetta finds it, with the same environment's `python3`:

```bash
python3 -c "from rosetta.policies.registry import available_policy_models; print(available_policy_models())"
```

Name it in the inference node's params file and launch both nodes:

```yaml
# myfw.yaml
inference:
  ros__parameters:
    framework: myfw
```

```bash
ros2 launch rosetta_ros policy_runner_launch.py inference_params_file:=myfw.yaml \
    contract_path:=robot.yaml pretrained_name_or_path:=<checkpoint>
```

The runner's `chunk.*` parameters set when it asks for the next chunk and
how a chunk joins the queue. They are listed under
[Chunk runner parameters](../reference/nodes.md#chunk-runner-parameters).
Contracts don't name a framework, so a contract written for LeRobot runs
unchanged on yours.

## Write a policy runner

A runner is a Python class that implements `PolicyRunner` from
`rosetta.policies.protocols`, has a constructor that takes no arguments, and is
registered under the `rosetta.policy_runners` entry point. Core's
`rosetta.policies.chunk_runner` is the full example. `policy_runner_node`
calls `setup` at configure, `run` once per goal, `feedback` at
`feedback_rate_hz` while a goal runs, and `teardown` at cleanup or shutdown:

```python
# my_framework/runner.py
from rosetta.policies.protocols import RunnerFeedback, RunnerResult


class MyRunner:
    def setup(self, host, contract):
        host.declare("rate_hz", 10.0, "Control loop rate", read_only=True)
        self._period = 1.0 / host.get("rate_hz")
        self._actions = 0
        host.logger.info(f"MyRunner ready at {host.get('rate_hz')} Hz")

    def run(self, frames, *, task, stop_event):
        self._actions = 0
        while not stop_event.wait(self._period):
            if not frames.warmed_up:
                continue
            observation = frames.sample_frame()
            # A real runner calls its policy on observation and publishes the
            # result with frames.publish_frame({"action": ...}).
            self._actions += 1
        return RunnerResult(success=True, message="Stopped")

    def feedback(self):
        return RunnerFeedback(queue_depth=0, published_actions=self._actions)

    def request_stop(self):
        pass

    def teardown(self):
        pass
```

What the runner has to handle:

- `host` holds the runner's settings. The host declares `contract_path` and
  `pretrained_name_or_path` before `setup`, so a runner reads those with
  `host.get`. A runner that publishes the contract's `rewards` instead of its
  `actions` carries a class attribute `output = "rewards"`; the host then
  publishes those channels. Declare each one with a default, then
  read it with `host.get`. Under ROS 2 each setting is a parameter of
  `policy_runner_node`, so params files and `--ros-args -p` set it.
  `declare` does nothing for a name that already exists, so `setup` runs
  again cleanly after a cleanup and configure.
- `frames` is the live robot, a `FrameIO`: `sample_frame()` returns the
  current observation frame, `warmed_up` is true once every observation
  stream has delivered a value, `publish_frame()` publishes one action
  frame keyed by contract key, and `clock.simulated` is true when the robot
  runs on a simulator's clock.
- `run` blocks until `stop_event` is set or the policy finishes. A run that
  stops because it was asked to is a success. Return
  `RunnerResult(success=False, message=...)` only for a real failure, which
  the node reports as `termination_reason: error`.
- The node sets `stop_event` and calls `request_stop()` together, from
  another thread. Use `request_stop` to wake a run blocked in I/O, such as a
  socket read. It's also called with no run active, so clear anything it
  latches at the start of `run`.
- `feedback()` is also called from another thread while `run` blocks. Its
  counters are `uint32` in `RunPolicy` feedback, so keep them non-negative.
- `teardown` releases what `setup` started, such as a server process.
- To reach a model in an inference node from your own runner, open the link
  in `setup` with `host.inference_link("inference")` and send each
  observation with
  `link.infer(InferenceRequest(session_id, request_id, task, features))`.
  `infer` raises `TimeoutError` when no reply comes within the node's
  `inference_timeout_s`, and returns a
  reply whose `error` is set when the model raised. Use one `session_id` per
  run.

Advertise the class under a name in your package's `setup.py`:

```python
entry_points={
    "rosetta.policy_runners": ["myfw = my_framework.runner:MyRunner"],
},
```

A class missing part of the protocol is rejected when it loads:

```text
TypeError: Entry point 'myfw' in group 'rosetta.policy_runners' (my_framework) does not implement PolicyRunner (missing or non-callable: feedback, request_stop, run, teardown).
```

The launch file has no `runner` argument. Set it, and your runner's own
settings, in a params file:

```yaml
# myfw-runner.yaml
policy_runner:
  ros__parameters:
    runner: myfw
    rate_hz: 20.0
```

```bash
ros2 launch rosetta_ros policy_runner_launch.py params_file:=myfw-runner.yaml \
    contract_path:=robot.yaml launch_inference_node:=false
```

The node logs `Configured: contract=robot.yaml, runner=myfw` when it
configures. An unknown runner name fails with a `ValueError` that lists the
installed names.

## Package it

A model or a runner is an ordinary Python package, so it can live in its own
repository with its own releases. Depend on `rosetta`. Add `rosetta_ros` only
as a test dependency, and only if your tests load `robot_interface: ros2`
contracts. To build it in a ROS 2 workspace with colcon, give it a
`package.xml` with build type `ament_python`, as
[`policies/lerobot/lerobot_rosetta`](https://github.com/iblnkn/rosetta/tree/main/policies/lerobot/lerobot_rosetta)
does.

Rosetta's
[CONTRIBUTING.md](https://github.com/iblnkn/rosetta/blob/main/CONTRIBUTING.md)
says when a package belongs in the `rosetta` repository instead.
