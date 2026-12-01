# LeRobot 0.7 remote policy runner

Select `framework:=lerobot_remote` to run a ROS `RunPolicy` goal against an existing LeRobot 0.7.0 deployment. The server owns the checkpoint, processors and inference device. Each goal opens one exclusive Zenoh session and carries the goal prompt with its observations. The ROS node reports the queue depth and number of policy actions it published.

## Install

Build and source `rosetta_ros` and `rosetta_interfaces` in your ROS environment. From the repository root, install the remote runner in the Python environment used by the ROS node.

```sh
python -m pip install ./rosetta ./policies/lerobot/lerobot_remote_rosetta
```

Use a separate Python 3.12 environment for the stock server CLI. On Python 3.14, Draccus 0.11.6 fails while constructing the server's CLI parser (`str | None is not callable`). The ROS client runs on ROS 2 Lyrical with Python 3.14.

```sh
python3.12 -m venv .venv-server
.venv-server/bin/python -m pip install 'lerobot[remote]==0.7.0'
.venv-server/bin/lerobot-policy-server --config_path=/absolute/path/server.yaml
```

The server config specifies a deployment name, a checkpoint with its processors, the action rate, ordered feature schemas and a Zenoh listen endpoint. Install any additional dependencies required by the checkpoint in the server environment. [LeRobot 0.7 server configuration](https://huggingface.co/docs/lerobot/v0.7.0/en/remote_inference)

## Run a ROS goal

The remote runner serves action policies and requires `is_classifier=false` (the default).

Set the client endpoint, deployment name and semantic convention to match the server. This example connects over loopback. Set LeRobot's optional `expected_artifact` to require a specific checkpoint identity.

```yaml
endpoint: tcp/127.0.0.1:7447
deployment: example-policy
semantics: joint-position-rad
```

In a sourced ROS shell, launch with the robot's live contract. Match the contract fps to the deployment's action rate. Declare the ordered, named float32 `action` vector and each model input with its wire dtype and shape. Images use HWC uint8 RGB. Use `channel.safety: hold` for last-target retention or `zeros` for streams whose neutral command is zero.

```sh
ros2 launch rosetta_ros policy_runner_launch.py \
  framework:=lerobot_remote contract_path:=/absolute/path/robot.yaml \
  remote_config_path:=/absolute/path/client.yaml use_sim_time:=true
ros2 action send_goal /run_policy rosetta_interfaces/action/RunPolicy \
  '{prompt: "Hold the current joint positions", max_duration_s: 5.0}' --feedback
```

The client validates the Rosetta observation and action schemas against the deployment before sending frames. It samples on the robot clock, skips incomplete startup frames and ends a goal if an input disappears after sampling starts. For streams that must expire, use Rosetta's `asof` alignment with an explicit tolerance. LeRobot enforces its remote deadlines in wall time. Cancelling releases a paused simulation wait and sends the contract's safety command after active motion. A later goal acquires a new server session.

## Run one prediction per control step

You can pass the entire observation frame. The predictor selects the deployment's inputs and copies device arrays to host memory before sending them.

A control loop can request one action for one captured frame. Use this with a checkpoint whose prediction and execution horizons are both one. The inputs are Rosetta frame keys, with numeric vectors in declared component order and RGB images in HWC uint8. LeRobot validates the deployment schema at admission.

```python
import time

from lerobot.inference.factory import RemoteInferenceConfig
from lerobot_remote_rosetta.runner import RemotePolicyRunner
from rosetta.contract.schema import load_contract

runner = RemotePolicyRunner()
runner.configure(load_contract(contract_path), RemoteInferenceConfig(
    deployment=deployment_name, endpoint=endpoint, semantics=robot_semantics,
    mode="chunk", chunk_merge="append", encoding="raw",
))
with runner.single_step_session(task) as predict:
    captured = time.monotonic()
    frame = frames.sample_frame(fill_missing=False)
    action = predict(frame, capture_time=captured)
```

The caller checks freshness on its control clock and applies its usual command limits before dispatch. Use the predictor from one control thread. A failed exchange invalidates the predictor, and exiting the context releases the session.

## Run the adapter tests

Run the adapter tests from the repository root with the remote runner installed.

```sh
python -m unittest discover -s policies/lerobot/lerobot_remote_rosetta/test -v
```
