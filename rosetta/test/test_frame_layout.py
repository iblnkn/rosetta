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

"""FrameLayout: shared-key concatenation, its inverse (split), zero-fill and features.

Multiple specs sharing one key concatenate into a flat vector in declaration
order; split undoes it for actions. The specs are built by hand, so the type
strings are labels only.
"""

import numpy as np
import pytest

from rosetta.contract.model import FieldKind
from rosetta.contract.schema import Align, Channel, Source, parse_contract
from rosetta.contract.specs import ActionStreamSpec, ObservationStreamSpec, iter_policy_specs
from rosetta.errors import ContractValidationError
from rosetta.frames.layout import FrameLayout, _feature, key_correspondence, relative_action_correspondence


def obs_spec(key, names, *, topic="/t", dtype="float32", namespace=None, **over):
    kwargs = dict(
        key=key,
        names=list(names),
        fps=30,
        source=Source(
            channel=Channel(topic=topic, type="sensor_msgs/msg/JointState"),
            align=Align("hold", "receive"),
        ),
        is_image=False,
        image_resize=None,
        dtype=dtype,
        namespace=namespace,
    )
    kwargs.update(over)
    return ObservationStreamSpec(**kwargs)


def image_spec(key, *, topic="/cam", resize=(48, 64)):
    return obs_spec(key, [], topic=topic, dtype="video", is_image=True, image_resize=resize)


def act_spec(key, names, *, topic="/cmd", dtype="float64", namespace=None):
    return ActionStreamSpec(
        key=key,
        names=list(names),
        fps=30,
        source=Source(
            channel=Channel(topic=topic, type="sensor_msgs/msg/JointState"),
            align=Align("hold", "receive"),
        ),
        dtype=dtype,
        namespace=namespace,
    )


# ---------- assemble: shared-key concatenation ----------


def test_shared_float_key_concatenates_in_declaration_order():
    specs = [
        obs_spec("observation.state", ["j1", "j2", "j3"], topic="/arm"),
        obs_spec("observation.state", ["grip"], topic="/gripper"),
    ]
    layout = FrameLayout(specs)
    frame = layout.assemble([np.array([1.0, 2.0, 3.0]), np.array([4.0])])
    np.testing.assert_array_equal(frame["observation.state"], np.array([1, 2, 3, 4], dtype=np.float32))


@pytest.mark.parametrize("dtype", ["int32", "int64", "bool"])
def test_shared_nonfloat_keys_concatenate(dtype):
    # bool/int keys concatenate every stream, like float keys.
    specs = [
        obs_spec("signal", ["a", "b"], topic="/s1", dtype=dtype),
        obs_spec("signal", ["c"], topic="/s2", dtype=dtype),
    ]
    layout = FrameLayout(specs)
    frame = layout.assemble([np.array([1, 0]), np.array([1])])
    assert frame["signal"].shape == (3,)
    np.testing.assert_array_equal(np.asarray(frame["signal"], dtype=np.int64), [1, 0, 1])


def test_interleaved_keys_are_key_major():
    # Declaration A, B, A: key order is first occurrence; A's slices stay
    # together in declaration order.
    specs = [
        obs_spec("a", ["a1"], topic="/1"),
        obs_spec("b", ["b1"], topic="/2"),
        obs_spec("a", ["a2"], topic="/3"),
    ]
    layout = FrameLayout(specs)
    assert layout.keys == ("a", "b")
    assert [(s.start, s.dim) for s in layout["a"].slices] == [(0, 1), (1, 1)]
    frame = layout.assemble([np.array([1.0]), np.array([2.0]), np.array([3.0])])
    np.testing.assert_array_equal(frame["a"], [1, 3])
    np.testing.assert_array_equal(frame["b"], [2])


def test_missing_stream_zero_fills_at_spec_dim():
    # bool/int zero-fill must match the spec's width, not default to one value.
    specs = [
        obs_spec("signal", ["a", "b"], topic="/s1", dtype="int32"),
        obs_spec("signal", ["c"], topic="/s2", dtype="int32"),
    ]
    layout = FrameLayout(specs)
    frame = layout.assemble([None, np.array([7])])
    np.testing.assert_array_equal(frame["signal"], [0, 0, 7])
    assert frame["signal"].dtype == np.int32


def test_assemble_shapes_match_features():
    specs = [
        obs_spec("observation.state", ["j1", "j2"], topic="/arm"),
        obs_spec("observation.state", ["grip"], topic="/gripper"),
        obs_spec("observation.env", [], topic="/scalar"),  # select-less single
        image_spec("observation.images.cam"),
        obs_spec("task2", [], topic="/str", dtype="string"),
    ]
    layout = FrameLayout(specs)
    feats = layout.features()
    frame = layout.assemble([None] * len(specs))  # all missing -> zero-fill

    for key, feat in feats.items():
        if feat["dtype"] == "string":
            assert frame[key] == ""
            continue
        assert frame[key].shape == tuple(feat["shape"]), key

    assert feats["observation.state"]["names"] == ["j1", "j2", "grip"]
    assert feats["observation.images.cam"]["shape"] == (48, 64, 3)
    assert frame["observation.images.cam"].dtype == np.uint8


def test_string_feature_is_a_lerobot_string():
    feats = FrameLayout([obs_spec("task2", [], topic="/str", dtype="string")]).features()
    assert feats["task2"] == {"dtype": "string", "shape": (1,), "names": None}


def test_build_feature_rejects_numeric_specs():
    # A numeric key's feature must cover the whole concatenated vector, which
    # one spec cannot know; only FrameLayout.features() builds it.
    with pytest.raises(ValueError, match="FrameLayout.features"):
        _feature(obs_spec("observation.state", ["a", "b"]))


def test_duplicate_rendered_names_rejected():
    # Uniqueness must hold on the RENDERED name: (namespace=None, "b.data")
    # and (namespace="b", "data") are distinct pairs that flatten identically.
    specs = [
        obs_spec("observation.state", ["b.data"], topic="/r"),
        obs_spec("observation.state", ["data"], topic="/r/b", namespace="b"),
    ]
    with pytest.raises(ContractValidationError, match="b.data"):
        FrameLayout(specs)


def test_namespaced_names_in_features():
    specs = [
        obs_spec("observation.state", ["pos"], topic="/arm/state", namespace="arm"),
        obs_spec("observation.state", ["pos"], topic="/base/state", namespace="base"),
    ]
    feats = FrameLayout(specs).features()
    assert feats["observation.state"]["names"] == ["arm.pos", "base.pos"]


def test_string_and_image_pass_through():
    specs = [
        image_spec("observation.images.cam"),
        obs_spec("task2", [], topic="/str", dtype="string"),
    ]
    layout = FrameLayout(specs)
    img = np.ones((48, 64, 3), dtype=np.uint8)
    frame = layout.assemble([img, "pick up the block"])
    np.testing.assert_array_equal(frame["observation.images.cam"], img)
    assert frame["task2"] == "pick up the block"


# ---------- split: the inverse ----------


def test_split_round_trips_assemble():
    specs = [
        act_spec("action", ["j1", "j2", "j3"], topic="/arm_cmd"),
        act_spec("action", ["grip"], topic="/grip_cmd"),
        act_spec("action.aux", ["x", "y"], topic="/aux_cmd"),
    ]
    layout = FrameLayout(specs)
    values = [np.array([1.0, 2.0, 3.0]), np.array([4.0]), np.array([5.0, 6.0])]
    frame = layout.assemble(values)
    parts = layout.split(frame)
    assert len(parts) == len(specs)
    for part, value in zip(parts, values, strict=False):
        np.testing.assert_array_equal(part, value)


def test_split_validates_total_length():
    # Short or long vectors must raise, not slice silently.
    specs = [
        act_spec("action", ["j1", "j2"], topic="/arm_cmd"),
        act_spec("action", ["grip"], topic="/grip_cmd"),
    ]
    layout = FrameLayout(specs)
    with pytest.raises(ValueError, match="length 3"):
        layout.split({"action": np.zeros(2)})
    with pytest.raises(ValueError, match="length 3"):
        layout.split({"action": np.zeros(5)})


def test_split_gives_each_spec_its_slice_of_every_row():
    # An action frame may carry the rows after the one playing now (FrameIO.publish_frame).
    layout = FrameLayout(
        [act_spec("action", ["j1", "j2"], topic="/arm_cmd"), act_spec("action", ["grip"], topic="/grip_cmd")]
    )
    rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    arm, grip = layout.split({"action": rows})
    np.testing.assert_array_equal(arm, [[1.0, 2.0], [4.0, 5.0]])
    np.testing.assert_array_equal(grip, [[3.0], [6.0]])
    with pytest.raises(ValueError, match="length 3"):
        layout.split({"action": np.zeros((2, 4))})


def test_split_missing_key_raises():
    layout = FrameLayout([act_spec("action", ["j1"])])
    with pytest.raises(KeyError, match="action"):
        layout.split({"other": np.zeros(1)})


def test_split_selectless_single_spec_is_scalar():
    # A select-less numeric spec is a scalar by contract (spec.dim == 1).
    layout = FrameLayout([act_spec("action", [])])
    (part,) = layout.split({"action": np.array([1.5])})
    np.testing.assert_array_equal(part, [1.5])


def test_split_rejects_unknown_keys():
    # A policy runner emitting a misnamed key must fail loudly, not be
    # silently part-consumed.
    layout = FrameLayout([act_spec("action", ["j1"])])
    with pytest.raises(ValueError, match="unknown key"):
        layout.split({"action": np.zeros(1), "action.typo": np.zeros(1)})


def test_split_emits_float64_preserving_nonfinite():
    # split must emit float64 and leave the wire-type cast to encoders, after
    # encode_value's finiteness gate. Casting an int32 key here would turn a
    # policy's NaN into INT_MIN, finite garbage that passes the gate.
    layout = FrameLayout([act_spec("action", ["j1", "j2"], dtype="int32")])
    (part,) = layout.split({"action": np.array([np.nan, 1.5])})
    assert part.dtype == np.float64
    assert np.isnan(part[0])  # survives to the gate
    assert part[1] == 1.5  # not truncated by an int cast


# ---------- validation ----------


def test_shared_key_mixed_dtype_rejected():
    specs = [
        obs_spec("observation.state", ["a"], topic="/1", dtype="float32"),
        obs_spec("observation.state", ["b"], topic="/2", dtype="float64"),
    ]
    with pytest.raises(ContractValidationError, match="different dtypes"):
        FrameLayout(specs)


def test_shared_key_selectless_spec_rejected():
    specs = [
        obs_spec("observation.state", ["a"], topic="/1"),
        obs_spec("observation.state", [], topic="/2"),
    ]
    with pytest.raises(ContractValidationError, match="no select"):
        FrameLayout(specs)


@pytest.mark.parametrize(
    "spec",
    [
        lambda topic: obs_spec("observation.x", [], topic=topic, dtype="string"),
        lambda topic: image_spec("observation.x", topic=topic),
    ],
    ids=["string", "image"],
)
def test_shared_non_numeric_key_rejected(spec):
    with pytest.raises(ContractValidationError, match="all-numeric"):
        FrameLayout([spec("/1"), spec("/2")])


def test_unsupported_numeric_dtype_rejected():
    # Backstop for hand-built specs; contract-loaded dtypes are already
    # vocabulary-checked in schema._validate_dtype.
    with pytest.raises(ContractValidationError, match="Unsupported dtype"):
        FrameLayout([obs_spec("observation.state", ["a"], dtype="complex64")])


def test_assemble_wrong_value_count_rejected():
    # The guard on the positional contract (values[i] pairs with specs[i]).
    layout = FrameLayout([obs_spec("observation.state", ["a", "b"])])
    with pytest.raises(ValueError, match="1 specs"):
        layout.assemble([np.zeros(2), np.zeros(2)])


def test_assemble_wrong_slice_length_rejected():
    # A decoder emitting the wrong length must not silently shift every
    # later slice of a shared key.
    specs = [
        obs_spec("observation.state", ["j1", "j2", "j3"], topic="/arm"),
        obs_spec("observation.state", ["grip"], topic="/gripper"),
    ]
    layout = FrameLayout(specs)
    with pytest.raises(ValueError, match="/arm"):
        layout.assemble([np.array([1.0, 2.0]), np.array([4.0])])


def test_assemble_selectless_stream_must_be_scalar():
    # Select-less numeric streams are scalars; a multi-element decoder
    # output errors with guidance instead of varying the key's width.
    layout = FrameLayout([obs_spec("observation.env", [], topic="/scalar")])
    frame = layout.assemble([np.array([3.5])])
    assert frame["observation.env"].shape == (1,)
    with pytest.raises(ValueError, match="add select"):
        layout.assemble([np.array([1.0, 2.0, 3.0])])


def test_mixed_role_shared_key_rejected():
    """A key fed by both observation-shaped and action-shaped specs has no
    single role — routing (state vs action column) would depend on which
    slice a consumer inspects. Reachable from YAML: sections are parsed
    independently, so observations.foo + actions.foo meet here."""
    with pytest.raises(ContractValidationError, match="observation-shaped.*action-shaped"):
        FrameLayout([obs_spec("foo", ["a"]), act_spec("foo", ["b"])])


def test_role_comes_from_section_not_key_name():
    """Role comes from the spec's TYPE (which section declared it), never the
    key's spelling: an observation named 'action_history' is not an action."""
    layout = FrameLayout(
        [
            obs_spec("action_history", ["a", "b"]),
            act_spec("cmd_vel", ["vx", "wz"]),
        ]
    )
    assert layout["action_history"].is_action is False
    assert layout["cmd_vel"].is_action is True


# ---------- tensors: declared shapes and device values ----------


def tensor_spec(key, shape, *, topic="/features", dtype="float32"):
    source = Source(
        channel=Channel(topic=topic, type="sensor_msgs/msg/JointState"), align=Align("hold", "receive"), shape=shape
    )
    return obs_spec(key, [], topic=topic, dtype=dtype, source=source)


def test_numeric_values_are_copies_of_the_held_sample():
    # A hold strategy serves the same array every tick until the next message,
    # so a consumer that normalizes in place must not change it.
    layout = FrameLayout([obs_spec("observation.state", ["a", "b"])])
    held = np.array([1.0, 2.0], dtype=np.float32)
    layout.assemble([held])["observation.state"] -= 10
    np.testing.assert_array_equal(layout.assemble([held])["observation.state"], [1.0, 2.0])


def test_tensor_key_keeps_its_declared_shape():
    layout = FrameLayout([tensor_spec("observation.features", (2, 3))])
    frame = layout.assemble([np.arange(6, dtype=np.float64)])
    assert frame["observation.features"].shape == (2, 3)
    assert frame["observation.features"].dtype == np.float32
    assert layout["observation.features"].shape == (2, 3)


def test_missing_tensor_zero_fills_at_its_shape():
    frame = FrameLayout([tensor_spec("observation.features", (2, 3))]).assemble([None])
    np.testing.assert_array_equal(frame["observation.features"], np.zeros((2, 3), np.float32))


def test_tensor_value_of_the_wrong_size_is_rejected():
    with pytest.raises(ValueError, match="observation.features"):
        FrameLayout([tensor_spec("observation.features", (2, 3))]).assemble([np.zeros(5)])


def test_tensor_feature_declares_its_shape():
    feats = FrameLayout([tensor_spec("observation.features", (4, 2, 2))]).features()
    assert feats["observation.features"] == {"dtype": "float32", "shape": (4, 2, 2), "names": None}


def test_device_value_alone_in_its_key_stays_on_its_device():
    from fake_arrays import FakeDeviceArray

    val = FakeDeviceArray(np.zeros((2, 3), np.float32))
    assert FrameLayout([tensor_spec("observation.features", (2, 3))]).assemble([val])["observation.features"] is val


def test_device_value_of_another_dtype_is_refused_rather_than_copied():
    from fake_arrays import FakeDeviceArray

    with pytest.raises(ValueError, match="device dtype float64, not float32"):
        FrameLayout([tensor_spec("observation.features", (2, 3))]).assemble([FakeDeviceArray(np.zeros((2, 3)))])


def test_shared_key_with_a_device_part_concatenates_on_the_host():
    from fake_arrays import FakeDeviceArray

    specs = [obs_spec("observation.state", ["a", "b"], topic="/arm"), obs_spec("observation.state", ["g"], topic="/g")]
    frame = FrameLayout(specs).assemble([FakeDeviceArray(np.array([1.0, 2.0], np.float32)), np.array([3.0])])
    assert isinstance(frame["observation.state"], np.ndarray)
    np.testing.assert_array_equal(frame["observation.state"], np.array([1, 2, 3], np.float32))


def depth_spec(key, *, resize=(8, 8), range_=(0.2, 4.0)):
    return obs_spec(
        key,
        [],
        topic="/depth",
        dtype="depth",
        is_image=True,
        image_resize=resize,
        source=Source(
            channel=Channel(topic="/depth", type="sensor_msgs/msg/Image", dtype="depth"),
            align=Align("hold", "receive"),
            range=range_,
        ),
    )


def test_a_depth_image_assembles_as_one_float32_channel_and_zero_fills():
    layout = FrameLayout([depth_spec("observation.images.depth")])
    assert layout["observation.images.depth"].np_dtype == np.float32
    assert layout.features()["observation.images.depth"] == {
        "dtype": "video",
        "shape": (8, 8, 1),
        "names": ["height", "width", "channels"],
    }
    depth = np.full((8, 8, 1), 1.5, dtype=np.float32)
    assert layout.assemble([depth])["observation.images.depth"].dtype == np.float32
    np.testing.assert_array_equal(layout.assemble([depth])["observation.images.depth"], depth)
    zeros = layout.assemble([None])["observation.images.depth"]
    assert zeros.dtype == np.float32 and zeros.shape == (8, 8, 1) and not zeros.any()


# ---------- key_correspondence: state and action, value by value ----------


def _pair(state_select, state_apply, action_select, action_apply):
    """observation.state and action layouts of a contract built from these selects and applies."""
    contract = parse_contract(f"""
robot_type: test
robot_interface: fake
fps: 30
observations:
  observation.state:
    channel: {{topic: /joint_states, type: fake/Vector}}
    align: {{strategy: hold, timeline: arrival}}
    select: {state_select}
    apply: {state_apply}
actions:
  action:
    channel: {{topic: /cmd, type: fake/Vector}}
    align: {{strategy: hold, timeline: arrival}}
    select: {action_select}
    apply: {action_apply}
""")
    layout = FrameLayout(list(iter_policy_specs(contract)))
    return layout["observation.state"], layout["action"]


def test_the_so101_contract_corresponds_with_a_name_warning_per_joint(fake_interface):
    # The demos' SO-ARM101: one joint named two ways, and a clamp only on the action.
    state, action = _pair(
        "[position.shoulder_pan_joint, position.gripper_joint]",
        "[rad2deg]",
        "[shoulder_pan.pos, gripper.pos]",
        "[{clamp: {min: -3.14159, max: 3.14159}}, rad2deg]",
    )
    problems, warnings = key_correspondence(state, action)
    assert problems == []
    assert len(warnings) == 2 and "shoulder_pan.pos" in warnings[0]


def test_values_in_other_units_do_not_correspond(fake_interface):
    state, action = _pair("[j1, j2]", "[rad2deg]", "[j1, j2]", "[]")
    problems, _ = key_correspondence(state, action)
    assert len(problems) == 2 and "apply rad2deg" in problems[0] and "no apply that changes values" in problems[0]


def test_an_excluded_position_is_not_paired(fake_interface):
    state, action = _pair("[j1, j2]", "[]", "[j1, grip]", "[]")
    assert key_correspondence(state, action, exclude_dims=[1]) == ([], [])


def test_an_action_wider_than_the_state_does_not_correspond(fake_interface):
    state, action = _pair("[j1]", "[]", "[j1, j2]", "[]")
    problems, _ = key_correspondence(state, action)
    assert problems == ["action has 2 values but observation.state only 1"]


# ---------- groups: a key's sources as named slices ----------


def _layout(text):
    return FrameLayout(list(iter_policy_specs(parse_contract(text))))


HEAD = """
robot_type: test
robot_interface: fake
fps: 30
"""
GROUPED = (
    HEAD
    + """
observations:
  observation.state:
    - group: arm
      channel: {topic: /joint_states, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [position.j1, position.j2]
      apply: [rad2deg]
    - group: gripper
      channel: {topic: /joint_states, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [position.g]
      apply: [rad2deg]
actions:
  action:
    - group: arm
      channel: {topic: /cmd, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [j1.pos, j2.pos]
      apply: [rad2deg]
    - group: gripper
      channel: {topic: /cmd, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [g.pos]
      apply: [rad2deg]
"""
)


def test_groups_are_the_keys_sources_named_and_placed(fake_interface):
    layout = _layout(GROUPED)
    assert [(g.name, g.start, g.end, g.kind, g.names) for g in layout["observation.state"].groups()] == [
        ("arm", 0, 2, FieldKind.CONTINUOUS, ("arm.position.j1", "arm.position.j2")),
        ("gripper", 2, 3, FieldKind.CONTINUOUS, ("gripper.position.g",)),
    ]


def test_an_ungrouped_source_is_named_after_its_topic_else_its_key(fake_interface):
    two_topics = (
        HEAD
        + """
observations:
  observation.state:
    - channel: {topic: /arm/joint_states, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [j1]
    - channel: {topic: /gripper/state, type: fake/Vector}
      align: {strategy: hold, timeline: arrival}
      select: [g]
actions:
  action.base:
    channel: {topic: /cmd_vel, type: fake/Vector}
    align: {strategy: hold, timeline: arrival}
    select: [vx]
"""
    )
    layout = _layout(two_topics)
    assert [g.name for g in layout["observation.state"].groups()] == ["arm", "gripper"]  # derived namespaces
    assert [g.name for g in layout["action.base"].groups()] == ["base"]  # the key's last segment
    one_topic_twice = GROUPED.replace("    - group: arm\n      channel", "    - channel").replace(
        "    - group: gripper\n      channel", "    - channel"
    )
    layout = _layout(one_topic_twice)
    assert [g.name for g in layout["observation.state"].groups()] == ["state", "state_2"]  # numbered, never equal
    # Derived names are identifiers too: a topic segment may start with a digit.
    digit_topics = two_topics.replace("/arm/", "/2arm/").replace("/gripper/", "/gripper-2/")
    names = [g.name for g in _layout(digit_topics)["observation.state"].groups()]
    assert all(name.isidentifier() for name in names), names


def _grouped(state, action):
    """observation.state and action layouts from ``(group, select, apply)`` sources, in order."""

    def sources(topic, groups):
        return "".join(
            f"""
    - group: {group}
      channel: {{topic: {topic}, type: fake/Vector}}
      align: {{strategy: hold, timeline: arrival}}
      select: {select}
      apply: {apply}"""
            for group, select, apply in groups
        )

    layout = _layout(
        HEAD
        + "observations:\n  observation.state:"
        + sources("/joint_states", state)
        + "\nactions:\n  action:"
        + sources("/cmd", action)
        + "\n"
    )
    return layout["observation.state"], layout["action"]


ARM = ("arm", "[j1, j2]", "[rad2deg]")
GRIPPER = ("gripper", "[g]", "[]")


def test_grouped_state_and_action_correspond_by_group(fake_interface):
    layout = _layout(GROUPED)
    problems, warnings = key_correspondence(layout["observation.state"], layout["action"])
    assert problems == []
    # The joints are named two ways, which only the author can vouch for.
    assert [w.split(" is ")[0] for w in warnings] == ["group arm", "group gripper"]


@pytest.mark.parametrize("by_position", [False, True])
def test_a_reordered_action_corresponds_by_group_but_not_by_position(fake_interface, by_position):
    state, action = _grouped([ARM, GRIPPER], [GRIPPER, ARM])
    problems, _ = key_correspondence(state, action, by_position=by_position)
    if by_position:
        assert problems == [
            "group gripper is at action[0:1] but observation.state[2:3]",
            "group arm is at action[1:3] but observation.state[0:2]",
        ]
    else:
        assert problems == []


@pytest.mark.parametrize(
    ("state", "action", "problem"),
    [
        pytest.param([ARM], [ARM, GRIPPER], "action group gripper has no namesake in observation.state", id="missing"),
        pytest.param([ARM, ("gripper", "[g, g2]", "[]")], [ARM, GRIPPER], "they differ in width", id="width"),
        pytest.param(
            [ARM, GRIPPER],
            [("arm", "[j1, j2]", "[]"), GRIPPER],
            "group arm has no apply that changes values",
            id="units",
        ),
    ],
)
def test_an_action_group_without_a_like_namesake_does_not_correspond(fake_interface, state, action, problem):
    problems, _ = key_correspondence(*_grouped(state, action))
    assert len(problems) == 1 and problem in problems[0]


def test_a_state_group_the_action_lacks_is_fine(fake_interface):
    state, action = _grouped([ARM, GRIPPER, ("base", "[vx]", "[]")], [ARM, GRIPPER])
    assert key_correspondence(state, action, by_position=True) == ([], [])


def test_an_excluded_group_needs_no_namesake(fake_interface):
    state, action = _grouped([ARM], [ARM, GRIPPER])
    assert key_correspondence(state, action, exclude_dims=[2], by_position=True) == ([], [])


def test_a_position_facing_an_effort_is_a_warning(fake_interface):
    state, action = _grouped([("arm", "[position.j1, position.j2]", "[]")], [("arm", "[effort.j1, effort.j2]", "[]")])
    problems, warnings = key_correspondence(state, action)
    assert problems == []
    assert warnings == [
        "group arm is arm.effort.j1, arm.effort.j2 in action and arm.position.j1, arm.position.j2 in "
        "observation.state: make sure they are one quantity"
    ]


def test_relative_actions_pair_the_layouts_action_with_its_state(fake_interface):
    layout = _layout(GROUPED)
    assert relative_action_correspondence(layout) == key_correspondence(layout["observation.state"], layout["action"])
    # The positions a policy keeps absolute aren't paired: here, all of them.
    assert relative_action_correspondence(layout, absolute=lambda action: range(action.dim)) == ([], [])


def test_relative_actions_name_a_key_the_contract_lacks(fake_interface):
    no_state = _layout(GROUPED.replace("observation.state", "observation.joints"))
    assert relative_action_correspondence(no_state) == (
        ["the contract gives no observation.state, which relative actions pair"],
        [],
    )
