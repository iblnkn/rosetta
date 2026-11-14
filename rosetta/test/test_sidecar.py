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

"""scan_inline_codec_paths: the pre-load audit of a hub-resolved contract must
surface every inline decoder/encoder WITHOUT importing anything -- it exists
precisely because load_contract's parse already imports those paths."""

import sys

import pytest

from rosetta.contract.sidecar import (
    contract_digest,
    scan_inline_codec_paths,
)


def test_scan_finds_nested_inline_codecs_and_ignores_blanks(tmp_path):
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        "robot_interface: ros2\n"
        "fps: 30\n"
        "observations:\n"
        "  observation.state:\n"
        "    channel:\n"
        "      topic: /joint_states\n"
        "      decoder: 'my_pkg.codecs:decode_state'\n"
        "actions:\n"
        "  action:\n"
        "    - channel:\n"
        "        topic: /cmd_a\n"
        "        encoder: 'my_pkg.codecs:encode_a'\n"
        "    - channel:\n"
        "        topic: /cmd_b\n"
        "        encoder: '   '\n"  # whitespace-only: treated as absent, like the schema does
    )

    assert sorted(scan_inline_codec_paths(contract)) == [
        ("decoder", "my_pkg.codecs:decode_state"),
        ("encoder", "my_pkg.codecs:encode_a"),
    ]


def test_scan_imports_nothing(tmp_path):
    """The whole point: the audit must run before any import happens."""
    module_name = "definitely_not_installed_codec_module_xyz"
    contract = tmp_path / "contract.yaml"
    contract.write_text(f"observations:\n  s:\n    channel:\n      decoder: '{module_name}:fn'\n")

    paths = scan_inline_codec_paths(contract)

    assert paths == [("decoder", f"{module_name}:fn")]
    assert module_name not in sys.modules


BASE = """\
x-qos: &qos {depth: 10}
fps: 30
actions:
  action: {channel: {topic: /cmd, qos: *qos}}
"""


@pytest.mark.parametrize(
    "same",
    [
        pytest.param("# a comment\n" + BASE, id="comment"),
        pytest.param(BASE.replace("fps: 30", "fps:    30"), id="whitespace"),
        pytest.param(BASE.replace("fps: 30\n", "") + "fps: 30\n", id="key-order"),
        pytest.param(BASE.replace("x-qos: &qos {depth: 10}", "x-qos: &qos {depth: 10}\nx-note: unused"), id="x-keys"),
    ],
)
def test_the_digest_ignores_what_contract_loading_ignores(same):
    assert contract_digest(same) == contract_digest(BASE)


def test_the_digest_changes_with_any_value():
    assert contract_digest(BASE.replace("depth: 10", "depth: 5")) != contract_digest(BASE)
    assert contract_digest(BASE.replace("/cmd", "/command")) != contract_digest(BASE)
