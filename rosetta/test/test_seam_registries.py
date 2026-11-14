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

"""The dataset-writer, policy-runner and policy-model registries: entry-point resolution and fail-fast validation.

Everything here fakes ``importlib.metadata`` (each registry's ``_ilm`` handle),
so no real distribution metadata is involved.
"""

import types

import pytest

from rosetta.data import registry as data_registry
from rosetta.data.registry import (
    DATASET_WRITER_GROUP,
    FRAME_READER_GROUP,
    available_dataset_writers,
    available_frame_readers,
    load_dataset_writer,
    load_frame_reader,
)
from rosetta.policies import registry as policies_registry
from rosetta.policies.registry import (
    POLICY_MODEL_GROUP,
    POLICY_RUNNER_GROUP,
    available_policy_runners,
    load_policy_model,
    load_policy_runner,
)


class GoodWriter:
    def open(self, **kwargs):
        pass

    def add_frame(self, frame):
        pass

    def save_episode(self):
        pass

    def discard_episode(self):
        pass

    def finalize(self):
        pass


class GoodRunner:
    def setup(self, host, contract):
        pass

    def run(self, frames, *, task, stop_event):
        pass

    def feedback(self):
        pass

    def request_stop(self):
        pass

    def teardown(self):
        pass


class GoodModel:
    def setup(self, host):
        pass

    def predict(self, request):
        pass

    def capabilities(self):
        pass

    def reset(self):
        pass

    def teardown(self):
        pass


class MissingMethodsWriter:
    """No save_episode/discard_episode/finalize."""

    def open(self, **kwargs):
        pass

    def add_frame(self, frame):
        pass


class NeedsArgs:
    def __init__(self, required):
        self.required = required

    def setup(self, host, contract):
        pass

    def run(self, frames, *, task, stop_event):
        pass

    def feedback(self):
        pass

    def request_stop(self):
        pass

    def teardown(self):
        pass


def _fake_ep(name, obj, dist_name="somedist", group=DATASET_WRITER_GROUP):
    return types.SimpleNamespace(
        name=name,
        group=group,
        dist=types.SimpleNamespace(name=dist_name),
        load=lambda: obj,
    )


def _install(monkeypatch, eps_by_group):
    fake = types.SimpleNamespace(entry_points=lambda group=None: eps_by_group.get(group, []))
    for registry in (data_registry, policies_registry):
        monkeypatch.setattr(registry, "_ilm", fake)


@pytest.mark.parametrize(
    ("group", "cls", "load"),
    [
        (DATASET_WRITER_GROUP, GoodWriter, load_dataset_writer),
        (POLICY_RUNNER_GROUP, GoodRunner, load_policy_runner),
        (POLICY_MODEL_GROUP, GoodModel, load_policy_model),
    ],
    ids=["writer", "runner", "model"],
)
def test_load_happy_path(monkeypatch, group, cls, load):
    _install(monkeypatch, {group: [_fake_ep("good", cls, group=group)]})
    assert isinstance(load("good"), cls)


def test_unknown_name_error_lists_available(monkeypatch):
    _install(
        monkeypatch,
        {DATASET_WRITER_GROUP: [_fake_ep("beta", GoodWriter), _fake_ep("alpha", GoodWriter)]},
    )
    with pytest.raises(ValueError, match=r"No dataset writer 'nope'.*Available: alpha, beta"):
        load_dataset_writer("nope")


def test_unknown_name_none_installed(monkeypatch):
    _install(monkeypatch, {})
    with pytest.raises(ValueError, match=r"\(none installed\)"):
        load_policy_runner("anything")


def test_non_conforming_impl_raises_naming_missing_members(monkeypatch):
    _install(monkeypatch, {DATASET_WRITER_GROUP: [_fake_ep("partial", MissingMethodsWriter)]})
    with pytest.raises(TypeError, match=r"does not implement DatasetWriter.*discard_episode.*finalize.*save_episode"):
        load_dataset_writer("partial")


def _raise_import_error():
    raise ImportError("plugin deps missing")


@pytest.mark.parametrize(
    ("load", "error", "match"),
    [
        (lambda: NeedsArgs, TypeError, "required"),  # constructor needs arguments
        (_raise_import_error, ImportError, "plugin deps missing"),  # plugin import chain broken
    ],
    ids=["constructor", "import"],
)
def test_plugin_failures_propagate_raw(monkeypatch, load, error, match):
    """Load and construction errors escape unwrapped: their tracebacks already
    name the failing module or class, which no registry wrapper improves on."""
    ep = types.SimpleNamespace(
        name="broken", group=POLICY_RUNNER_GROUP, dist=types.SimpleNamespace(name="d"), load=load
    )
    _install(monkeypatch, {POLICY_RUNNER_GROUP: [ep]})
    with pytest.raises(error, match=match):
        load_policy_runner("broken")


def test_non_class_entry_point_rejected(monkeypatch):
    """The documented contract is a class; a factory function is rejected even
    if calling it would return a conforming object."""

    def writer_factory():
        return GoodWriter()

    _install(monkeypatch, {DATASET_WRITER_GROUP: [_fake_ep("factory", writer_factory)]})
    with pytest.raises(TypeError, match="must be a class"):
        load_dataset_writer("factory")


def test_none_member_named_in_error(monkeypatch):
    """A member set to None fails isinstance but passes hasattr; the error still names it."""

    class NoneFinalizeWriter(GoodWriter):
        finalize = None

    _install(monkeypatch, {DATASET_WRITER_GROUP: [_fake_ep("halfbaked", NoneFinalizeWriter)]})
    with pytest.raises(TypeError, match=r"missing or non-callable: finalize"):
        load_dataset_writer("halfbaked")


def test_duplicate_requested_name_raises_naming_both_dists(monkeypatch):
    _install(
        monkeypatch,
        {
            DATASET_WRITER_GROUP: [
                _fake_ep("dup", GoodWriter, dist_name="dist-a"),
                _fake_ep("dup", GoodWriter, dist_name="dist-b"),
            ]
        },
    )
    with pytest.raises(ValueError, match=r"'dup' is registered more than once.*dist-a, dist-b"):
        load_dataset_writer("dup")


def test_duplicate_of_other_name_does_not_block(monkeypatch):
    _install(
        monkeypatch,
        {
            DATASET_WRITER_GROUP: [
                _fake_ep("good", GoodWriter),
                _fake_ep("dup", GoodWriter, dist_name="dist-a"),
                _fake_ep("dup", GoodWriter, dist_name="dist-b"),
            ]
        },
    )
    assert isinstance(load_dataset_writer("good"), GoodWriter)


def test_available_sorted_and_deduped(monkeypatch):
    _install(
        monkeypatch,
        {
            DATASET_WRITER_GROUP: [_fake_ep("zeta", GoodWriter), _fake_ep("alpha", GoodWriter)],
            POLICY_RUNNER_GROUP: [
                _fake_ep("dup", GoodRunner, dist_name="dist-a", group=POLICY_RUNNER_GROUP),
                _fake_ep("dup", GoodRunner, dist_name="dist-b", group=POLICY_RUNNER_GROUP),
                _fake_ep("alpha", GoodRunner, group=POLICY_RUNNER_GROUP),
            ],
        },
    )
    assert available_dataset_writers() == ["alpha", "zeta"]
    assert available_policy_runners() == ["alpha", "dup"]


class GoodReader:
    def __init__(self, *, source="x"):
        self.source = source

    def features(self):
        pass

    def prepare(self, windows):
        pass

    def info(self):
        pass

    def stats(self):
        pass

    def read(self, indices, *, keys=None):
        return []


class PartialReader:
    def __init__(self, **options):
        pass

    def info(self):
        pass


def _install_readers(monkeypatch, eps):
    monkeypatch.setattr(data_registry, "_ilm", types.SimpleNamespace(entry_points=lambda group=None: eps))


def test_load_frame_reader_passes_options(monkeypatch):
    _install_readers(monkeypatch, [_fake_ep("good", GoodReader, group=FRAME_READER_GROUP)])
    reader = load_frame_reader("good", source="catalog")
    assert isinstance(reader, GoodReader)
    assert reader.source == "catalog"


def test_load_frame_reader_names_missing_members(monkeypatch):
    _install_readers(monkeypatch, [_fake_ep("partial", PartialReader, group=FRAME_READER_GROUP)])
    with pytest.raises(
        TypeError,
        match=r"does not implement FrameReader \(missing or non-callable: features, prepare, read, stats\)",
    ):
        load_frame_reader("partial")


def test_load_frame_reader_unknown_lists_available(monkeypatch):
    _install_readers(monkeypatch, [_fake_ep("rerun", GoodReader, group=FRAME_READER_GROUP)])
    with pytest.raises(ValueError, match=r"No frame reader 'nope'.*Available: rerun"):
        load_frame_reader("nope")
    assert available_frame_readers() == ["rerun"]


def test_a_model_that_cannot_reset_is_rejected_naming_it(monkeypatch):
    # inference_node resets a model between sessions, so one that can't must
    # fail at load, not on the second run.
    class NoReset:
        def setup(self, host):
            pass

        def predict(self, request):
            pass

        def capabilities(self):
            pass

        def teardown(self):
            pass

    _install(monkeypatch, {POLICY_MODEL_GROUP: [_fake_ep("old", NoReset, group=POLICY_MODEL_GROUP)]})
    with pytest.raises(TypeError, match=r"does not implement PolicyModel \(missing or non-callable: reset\)"):
        load_policy_model("old")
