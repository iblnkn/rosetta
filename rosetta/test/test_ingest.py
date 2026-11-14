# Copyright 2026 Isaac Blankenau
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

"""StreamIngest in core: timeline enforcement, decode guarding, warn-once state, with an injected extractor.

The robot interface knows its messages' timelines; core only knows to drop a
message that lacks the one the contract chose, and one that fails to decode,
each warned once per stream with a recovery notice.
"""

from types import SimpleNamespace

import pytest
from fake_interface import VECTOR, FakeVector

from rosetta.contract.schema import Align, Channel, Source
from rosetta.contract.specs import ObservationStreamSpec
from rosetta.frames.ingest import StreamIngest
from rosetta.frames.resample import StreamBuffer


def _obs(timeline):
    return ObservationStreamSpec(
        key="observation.state",
        names=["j1"],
        fps=30,
        source=Source(
            channel=Channel(topic="/joint_states", type=VECTOR), align=Align("hold", timeline), select=["j1"]
        ),
        is_image=False,
        image_resize=None,
        dtype="float64",
    )


def _stamp(msg, spec, receive_ns):
    """The fake interface's timelines.

    ``arrival`` is the receive time; ``stamped`` reads ``msg.stamp_ns``, 0 meaning unset.
    """
    if spec.source.align.timeline == "arrival":
        return receive_ns
    stamp = getattr(msg, "stamp_ns", 0)
    return stamp or None


def _ingest():
    warns, infos = [], []
    return StreamIngest(warn=warns.append, info=infos.append, stamp=_stamp), warns, infos


def _vector(stamp_ns=0, name="j1"):
    msg = FakeVector({name: 1.0})
    return SimpleNamespace(fields=msg.fields, stamp_ns=stamp_ns)


def test_a_message_without_its_timeline_is_dropped_and_warned_about_once(fake_interface):
    spec = _obs("stamped")
    buffer = StreamBuffer.from_spec(spec)
    ingest, warns, _ = _ingest()
    ingest.ingest(_vector(), spec, buffer, index=0, receive_ns=5_000)
    ingest.ingest(_vector(), spec, buffer, index=0, receive_ns=6_000)
    assert buffer.last_ts is None
    assert len(warns) == 1 and "stamped" in warns[0]


def test_a_stamped_message_recovers_the_stream_on_its_own_timeline(fake_interface):
    spec = _obs("stamped")
    buffer = StreamBuffer.from_spec(spec)
    ingest, _, infos = _ingest()
    ingest.ingest(_vector(), spec, buffer, index=0, receive_ns=5_000)
    ingest.ingest(_vector(stamp_ns=3_000), spec, buffer, index=0, receive_ns=7_000)
    assert buffer.last_ts == 3_000
    assert len(infos) == 1 and "recovered" in infos[0]


def test_a_message_that_fails_to_decode_is_dropped_and_warned_about_once(fake_interface):
    spec = _obs("arrival")
    buffer = StreamBuffer.from_spec(spec)
    ingest, warns, infos = _ingest()
    ingest.ingest(_vector(name="other"), spec, buffer, index=0, receive_ns=1_000)
    ingest.ingest(_vector(name="other"), spec, buffer, index=0, receive_ns=2_000)
    assert buffer.last_ts is None
    assert len(warns) == 1 and "Decode failed" in warns[0]
    ingest.ingest(_vector(), spec, buffer, index=0, receive_ns=3_000)
    assert buffer.last_ts == 3_000
    assert len(infos) == 1 and "recovered" in infos[0]


def test_decode_alone_returns_the_value_or_none(fake_interface):
    spec = _obs("arrival")
    ingest, warns, _ = _ingest()
    assert ingest.decode(_vector(), spec, 0).tolist() == [1.0]
    assert ingest.decode(_vector(name="other"), spec, 0) is None
    assert len(warns) == 1


@pytest.mark.parametrize("index", [0, 1])
def test_warn_once_state_is_per_stream_index_and_reset_rearms_it(fake_interface, index):
    spec = _obs("arrival")
    buffers = [StreamBuffer.from_spec(spec), StreamBuffer.from_spec(spec)]
    ingest, warns, _ = _ingest()
    ingest.ingest(_vector(name="other"), spec, buffers[index], index=index, receive_ns=1_000)
    ingest.ingest(_vector(), spec, buffers[1 - index], index=1 - index, receive_ns=1_000)
    assert len(warns) == 1
    ingest.reset()
    ingest.ingest(_vector(name="other"), spec, buffers[index], index=index, receive_ns=2_000)
    assert len(warns) == 2


def test_a_source_that_only_decodes_needs_no_timestamp_extractor(fake_interface):
    # A catalog reader has each message's receive time already and calls decode alone.
    spec = _obs("arrival")
    ingest = StreamIngest(warn=pytest.fail, info=pytest.fail)
    assert ingest.decode(_vector(), spec, 0).tolist() == [1.0]
    with pytest.raises(RuntimeError, match="timestamp extractor"):
        ingest.ingest(_vector(), spec, StreamBuffer.from_spec(spec), index=0, receive_ns=5)
