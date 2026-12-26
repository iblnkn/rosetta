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

"""The message-ingest policy: timeline, decode, push, shared by every frame source.

Everything between "a message arrived" and "a value sits in the stream
buffer" lives here: timeline extraction, decode, and push. The live bridge,
the bag porter and a catalog reader all call this one implementation, so
recorded and live frames agree by construction instead of by parallel copies.
The timestamp extractor is the robot interface's, injected: it knows its
messages' timelines, core does not.

Pipeline-order note: the contract reads channel, align, select, apply, where
align chooses the timeline at sample time. Select and apply are pure
per-message transforms, so they commute with align, and a frame is the same
whether they run here or after the tick's pick. They run here, on every
message, so a tick never waits for a decode and a message that fails to
decode leaves the last good one in the buffer. The cost is the decodes no tick
uses, when a stream is faster than the contract's fps.

Timeline policy: ``spec.source.align.timeline`` names the timeline the
contract chose. Contract loading already validated that the channel provides
it. A message that still arrives without it (e.g. an uninitialized header
stamp) is dropped with a once-per-stream warning plus a recovery notice. It
is never ingested on a fabricated timeline.

Decode policy (identical live and offline): a malformed message must not kill
the caller. Live, an exception would take down the whole inference node's
executor. Offline, the port must produce exactly the frames the live bridge
would have served. Drop the message with a once-per-stream warning plus a
recovery notice. The stream then behaves like a missing stream (zero-fill
plus transition logging downstream).

Stream identity is the spec's position in the resolved spec list. Specs are
unhashable and (key, topic) is not unique, since one topic may feed several
specs.
"""

from __future__ import annotations

from typing import Any, Callable

from rosetta.contract.specs import StreamSpec

from .codecs import decode_value
from .resample import StreamBuffer

__all__ = ["StreamIngest", "TimestampExtractor"]

TimestampExtractor = Callable[[Any, StreamSpec, int], "int | None"]
"""``(msg, spec, receive_ns)`` to the message's time on ``spec``'s timeline, or None when it lacks it."""


class StreamIngest:
    """Per-session ingest state: warn-once bookkeeping over stream indices.

    ``stamp`` is the interface's timestamp extractor. A source that only
    decodes (a catalog reader with the receive time already in hand) leaves
    it out and calls :meth:`decode` alone.
    """

    def __init__(
        self,
        warn: Callable[[str], None],
        info: Callable[[str], None],
        *,
        stamp: TimestampExtractor | None = None,
    ):
        self._warn = warn
        self._info = info
        self._stamp = stamp
        self._timeline_dropped: set[int] = set()
        self._decode_warned: set[int] = set()

    def reset(self) -> None:
        """Forget warn-once state (bridge configure/teardown, new episode)."""
        self._timeline_dropped.clear()
        self._decode_warned.clear()

    def ingest(
        self,
        msg: Any,
        spec: StreamSpec,
        buffer: StreamBuffer,
        index: int,
        receive_ns: int,
    ) -> None:
        """Extract the chosen timeline's timestamp, decode, and push one message.

        ``receive_ns`` is the receive time (node clock live, bag timestamp
        offline), which is the 'receive' timeline's value for this message.
        The recorder and a live node receive a message at slightly different
        times. That decides which tick first sees it, whatever the timeline. A
        'header' stream's ages and order come from the message, so those are
        the same in both.
        """
        if self._stamp is None:
            raise RuntimeError("StreamIngest.ingest needs the interface's timestamp extractor (stamp=)")
        ts_ns = self._stamp(msg, spec, receive_ns)
        if ts_ns is None:
            if index not in self._timeline_dropped:
                self._warn(
                    f"Message on '{spec.key}' ({spec.source.channel.topic}) is missing its "
                    f"'{spec.source.align.timeline}' timeline; dropping message"
                )
                self._timeline_dropped.add(index)
            return
        if index in self._timeline_dropped:
            self._info(
                f"Timeline '{spec.source.align.timeline}' recovered for '{spec.key}' ({spec.source.channel.topic})"
            )
            self._timeline_dropped.discard(index)

        value = self.decode(msg, spec, index)
        if value is not None:
            buffer.push(ts_ns, value, received_ns=receive_ns)

    def decode(self, msg: Any, spec: StreamSpec, index: int) -> Any | None:
        """Decode one message through ``spec``, or None when it fails.

        A failure is warned about once per stream, and the recovery noticed.
        """
        try:
            value = decode_value(msg, spec)
        except Exception as e:
            if index not in self._decode_warned:
                self._warn(
                    f"Decode failed for '{spec.key}' on {spec.source.channel.topic} "
                    f"({type(e).__name__}: {e}); dropping message"
                )
                self._decode_warned.add(index)
            return None
        if index in self._decode_warned:
            self._info(f"Decode recovered for '{spec.key}' ({spec.source.channel.topic})")
            self._decode_warned.discard(index)
        return value
