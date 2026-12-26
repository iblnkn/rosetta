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

"""Compile a rosetta contract into a Rerun dataloader query.

The porter and the live bridge project the contract into eager frame
producers. This projects the same specs into dataloader ``Field``s on a
fixed-rate grid that the catalog server evaluates lazily.

Where each stream's messages sit in a recording comes from the robot
interface's :class:`~.layout.RecordingLayout`; this module knows none.

Limits are enforced at compile time rather than approximated: only ``hold``
alignment (the server's latest-at fill is hold; ``asof``/``drop`` have no
server-side equivalent), and only the recording's receive timeline. The porter
anchors its tick grid at the bag's first receive time whatever timeline a
stream aligns on, while the dataloader anchors the grid on the index timeline
itself, so a query indexed on any other timeline would sample different ticks
than the porter.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rerun.experimental.dataloader import Field, FixedRateSampling

from rosetta.contract.schema import ResamplePolicy
from rosetta.frames.recording import EpisodePlan

from .decoders import ContractDecoder, PositionDecoder

__all__ = ["CompiledQuery", "compile_contract"]

if TYPE_CHECKING:
    from rosetta.contract.schema import Contract
    from rosetta.contract.specs import StreamSpec

    from .layout import RecordingLayout


@dataclass(frozen=True)
class CompiledQuery:
    """A contract projected onto the dataloader's query surface.

    ``fields`` are keyed by spec position (``f0``, ``f1``, ...) because contract
    keys are not unique across specs (several topics may feed one key). A spec
    whose topic was not recorded has no field and zero-fills. ``gates`` decide
    which ticks start a sample and are never read into one.
    """

    specs: tuple[StreamSpec, ...]
    index: str
    sampling: FixedRateSampling
    fields: dict[str, Field]
    gates: dict[str, Field]
    required: tuple[str, ...]  # the fields or gates a sample needs data for (core's warmup gate)
    windows: dict[str, tuple[int, int]]  # contract key -> inclusive (start, end) grid offsets


POSITION_FIELD = "position"
"""The field holding each sample's ``(segment_id, index_ns)``, when asked for."""


def field_key(position: int) -> str:
    return f"f{position}"


def sampling_step_ns(fps: float) -> int:
    """The step of Rerun's ``FixedRateSampling`` at ``fps``, in whole nanoseconds.

    Every tick this package numbers sits on it. It is Rerun's grid, not core's
    (:func:`rosetta.frames.resample.step_ns`, the porter's): the two steps
    differ by a nanosecond where ``1e9 / fps`` isn't whole, at 15 or 60 fps.
    """
    return round(1e9 / fps)


def compile_contract(
    contract: Contract,
    columns: Collection[str],
    layout: RecordingLayout,
    *,
    windows: dict[str, tuple[int, int]] | None = None,
    positions: bool = False,
) -> CompiledQuery:
    """Project ``contract`` onto a dataset whose schema has ``columns``. Raises on unsupported contracts.

    ``layout`` is the contract's robot interface's recording layout (see
    :func:`~.layout.load_layout`).

    ``windows`` maps contract keys to inclusive ``(start, end)`` offsets in grid
    steps, e.g. ``{"action": (0, 49)}`` for a 50-step action chunk. A windowed
    key's frame value stacks one value per offset. Offsets count frames, and an
    action is sampled a tick after its frame, as the porter samples it
    (:meth:`rosetta.frames.recording.EpisodePlan.ticks_after`). Every frame a
    window reaches is one the porter would write: an episode's last tick starts
    no sample, and one that looks back starts far enough past warmup. So
    nothing is ever padded.

    With ``positions``, a field named :data:`POSITION_FIELD` reports each
    sample's ``(segment_id, index_ns)``.

    Each stream reads the column the layout names. A topic the episode plan
    refuses to go without (an observation) raises, since its frames would be
    all zeros; any other missing topic warns and zero-fills. The rule is
    :meth:`rosetta.frames.recording.EpisodePlan.absent`, the porter's too.
    """
    windows = dict(windows or {})
    plan = EpisodePlan.from_contract(contract)
    specs = plan.policy_specs
    if not specs:
        raise ValueError("Contract has no policy streams to compile")

    unknown = sorted(set(windows) - {s.key for s in specs})
    if unknown:
        raise ValueError(f"windows refer to keys not in the contract's policy streams: {unknown}")
    for key, (start, end) in windows.items():
        if start > end:
            raise ValueError(f"windows[{key!r}]: start {start} > end {end}")

    unsupported = sorted(
        f"{s.key} ({s.source.align.strategy})" for s in specs if s.source.align.strategy != ResamplePolicy.HOLD
    )
    if unsupported:
        raise ValueError(
            f"Rerun-backed training supports only 'hold' alignment; streams using asof/drop: {unsupported}. "
            f"Change the contract or use the offline porter for this dataset."
        )

    receive = layout.receive_timeline
    not_receive = sorted(f"{s.key} ({s.source.align.timeline})" for s in specs if s.source.align.timeline != receive)
    if not_receive:
        raise ValueError(
            f"Rerun-backed training supports only '{receive}' alignment; streams aligned otherwise: {not_receive}. "
            f"Change the contract or use the offline porter for this dataset."
        )

    columns = set(columns)
    step_ns = sampling_step_ns(contract.fps)
    fields: dict[str, Field] = {}
    required: list[str] = []
    missing: list[str] = []
    for position, spec in enumerate(specs):
        channel = spec.source.channel
        path = layout.column(channel, columns)
        if path is None:
            if plan.absent(spec.key) == "refuse":
                missing.append(f"{spec.key} ({channel.topic} as {channel.type})")
            else:
                logging.warning("Topic %s not in dataset, %s will be zero-filled", channel.topic, spec.key)
            continue

        key = field_key(position)
        window = windows.get(spec.key)
        after = plan.ticks_after(spec.key)
        first, last = window or (0, 0)
        # Offsets in seconds on Rerun's own step (sampling_step_ns), not k / fps.
        # The dataloader rounds them to nanoseconds for its trim and lookups,
        # and only whole steps keep every sample on its tick: at 15 fps, 2 / fps
        # rounds to a nanosecond short of two steps.
        steps = range(first + after, last + after + 1)
        offsets = tuple(k * step_ns / 1e9 for k in steps) if window or after else None
        # The dataloader's own seconds-to-index conversion (_window_deltas), so
        # the decoder's cache keys are the points each sample queried.
        window_ns = tuple(round(float(o) * 1e9) for o in offsets) if offsets else (0,)
        fields[key] = Field(
            path=path,
            decode=ContractDecoder(spec, layout.message, window_ns=window_ns, step_ns=step_ns, single=window is None),
            window=offsets,
        )
        if spec.key in plan.warmup_keys:
            required.append(key)

    if missing:
        raise ValueError(
            f"Observation topics missing from the recordings: {missing}. Check the contract's topic names and "
            f"types against what was recorded."
        )

    # An episode begins at the first tick every observation has a sample, so the
    # earliest frame any window reaches must have them all. An observation
    # holds, so the later frames then do too.
    gates: dict[str, Field] = {}
    earliest = min((start for start, _ in windows.values()), default=0)
    if earliest < 0:
        window = (earliest * step_ns / 1e9,)
        gates = {
            f"gate_{key}": Field(path=fields[key].path, decode=PositionDecoder(), window=window)
            for key in required or list(fields)[:1]  # with no observation stream, only the recording's start trims
        }

    if positions:
        # On a required column, so every sample has it, or on any column when
        # the contract has no observation stream. A non-image one keeps the
        # extra fetch small.
        candidates = required or list(fields)
        if not candidates:
            raise ValueError(
                "The recordings hold none of the contract's streams, so there is no column to number samples on."
            )
        by_size = sorted(candidates, key=lambda k: specs[int(k[1:])].is_image)
        fields[POSITION_FIELD] = Field(path=fields[by_size[0]].path, decode=PositionDecoder())

    return CompiledQuery(
        specs=specs,
        index=layout.index,
        # Rerun rounds the period to whole ns; see the README for the drift from the porter's grid.
        sampling=FixedRateSampling(rate_hz=float(contract.fps)),
        fields=fields,
        gates=gates,
        required=tuple(gates if gates and required else required),
        windows=windows,
    )
