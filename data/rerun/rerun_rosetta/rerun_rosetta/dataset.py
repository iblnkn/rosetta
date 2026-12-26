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

"""Contract-shaped torch datasets over a Rerun catalog.

``ContractFrames`` is the lazy sibling of ``iter_bag_frames``: same contract,
same ``FrameLayout.assemble`` output, but frames materialize from catalog
queries instead of a sequential bag read.

Sampling, windowing, shuffling and worker/rank sharding are the dataloader's.
A ``Manifest`` built with the observation fields as ``required_fields`` drops
every tick before all observation streams have a sample, which is the porter's
warmup gate. Where each stream sits in a recording comes from the contract's
robot interface's :class:`~.layout.RecordingLayout`.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator, Sequence
from multiprocessing.sharedctypes import RawValue
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch.utils.data
from rerun.catalog import CatalogClient
from rerun.experimental.dataloader import (
    BlockShuffle,
    DataSource,
    Manifest,
    RerunIterableDataset,
    RerunMapDataset,
    SampleShuffle,
    ShuffleStrategy,
)

from rosetta.frames.layout import FrameLayout

from .layout import load_layout
from .query import POSITION_FIELD, CompiledQuery, compile_contract, field_key, sampling_step_ns

__all__ = ["ContractFrames", "contract_dataset"]

if TYPE_CHECKING:
    from rerun.catalog import DatasetEntry

    from rosetta.contract.schema import Contract

    from .layout import RecordingLayout


def contract_dataset(
    catalog_url: str, dataset_name: str, contract: Contract | str | Path, **kwargs: Any
) -> ContractFrames:
    """Open ``dataset_name`` on ``catalog_url`` as contract-shaped frames. Same arguments as :class:`ContractFrames`."""
    return ContractFrames(catalog_url, dataset_name, contract, **kwargs)


class NoSamplesError(RuntimeError):
    """No tick has data for every observation stream, so there is nothing to sample."""


class ContractFrames(torch.utils.data.IterableDataset):
    """Iterable dataset yielding porter-identical frame dicts.

    Each sample is ``{contract_key: np.ndarray | str}``, what ``iter_bag_frames``
    yields per tick, minus the episode markers and ``task`` string. A key in
    ``windows`` holds a ``[window_len, ...]`` stack, one frame value per offset.

    ``contract`` is a loaded ``Contract`` or a path to its YAML. ``token``
    authenticates against a hub; a local ``rerun server`` needs none. DataLoader
    workers reconnect with the same URL, name and token.

    ``shuffle_strategy`` is Rerun's: ``SampleShuffle()`` (the default) puts every
    sample at an independent random position. ``BlockShuffle(buffer_size=...)``
    fetches contiguous blocks and mixes decoded samples through a buffer before
    emitting them. It fetches faster, but every DataLoader worker holds
    ``buffer_size`` decoded samples, and batches stay correlated by about
    ``fetch_block_size / buffer_size``. ``BlockShuffle`` without a buffer emits
    runs of consecutive ticks and is rejected. ``NoShuffle()`` gives natural
    order, segment by segment along the timeline.

    Each epoch replays the manifest in a new order: call :meth:`set_epoch` before
    iterating a ``DataLoader`` for that epoch. Workers read the epoch when an
    epoch starts, so ``persistent_workers=True`` works. The manifest is frozen
    for ``num_workers``, so iterate only through a ``DataLoader`` with that many
    workers (``0``: iterate it directly), and with
    ``multiprocessing_context="spawn"`` when there are any. ``layout`` defaults
    to the one registered for the contract's robot interface.

    With ``positions``, each sample also carries ``"position"``:
    ``(segment_id, index_ns)``, the sample's segment and its tick on the index
    timeline.

    Building the manifest scans the whole dataset. With ``manifest`` set to a
    path, the first run writes the manifest there and later runs load it
    instead. A saved manifest that doesn't match this dataset, its segments,
    the contract, ``windows`` or ``num_workers`` raises, so registering new
    recordings or changing ``segments`` means deleting it to rebuild.
    """

    def __init__(
        self,
        catalog_url: str,
        dataset_name: str,
        contract: Contract | str | Path,
        *,
        token: str | None = None,
        segments: list[str] | None = None,
        windows: dict[str, tuple[int, int]] | None = None,
        shuffle_strategy: ShuffleStrategy | None = None,
        seed: int = 0,
        num_workers: int = 0,
        layout: RecordingLayout | None = None,
        manifest: str | Path | None = None,
        positions: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(contract, (str, Path)):
            from rosetta.contract.schema import load_contract

            contract = load_contract(contract)
        self._shuffle_strategy = _training_safe(shuffle_strategy)
        layout = layout or load_layout(contract.robot_interface)
        dataset_entry = CatalogClient(catalog_url, token=token).get_dataset(dataset_name)
        self._connection = (catalog_url, dataset_name, token, segments)
        self._query = compile_contract(
            contract, dataset_entry.schema().column_names(), layout, windows=windows, positions=positions
        )
        self._layout = FrameLayout(self._query.specs)
        self._source = DataSource(dataset_entry, segments)
        segment_ids = _segment_ids(dataset_entry, segments)
        num_workers_per_rank = max(1, num_workers)
        # A parquet-backed manifest pickles as its path, so DataLoader workers
        # don't each receive every row (which also starts them one at a time).
        self._manifest_dir = None
        if manifest is None and num_workers:
            self._manifest_dir = tempfile.TemporaryDirectory(prefix="rerun_rosetta_")
            manifest = Path(self._manifest_dir.name) / "manifest.parquet"
        if manifest is not None and Path(manifest).exists():
            self._manifest = Manifest.from_parquet(manifest)
            _check_manifest(self._manifest, dataset_entry, self._query, num_workers_per_rank, manifest, segment_ids)
        else:
            self._manifest = Manifest.generate(
                self._source,
                self._query.index,
                {**self._query.fields, **self._query.gates},
                timeline_sampling=self._query.sampling,
                num_workers_per_rank=num_workers_per_rank,
                required_fields=list(self._query.required),
            )
            if manifest is not None:
                self._manifest.write_parquet(manifest)
                _record_segments(manifest, segment_ids)
                self._manifest = Manifest.from_parquet(manifest)
        if not self._manifest.num_rows:
            raise NoSamplesError("No sample has data for every observation stream; nothing to train on.")
        self._seed = seed
        # Shared memory, inherited by DataLoader workers when they spawn, so
        # persistent workers see every set_epoch.
        self._epoch = RawValue("q", 0)

        self._assembly = self._assembly_of(tuple(self._layout.keys))
        # read() projections, by the keys read: Rerun's map dataset over just their fields, and their assembly.
        self._projections: dict[tuple[str, ...], tuple[RerunMapDataset, Any]] = {}

    def _assembly_of(self, keys: tuple[str, ...]):
        """How to assemble ``keys``: their windowed layouts, the flat layout of the rest, and the keys."""
        # A windowed key stacks one assembled value per offset. Assembling it
        # through a layout of just its specs keeps zero-fill and concatenation
        # FrameLayout's, without assembling the whole frame per offset.
        windowed = {
            key: [(field_key(i), spec) for i, spec in enumerate(self._query.specs) if spec.key == key]
            for key in self._query.windows
            if key in keys
        }
        windowed = {
            key: (FrameLayout([spec for _, spec in group]), [fk for fk, _ in group]) for key, group in windowed.items()
        }
        # The other keys assemble once through a layout without the windowed
        # specs, so a windowed key is never zero-filled just to be replaced.
        flat = [
            (field_key(i), spec)
            for i, spec in enumerate(self._query.specs)
            if spec.key in keys and spec.key not in windowed
        ]
        flat = (FrameLayout([spec for _, spec in flat]), [fk for fk, _ in flat]) if flat else None
        return flat, windowed, keys

    @property
    def features(self) -> dict[str, Any]:
        """LeRobot feature schema for the assembled frame keys (unwindowed shapes)."""
        return self._layout.features()

    @property
    def index_name(self) -> str:
        """The Rerun timeline samples are taken on."""
        return self._query.index

    def reseed(self, seed: int) -> None:
        """Shuffle with ``seed`` from the next iteration on."""
        self._seed = seed

    def set_epoch(self, epoch: int) -> None:
        """Replay the manifest in epoch ``epoch``'s order from the next iteration on."""
        self._epoch.value = epoch

    def __len__(self) -> int:
        return self._manifest.num_rows

    def positions(self) -> list[tuple[str, int]]:
        """Each manifest row's ``(segment_id, anchor)``: its segment and its tick on the index timeline."""
        table = self._manifest.to_arrow()
        return list(zip(table.column("segment_id").to_pylist(), table.column("anchor").to_pylist(), strict=True))

    def read(self, rows: Sequence[int], *, keys: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """The samples at manifest ``rows``, in that order, fetched in one catalog query.

        Rerun's map-style dataset over this manifest's samples, so a sampler
        that isn't Rerun's picks them. The shuffle strategy and epoch don't
        apply. ``keys`` restricts each sample to those contract keys, and
        only their fields are fetched.

        Raises:
            ValueError: A key in ``keys`` the contract doesn't give.

        """
        if keys is None:
            wanted = tuple(self._layout.keys)
        else:
            unknown = sorted(set(keys) - set(self._layout.keys))
            if unknown:
                raise ValueError(f"The contract gives no {unknown}; it gives {list(self._layout.keys)}")
            wanted = tuple(key for key in self._layout.keys if key in set(keys))
        if wanted not in self._projections:
            fields = {
                name: field
                for name, field in self._query.fields.items()
                if name == POSITION_FIELD or self._query.specs[int(name[1:])].key in wanted
            }
            source = RerunMapDataset.from_manifest(self._manifest, self._live_source(), fields)
            self._projections[wanted] = (source, self._assembly_of(wanted))
        source, assembly = self._projections[wanted]
        return [self._assemble(sample, assembly) for sample in source.__getitems__([int(r) for r in rows])]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        manifest = self._manifest.shuffle(self._shuffle_strategy, seed=self._seed + self._epoch.value)
        for sample in RerunIterableDataset.from_manifest(manifest, self._live_source(), self._query.fields):
            yield self._assemble(sample, self._assembly)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_source"] = None
        state["_projections"] = {}
        state["_manifest_dir"] = None  # only the parent removes the temporary manifest
        return state

    def _live_source(self) -> DataSource:
        if self._source is None:  # a DataLoader worker: the live entry doesn't pickle
            catalog_url, dataset_name, token, segments = self._connection
            self._source = DataSource(CatalogClient(catalog_url, token=token).get_dataset(dataset_name), segments)
        return self._source

    def _assemble(self, sample: dict[str, Any], assembly) -> dict[str, Any]:
        flat, windowed, wanted = assembly
        frame: dict[str, Any] = {}
        if flat is not None:
            layout, keys = flat
            frame.update(layout.assemble([sample.get(k) for k in keys]))
        for key, (layout, keys) in windowed.items():
            start, end = self._query.windows[key]
            per_offset = []
            for offset in range(end - start + 1):
                values = [None if sample.get(k) is None else sample[k][offset] for k in keys]
                per_offset.append(layout.assemble(values)[key])
            frame[key] = np.stack(per_offset)
        frame = {key: frame[key] for key in wanted}
        if POSITION_FIELD in sample:
            frame[POSITION_FIELD] = sample[POSITION_FIELD]
        return frame


# Rerun's manifest header doesn't name the segments it was built from (a
# segment with no samplable tick leaves no rows), so rerun_rosetta adds them.
_SEGMENTS_KEY = b"rerun_rosetta.segments"


def _segment_ids(entry: DatasetEntry, segments: list[str] | None) -> list[str]:
    """The dataset's segments, or ``segments`` when given, sorted."""
    if segments is not None:
        return sorted(segments)
    return sorted(entry.segment_table().to_arrow_table().column("rerun_segment_id").to_pylist())


def _record_segments(path: str | Path, segment_ids: list[str]) -> None:
    """Add the segment ids to the manifest's parquet schema metadata, keeping Rerun's header."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    metadata = {**(table.schema.metadata or {}), _SEGMENTS_KEY: json.dumps(segment_ids).encode()}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")


def _saved_segments(path: str | Path) -> list[str] | None:
    """The segment ids a saved manifest was built from, or None if it predates recording them."""
    import pyarrow.parquet as pq

    saved = (pq.read_schema(path).metadata or {}).get(_SEGMENTS_KEY)
    return None if saved is None else json.loads(saved)


def _segment_change(saved: list[str] | None, current: list[str]) -> str | None:
    """How the segments changed since the manifest was built, or None if they didn't."""
    if saved is None:
        return "segment list (it was saved before manifests recorded one)"
    added, removed = sorted(set(current) - set(saved)), sorted(set(saved) - set(current))
    if not added and not removed:
        return None
    parts = [f"{len(added)} added: {added}" if added else "", f"{len(removed)} removed: {removed}" if removed else ""]
    return f"segment list ({', '.join(p for p in parts if p)})"


def _check_manifest(
    manifest: Manifest,
    entry: DatasetEntry,
    query: CompiledQuery,
    num_workers_per_rank: int,
    path: str | Path,
    segment_ids: list[str],
) -> None:
    """Raise unless ``manifest`` is the one ``Manifest.generate`` would build for ``query`` and ``segment_ids``."""
    meta = manifest.metadata
    expected = {
        "dataset": (meta.dataset_id, str(entry.id)),
        "timeline": (meta.index_name, query.index),
        "fps": (meta.ns_per_sample, sampling_step_ns(query.sampling.rate_hz)),
        "streams and windows": (meta.recipe, {k: f.to_recipe() for k, f in {**query.fields, **query.gates}.items()}),
        "required streams": (meta.required_fields, sorted(query.required)),
        "num_workers": (meta.num_workers_per_rank, num_workers_per_rank),
    }
    differ = [name for name, (saved, now) in expected.items() if saved != now]
    segments_changed = _segment_change(_saved_segments(path), segment_ids)
    if segments_changed:
        differ.append(segments_changed)
    if differ:
        raise ValueError(
            f"Manifest {path} was built for a different {', '.join(differ)}. "
            f"Delete it to rebuild, or pass another path."
        )


def _training_safe(strategy: ShuffleStrategy | None) -> ShuffleStrategy:
    """``strategy``, defaulting to ``SampleShuffle``. Rejects ``BlockShuffle`` without an emission buffer."""
    if strategy is None:
        return SampleShuffle()
    if isinstance(strategy, BlockShuffle) and strategy.buffer_size is None:
        raise ValueError(
            "BlockShuffle without buffer_size emits runs of consecutive ticks, so every batch comes from one "
            "stretch of one episode. Pass BlockShuffle(buffer_size=N), with N a few times "
            "fetch_block_size x batch_size (each DataLoader worker holds N decoded samples), or use SampleShuffle()."
        )
    return strategy
