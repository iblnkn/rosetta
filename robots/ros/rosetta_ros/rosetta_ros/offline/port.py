#!/usr/bin/env python3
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

r"""
Rosbag to dataset porter.

Reads rosbag2 recordings, decodes and resamples them through the contract using
the same ``StreamBuffer`` used live (so train and inference match), then feeds
the frame dicts to a :class:`~rosetta.data.protocols.DatasetWriter` chosen
by ``--format``.

Usage:
    # LeRobot dataset (the default format)
    python -m rosetta_ros.offline.port \
        --raw-dir ./datasets/bags --contract contract.yaml \
        --repo-id my_org/my_dataset --root ./datasets/lerobot

"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Iterator

import yaml

from rosetta.contract.schema import load_contract
from rosetta.contract.sidecar import contract_digest
from rosetta.data.porting import write_dataset
from rosetta.data.registry import available_dataset_writers, load_dataset_writer
from rosetta.frames.recording import EpisodePlan
from rosetta_ros.offline.bag_frames import find_bag_dirs, iter_bag_frames, read_bag_contract_text


def warn_if_contract_mismatch(bag_dir: Path, expected_digest: str) -> None:
    """Heads-up when ``bag_dir`` was recorded with a different contract than --contract.

    ``expected_digest`` is --contract's
    :func:`~rosetta.contract.sidecar.contract_digest`, so whitespace- or
    comment-only edits do not warn. --contract is always the source of truth
    for decoding, so a mismatch only warns, and this check is never why a bag
    fails: a bag with no embedded contract skips it, and a bag whose metadata
    can't be read skips it too, then fails when its frames are read.
    """
    try:
        bag_contract = read_bag_contract_text(bag_dir)
        same = not bag_contract or contract_digest(bag_contract) == expected_digest
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return
    if not same:
        logging.warning(
            "%s: recorded with a different contract than --contract; using --contract for decoding and embedding.",
            bag_dir.name,
        )


def _episode_frames(bag_dir: Path, plan: EpisodePlan, expected_digest: str) -> Iterator[dict[str, Any]]:
    """One bag's frames, checked against --contract when the episode starts.

    A generator, so the check and everything the bag raises run inside the
    writer's per-episode isolation: one bag's damaged metadata fails that bag.
    """
    warn_if_contract_mismatch(bag_dir, expected_digest)
    yield from iter_bag_frames(bag_dir, plan)


def port(
    raw_dir: Path,
    repo_id: str,
    contract_path: Path,
    *,
    dataset_format: str | None = None,
    root: Path | None = None,
    num_shards: int | None = None,
    shard_index: int | None = None,
    embed_contract: bool = True,
    writer_opts: dict[str, Any] | None = None,
) -> list[str]:
    """Port rosbag2 recordings to a dataset.

    The wiring shell: loads the contract, discovers bags, resolves the
    ``--format`` writer from the entry-point registry (``None``: the one
    installed writer), and delegates the actual writing to
    :func:`rosetta.data.porting.write_dataset`. ``writer_opts`` go to the writer's
    ``open`` as keyword arguments; what they mean is the writer's business.

    Returns:
        The names of the bags that failed to port. The dataset holds the rest.

    """
    contract = load_contract(contract_path)
    plan = EpisodePlan.from_contract(contract)

    bag_dirs = find_bag_dirs(raw_dir, num_shards=num_shards, shard_index=shard_index)
    if not bag_dirs:
        logging.warning("No bags to process in this shard")
        return []

    digest = contract_digest(Path(contract_path).read_text())  # load_contract read it already
    episodes = ((bag_dir.name, _episode_frames(bag_dir, plan, digest)) for bag_dir in bag_dirs)
    return write_dataset(
        load_dataset_writer(_writer_name(dataset_format)),
        episodes,
        contract=contract,
        repo_id=repo_id,
        root=root,
        contract_path=Path(contract_path),
        embed_contract=embed_contract,
        writer_opts=writer_opts,
    )


def _writer_name(dataset_format: str | None) -> str:
    """``dataset_format``, or the one installed writer when it is None."""
    if dataset_format is not None:
        return dataset_format
    writers = available_dataset_writers()
    if len(writers) == 1:
        return writers[0]
    if not writers:
        raise ValueError("No dataset writer is installed (none registered under rosetta.dataset_writers)")
    raise ValueError(f"Several dataset writers are installed, name one: {', '.join(writers)}")


def _writer_option(text: str) -> tuple[str, Any]:
    """``NAME=VALUE`` as the writer's keyword argument, the value read as YAML (true, 3, a string)."""
    name, sep, value = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name.strip(), yaml.safe_load(value)


def main():
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Port ROS2 bags to a dataset")
    writers = available_dataset_writers()
    parser.add_argument(
        "--format",
        dest="dataset_format",
        default=None,
        choices=writers or None,
        help="Dataset writer to write with, by its rosetta.dataset_writers name. Installed: "
        + (", ".join(writers) or "(none)")
        + ". Optional when one is installed.",
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of bag subdirs")
    parser.add_argument("--repo-id", type=str, default=None, help="Dataset repo ID (default: raw-dir name)")
    parser.add_argument("--contract", type=Path, required=True, help="Contract YAML path")
    parser.add_argument("--root", type=Path, default=None, help="Output parent directory")
    parser.add_argument("--num-shards", type=int, default=None, help="Total shards (parallel port)")
    parser.add_argument("--shard-index", type=int, default=None, help="This shard index")
    parser.add_argument(
        "--no-embed-contract",
        dest="embed_contract",
        action="store_false",
        default=True,
        help="Don't copy the contract into the dataset as its rosetta_contract.yaml sidecar",
    )

    parser.add_argument(
        "--writer-option",
        dest="writer_options",
        action="append",
        type=_writer_option,
        default=[],
        metavar="NAME=VALUE",
        help="An option for the writer's open(), such as push_to_hub=true; repeatable. The value reads as "
        "YAML, so true, 3 and a plain string all work. The writer's documentation lists its options.",
    )

    args = parser.parse_args()
    if not args.contract.is_file():
        parser.error(f"--contract {args.contract} is not a file")
    if not args.raw_dir.is_dir():
        parser.error(f"--raw-dir {args.raw_dir} is not a directory")
    if (args.num_shards is None) != (args.shard_index is None) or (
        args.num_shards is not None and not 0 <= args.shard_index < args.num_shards
    ):
        parser.error("--num-shards and --shard-index go together, with --shard-index from 0 to num_shards - 1")
    # resolve(): `--raw-dir .` names the directory it is, not an empty repo ID.
    repo_id = args.repo_id or args.raw_dir.resolve().name
    if not repo_id:
        parser.error(f"--raw-dir {args.raw_dir} has no name to use as the repo ID: pass --repo-id")
    try:
        dataset_format = _writer_name(args.dataset_format)
    except ValueError as e:
        parser.error(str(e))
    writer_opts: dict[str, Any] = dict(args.writer_options)

    # No try/except here: a failure (or Ctrl-C) must exit non-zero with its
    # traceback. A partial port exits non-zero too, so a script porting shards
    # in parallel can tell it from a complete one.
    failed = port(
        raw_dir=args.raw_dir,
        repo_id=repo_id,
        contract_path=args.contract,
        dataset_format=dataset_format,
        root=args.root,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        embed_contract=args.embed_contract,
        writer_opts=writer_opts,
    )
    if failed:
        names = ", ".join(failed[:5]) + (f", and {len(failed) - 5} more" if len(failed) > 5 else "")
        bags = "bag" if len(failed) == 1 else "bags"
        sys.exit(f"rosetta_port: {len(failed)} {bags} failed to port: {names}. The dataset holds the rest.")


if __name__ == "__main__":
    main()
