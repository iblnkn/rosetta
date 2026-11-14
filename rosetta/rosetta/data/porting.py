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


"""Driving a :class:`~.protocols.DatasetWriter` over episodes of frames.

The writer's lifecycle, with per-episode failure isolation, belongs with the
writer protocol and not with any one source of frames: a bag porter, a
catalog reader or a test hands :func:`write_dataset` its episodes and the
same rules apply.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from rosetta.contract.schema import Contract

    from .protocols import DatasetWriter

__all__ = ["write_dataset"]


def write_dataset(
    writer: DatasetWriter,
    episodes: Iterable[tuple[str, Iterable[dict[str, Any]]]],
    *,
    contract: Contract,
    repo_id: str,
    root: Path | None = None,
    contract_path: Path | None = None,
    embed_contract: bool = True,
    writer_opts: dict[str, Any] | None = None,
) -> list[str]:
    """Drive a DatasetWriter over ``(episode_name, frames)`` pairs.

    It knows no frame source and no entry points, so it serves any porter and
    tests against a plain fake writer. Opens once, pumps each episode with
    per-episode failure isolation (a failed episode is discarded so its
    buffered frames never leak into the next one), then finalizes. If every
    episode fails, raises ``RuntimeError`` and never finalizes.

    Returns:
        The names of the episodes that failed, in order. Empty when all ported.

    """
    writer.open(
        contract=contract,
        repo_id=repo_id,
        root=root,
        contract_path=contract_path,
        embed_contract=embed_contract,
        **(writer_opts or {}),
    )

    start_time = time.time()
    episodes = list(episodes)  # (name, frames) pairs are cheap; frame iterables stay lazy
    num_episodes = len(episodes)
    successful = 0
    failed: list[tuple[str, str]] = []

    for episode_index, (name, frames) in enumerate(episodes):
        logging.info("%d / %d episodes processed", episode_index, num_episodes)
        try:
            frame_count = 0
            for frame in frames:
                writer.add_frame(frame)
                frame_count += 1
            writer.save_episode()
            successful += 1
            logging.info("  -> %d frames from %s", frame_count, name)
        except Exception as e:
            failed.append((name, str(e)))
            logging.error("  -> FAILED %s: %s", name, e)
            # Drop any frames already buffered for this episode so they
            # don't leak into the next successful one, and close the
            # abandoned frame iterator so its open bag reader is released
            # now instead of at end-of-run (episodes stays referenced).
            writer.discard_episode()
            close = getattr(frames, "close", None)  # Iterable contract: close is optional
            if close is not None:
                close()
            continue

    elapsed = time.time() - start_time
    logging.info(
        "Completed: %d/%d episodes (%d failed) in %.1fs",
        successful,
        num_episodes,
        len(failed),
        elapsed,
    )
    for name, error in failed:
        logging.warning("  - %s: %s", name, error)

    if successful == 0:
        raise RuntimeError(f"All {num_episodes} episodes failed to convert")

    writer.finalize()
    return [name for name, _ in failed]
