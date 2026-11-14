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

"""Stats from sufficient statistics equal stats computed on every value."""

import numpy as np
import pytest

from rosetta.data.stats import QUANTILES, histogram_stats, quantile_name, value_stats


def _numpy_stats(values):
    return {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        **{quantile_name(q): v for q, v in zip(QUANTILES, np.quantile(values, QUANTILES, axis=0), strict=True)},
    }


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("pixels_per_frame", [1, 2, 7, 480 * 480])
def test_histogram_stats_equal_stats_over_every_pixel(seed, pixels_per_frame):
    rng = np.random.default_rng(seed)
    frames = [rng.integers(0, 256, size=(pixels_per_frame, 3), dtype=np.uint8) for _ in range(3)]
    if seed % 2:  # concentrated values, so quantiles land between equal and unequal neighbours
        frames = [np.minimum(f, 40) for f in frames]
    histograms = np.zeros((3, 256), dtype=np.int64)
    for f in frames:
        for c in range(3):
            histograms[c] += np.bincount(f[:, c], minlength=256)

    got = histogram_stats(histograms, frames=len(frames))
    want = _numpy_stats(np.concatenate(frames).astype(np.float64))
    assert got["count"].tolist() == [3]
    for name, value in want.items():
        np.testing.assert_allclose(got[name], value, rtol=0, atol=1e-9, err_msg=name)


def test_value_stats_of_concatenated_episodes_equal_stats_of_all_values():
    rng = np.random.default_rng(0)
    episodes = [rng.normal(size=(n, 4)) for n in (5, 1, 17)]
    got = value_stats(np.concatenate(episodes))
    want = _numpy_stats(np.concatenate(episodes))
    assert got["count"].tolist() == [23]
    for name, value in want.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


def test_frame_stats_over_contract_frames():
    """frame_stats covers numeric and image keys and skips strings, from frame dicts."""
    from rosetta.data.stats import frame_stats

    class _Layout:
        keys = ("observation.state", "observation.images.cam", "task")

        def __getitem__(self, key):
            category = {"observation.state": "numeric", "task": "string"}.get(key, "image")
            return type("K", (), {"category": category, "depth_range": None})

    rng = np.random.default_rng(0)
    frames = [
        {
            "observation.state": rng.normal(size=3),
            "observation.images.cam": rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8),
            "task": "pick",
        }
        for _ in range(6)
    ]
    stats = frame_stats(frames, _Layout())
    assert set(stats) == {"observation.state", "observation.images.cam"}
    values = np.stack([f["observation.state"] for f in frames])
    np.testing.assert_allclose(stats["observation.state"]["mean"], values.mean(axis=0))
    pixels = np.stack([f["observation.images.cam"] for f in frames]).reshape(-1, 3)
    np.testing.assert_allclose(stats["observation.images.cam"]["mean"], pixels.mean(axis=0))
    assert stats["observation.images.cam"]["count"][0] == 6


def test_merged_episodes_match_their_union():
    """Stats merged from per-episode sufficient statistics equal stats over every frame at once."""
    from rosetta.data.stats import frame_stats, merge_stats, sufficient_statistics

    class _Layout:
        keys = ("observation.state", "observation.images.cam")

        def __getitem__(self, key):
            category = "numeric" if key == "observation.state" else "image"
            return type("K", (), {"category": category, "depth_range": None})

    rng = np.random.default_rng(1)
    episodes = [
        [
            {
                "observation.state": rng.normal(size=2),
                "observation.images.cam": rng.integers(0, 256, size=(3, 4, 3), dtype=np.uint8),
            }
            for _ in range(n)
        ]
        for n in (4, 7)
    ]
    merged = merge_stats([sufficient_statistics(e, _Layout()) for e in episodes], _Layout())
    whole = frame_stats([f for e in episodes for f in e], _Layout())
    for key, stats in whole.items():
        for name, value in stats.items():
            np.testing.assert_array_equal(merged[key][name], value, err_msg=f"{key} {name}")


def _depth_layout(lo=0.2, hi=4.0):
    from test_frame_layout import depth_spec

    from rosetta.frames.layout import FrameLayout

    return FrameLayout([depth_spec("observation.images.depth", range_=(lo, hi))])


@pytest.mark.parametrize("seed", range(3))
def test_depth_histogram_stats_match_every_pixel_to_within_one_bin(seed):
    from rosetta.data.stats import DEPTH_LEVELS, image_histogram, image_levels, sufficient_statistics

    lo, hi = 0.2, 4.0
    layout = _depth_layout(lo, hi)
    key = layout["observation.images.depth"]
    rng = np.random.default_rng(seed)
    frames = [{"observation.images.depth": rng.uniform(lo, hi, (8, 8, 1)).astype(np.float32)} for _ in range(3)]
    count, payload = sufficient_statistics(frames, layout)
    assert count == 3 and payload["observation.images.depth"].shape == (1, DEPTH_LEVELS)
    assert payload["observation.images.depth"].sum() == 3 * 64

    got = histogram_stats(payload["observation.images.depth"], count, image_levels(key))
    want = _numpy_stats(
        np.concatenate([f["observation.images.depth"].reshape(-1, 1) for f in frames]).astype(np.float64)
    )
    bin_width = (hi - lo) / DEPTH_LEVELS
    for name, value in want.items():
        np.testing.assert_allclose(got[name], value, rtol=0, atol=bin_width, err_msg=name)
    assert image_histogram(np.full((2, 2, 1), hi + 1.0, np.float32), key)[0, -1] == 4  # clipped into the last bin


def test_depth_pixels_with_no_return_are_left_out_of_the_histogram():
    # Depth decoders give NaN where the sensor saw nothing. Before, binning
    # NaN made np.bincount raise, which failed stats for the whole dataset.
    from rosetta.data.stats import image_histogram

    key = _depth_layout(0.2, 4.0)["observation.images.depth"]
    image = np.full((2, 2, 1), 1.0, np.float32)
    image[0, 0, 0] = np.nan
    assert image_histogram(image, key).sum() == 3


def test_a_depth_key_that_never_saw_a_return_fails_stats_naming_the_key():
    from rosetta.data.stats import merge_stats, sufficient_statistics

    layout = _depth_layout(0.2, 4.0)
    blind = [{"observation.images.depth": np.full((2, 2, 1), np.nan, np.float32)}]
    with pytest.raises(ValueError, match="observation.images.depth: no pixels to take stats from"):
        merge_stats([sufficient_statistics(blind, layout)], layout)
