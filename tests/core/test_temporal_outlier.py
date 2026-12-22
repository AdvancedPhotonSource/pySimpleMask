# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the temporal dispersion outlier test."""

import numpy as np
import pytest

from pysimplemask.core.temporal_outlier import temporal_dispersion_outliers

K, H, W = 16, 120, 160
FRAMES = np.full(K, 500)

BURST = (20, 30)      # all its photons in one block
FLICKER = (60, 90)    # alternates between two levels
STUCK = (40, 40)      # the same count in every block
BAD = [BURST, STUCK, FLICKER]


def _scene():
    """Ring labels and the photons per block of a SAXS-like pattern."""
    yy, xx = np.indices((H, W))
    radius = np.hypot(yy - H / 2, xx - W / 2)
    labels = (radius // 8).astype(np.int64) + 1
    rate = 3000.0 / (1.0 + (radius / 20.0) ** 2) + 20.0
    return labels, rate


def _inject(blocks):
    blocks = blocks.copy()
    blocks[:, BURST[0], BURST[1]] = 0
    blocks[5, BURST[0], BURST[1]] = 4000
    blocks[:, FLICKER[0], FLICKER[1]] *= np.where(np.arange(K) % 2, 1.6, 0.4)
    blocks[:, STUCK[0], STUCK[1]] = np.round(blocks[:, STUCK[0], STUCK[1]].mean())
    return blocks


def _bad(result):
    return sorted(zip(*result.bad_pixels.tolist()))


def test_poisson_noise_alone_has_no_outliers():
    labels, rate = _scene()
    blocks = np.random.default_rng(0).poisson(rate, (K, H, W)).astype(np.float32)
    result = temporal_dispersion_outliers(blocks, FRAMES, labels)
    assert result.bad_pixels.shape == (2, 0)
    tested = np.isfinite(result.zscore)
    assert tested.all()
    assert result.zscore[tested].std() == pytest.approx(1.0, abs=0.05)
    assert result.dispersion[tested].mean() == pytest.approx(1.0, abs=0.02)


def test_burst_flicker_and_stuck_pixels_are_flagged():
    labels, rate = _scene()
    blocks = np.random.default_rng(1).poisson(rate, (K, H, W)).astype(np.float32)
    result = temporal_dispersion_outliers(_inject(blocks), FRAMES, labels)
    assert _bad(result) == BAD
    assert result.zscore[BURST] > 5 and result.zscore[FLICKER] > 5
    assert result.zscore[STUCK] < -5        # under-dispersed


def test_intensity_drift_shared_by_the_group_is_not_an_outlier():
    labels, rate = _scene()
    # the pattern fades by a factor of 3, faster at high q
    radius = np.hypot(*np.indices((H, W)) - np.array([H / 2, W / 2])[:, None, None])
    drift = np.linspace(1.5, 0.5, K)[:, None, None] ** (1 + radius / 100)
    blocks = np.random.default_rng(2).poisson(rate * drift).astype(np.float32)
    assert _bad(temporal_dispersion_outliers(blocks, FRAMES, labels)) == []
    assert _bad(temporal_dispersion_outliers(_inject(blocks), FRAMES, labels)) == BAD


def test_speckle_dynamics_do_not_flag_the_whole_detector():
    labels, rate = _scene()
    rng = np.random.default_rng(3)
    # every pixel fluctuates from block to block (20 speckle modes a block)
    blocks = rng.poisson(rng.gamma(20, rate / 20, (K, H, W))).astype(np.float32)
    result = temporal_dispersion_outliers(blocks, FRAMES, labels)
    assert np.nanmedian(result.dispersion) > 2      # far from Poisson
    assert result.bad_pixels.shape[1] <= 2
    assert set(BAD) <= set(_bad(temporal_dispersion_outliers(_inject(blocks), FRAMES, labels)))


def test_beam_off_for_half_of_the_scan():
    labels, rate = _scene()
    on = (np.arange(K) < K // 2)[:, None, None]
    blocks = np.random.default_rng(4).poisson(rate * on).astype(np.float32)
    assert _bad(temporal_dispersion_outliers(blocks, FRAMES, labels)) == []
    blocks[12, 70, 70] = 300        # counts while its ring is dark
    blocks[13, 80, 80] = 1e7        # and a burst that only this pixel saw
    result = temporal_dispersion_outliers(blocks, FRAMES, labels)
    assert _bad(result) == [(70, 70), (80, 80)]
    # nothing else of its ring counted in that block: not a matter of degree
    assert np.isposinf(result.zscore[80, 80])


def test_a_huge_burst_does_not_distort_the_expectation_of_its_group():
    labels, rate = _scene()
    blocks = np.random.default_rng(5).poisson(rate, (K, H, W)).astype(np.float32)
    blocks[3, 60, 100] = 1e9        # more than the rest of its ring together
    assert _bad(temporal_dispersion_outliers(blocks, FRAMES, labels)) == [(60, 100)]


def test_dim_pixels_are_not_tested():
    labels, _ = _scene()
    rate = np.full((H, W), 2.0)
    rate[:, : W // 2] = 100.0
    blocks = np.random.default_rng(6).poisson(rate, (K, H, W)).astype(np.float32)
    blocks[:, 10, 150] = 0
    blocks[2, 10, 150] = 60         # a burst too small to be tested
    result = temporal_dispersion_outliers(blocks, FRAMES, None, min_block_counts=10)
    tested = np.isfinite(result.zscore)
    assert tested[:, : W // 2].all() and not tested[:, W // 2 :].any()
    assert _bad(result) == []


def test_masked_pixels_and_label_zero_are_ignored():
    labels, rate = _scene()
    blocks = _inject(
        np.random.default_rng(7).poisson(rate, (K, H, W)).astype(np.float32)
    )
    mask = np.ones((H, W), dtype=bool)
    mask[BURST] = False
    labels[FLICKER] = 0
    result = temporal_dispersion_outliers(blocks, FRAMES, labels, mask=mask)
    assert _bad(result) == [STUCK]
    assert np.isnan(result.zscore[BURST]) and np.isnan(result.zscore[FLICKER])


def test_small_groups_are_tested_together():
    rate = np.full((H, W), 200.0)
    blocks = np.random.default_rng(8).poisson(rate, (K, H, W)).astype(np.float32)
    blocks[:, 3, 3] *= np.where(np.arange(K) % 2, 1.8, 0.2)
    # 4x4 boxes of 16 pixels: none reaches min_group_size on its own
    labels = (np.arange(H)[:, None] // 4) * (W // 4) + np.arange(W)[None, :] // 4 + 1
    result = temporal_dispersion_outliers(blocks, FRAMES, labels, min_group_size=50)
    assert _bad(result) == [(3, 3)]
    assert result.group_labels.size == 0     # no group stood on its own


def test_group_stats_describe_each_tested_group():
    labels, rate = _scene()
    blocks = np.random.default_rng(9).poisson(rate, (K, H, W)).astype(np.float32)
    result = temporal_dispersion_outliers(_inject(blocks), FRAMES, labels, cutoff=5.0)
    assert result.group_stats.shape == (3, result.group_labels.size)
    reference, threshold, maximum = result.group_stats
    assert np.allclose(reference, 1.0, atol=0.25)
    assert np.all(threshold > reference)
    # only the rings of the burst and the flicker reach above their threshold
    above = set(result.group_labels[maximum > threshold].tolist())
    assert above == {int(labels[BURST]), int(labels[FLICKER])}


def test_unequal_blocks_follow_their_frame_counts():
    rate = np.full((H, W), 0.5)     # photons per frame
    frames = np.array([100, 200, 400, 800, 100, 300])
    blocks = np.random.default_rng(10).poisson(
        rate * frames[:, None, None]
    ).astype(np.float32)
    result = temporal_dispersion_outliers(blocks, frames)
    assert _bad(result) == []
    assert np.nanmean(result.dispersion) == pytest.approx(1.0, abs=0.03)


def test_reserved_values_are_not_counts():
    rate = np.full((H, W), 100.0)
    blocks = np.random.default_rng(11).poisson(rate, (K, H, W)).astype(np.float32)
    blocks[:, 5, 5] = -500.0        # a gap pixel read as -1 in every frame
    blocks[0, 6, 6] = np.nan
    result = temporal_dispersion_outliers(blocks, FRAMES)
    assert _bad(result) == []
    assert np.isnan(result.zscore[5, 5]) and np.isnan(result.zscore[6, 6])


@pytest.mark.parametrize(
    "blocks, frames",
    [
        (np.ones((1, 4, 4)), [10]),             # one block
        (np.ones((4, 4)), [10, 10, 10, 10]),    # not a stack
        (np.ones((3, 4, 4)), [10, 10]),         # frame counts do not match
        (np.ones((3, 4, 4)), [10, 0, 10]),      # an empty block
    ],
)
def test_bad_arguments_are_rejected(blocks, frames):
    with pytest.raises(ValueError):
        temporal_dispersion_outliers(blocks, frames)


def test_labels_of_the_wrong_shape_are_rejected():
    with pytest.raises(ValueError, match="labels shape"):
        temporal_dispersion_outliers(np.ones((3, 4, 4)), [1, 1, 1], np.ones((4, 5)))
