# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the photon-statistics ("poisson") outlier method."""

import numpy as np
import pytest

from pysimplemask.core.outlier_removal import (
    box_label_map,
    compute_outlier_poisson,
    outlier_removal_adjacent_boxes,
    outlier_removal_with_saxs,
    poisson_count_limits,
)

NUM_FRAMES = 1000


def _flagged(counts, cutoff=5.0):
    """Indices that compute_outlier_poisson flags in the photon ``counts``."""
    values = (np.asarray(counts, dtype=np.float64) / NUM_FRAMES).astype(np.float32)
    return np.flatnonzero(compute_outlier_poisson(values, cutoff, NUM_FRAMES)[2])


@pytest.mark.parametrize("lam", [0.02, 0.5, 3, 40, 2000])
def test_poisson_noise_alone_has_no_outliers(lam):
    counts = np.random.default_rng(0).poisson(lam, 20000)
    assert _flagged(counts).size == 0


def test_hot_pixel_in_sparse_data_does_not_hide_itself():
    # most pixels count nothing: a percentile or MAD spread is zero here
    counts = np.random.default_rng(1).poisson(0.05, 20000)
    counts[7] = 100000
    counts[9] = 8
    assert _flagged(counts).tolist() == [7, 9]


def test_the_few_photons_of_sparse_data_are_not_outliers():
    counts = np.zeros(20000)
    counts[[3, 400, 5000]] = 1
    assert _flagged(counts).size == 0


def test_dead_pixel_is_an_outlier_only_where_empty_is_improbable():
    rng = np.random.default_rng(2)
    bright = rng.poisson(40, 20000)
    bright[5] = 0   # exp(-40)
    dim = rng.poisson(5, 20000)
    dim[5] = 0      # exp(-5): one pixel in 150 is empty
    assert _flagged(bright).tolist() == [5]
    assert _flagged(dim).size == 0


def test_unmasked_shadow_is_flagged_not_the_bright_majority():
    counts = np.random.default_rng(3).poisson(1000, 10000)
    counts[:2000] = 0
    assert _flagged(counts).tolist() == list(range(2000))


def test_group_lit_at_two_levels_is_not_split_into_outliers():
    # a q-ring that a shadow crosses: the dim majority is not what a good
    # pixel looks like, and the bright 40 % are not outliers
    rng = np.random.default_rng(12)
    counts = np.concatenate([rng.poisson(45, 6000), rng.poisson(900, 4000)])
    assert _flagged(counts).size == 0
    counts[3] = 200000      # far above either level
    assert _flagged(counts).tolist() == [3]


@pytest.mark.parametrize("dim_share", [0.03, 0.2, 0.8, 0.97])
def test_neither_level_of_a_shadowed_box_is_an_outlier(dim_share):
    # whichever of the two is the minority, down to a sliver of the group
    rng = np.random.default_rng(14)
    num_dim = int(4000 * dim_share)
    counts = np.concatenate([rng.poisson(6, num_dim), rng.poisson(150, 4000 - num_dim)])
    assert _flagged(counts).size == 0


def test_a_cluster_of_hot_pixels_is_not_a_second_level():
    counts = np.random.default_rng(13).poisson(100, 5000)
    counts[:50] = 5000      # 1 % of the group
    assert _flagged(counts).tolist() == list(range(50))


def test_speckle_spread_widens_the_limits():
    # intensity of 5 speckle modes: far wider than Poisson noise at this level
    rng = np.random.default_rng(4)
    counts = rng.poisson(rng.gamma(5, 5000 / 5, 20000))
    assert _flagged(counts).size == 0
    counts[11] = 5000 * 1000
    assert _flagged(counts).tolist() == [11]


def test_fully_coherent_speckle_keeps_its_empty_pixels():
    rng = np.random.default_rng(5)
    counts = rng.poisson(rng.gamma(1, 50, 20000))
    assert (counts == 0).any()
    assert _flagged(counts).size == 0


def test_cutoff_is_a_gaussian_tail():
    counts = np.random.default_rng(6).poisson(500, 200000)
    share = _flagged(counts, cutoff=3.0).size / counts.size
    # two tails of a 3-sigma cut, 0.27 %, less what discrete counts give away
    assert 0.001 < share < 0.004


def test_reference_and_threshold_are_in_the_units_of_the_values():
    counts = np.random.default_rng(7).poisson(100, 5000)
    values = counts / NUM_FRAMES
    ref, thr, _ = compute_outlier_poisson(values, 5.0, NUM_FRAMES)
    assert ref == pytest.approx(0.1, rel=0.02)
    # 5 sigma above 100 counts
    assert thr * NUM_FRAMES == pytest.approx(100 + 5 * 10, abs=8)


def test_negative_and_non_finite_values_are_left_alone():
    values = np.random.default_rng(8).poisson(100, 5000).astype(np.float64)
    values[[1, 2, 3]] = [-1, np.nan, np.inf]
    values[4] = 1e6
    _, _, outliers = compute_outlier_poisson(values, 5.0, 1)
    assert np.flatnonzero(outliers).tolist() == [4]


def test_too_few_pixels_are_not_tested():
    values = np.array([1.0, 1.0, 1.0, 1e6])
    ref, thr, outliers = compute_outlier_poisson(values, 5.0, 1)
    assert not outliers.any()
    assert ref == thr == pytest.approx(values.mean())


def test_all_empty_group_has_no_outliers():
    lam, c_lo, c_hi, keep = poisson_count_limits(np.zeros(100), 5.0)
    assert (lam, c_lo, c_hi) == (0.0, 0.0, 0.0)
    assert keep.all()


# ── the two outlier removals with method="poisson" ───────────────────────────


def _ring_image(rng, shape=(120, 120)):
    yy, xx = np.indices(shape)
    radius = np.hypot(yy - shape[0] / 2, xx - shape[1] / 2)
    partition = (radius // 6).astype(np.int64) + 1
    # photons over all the frames
    rate = 2000.0 / (1.0 + (radius / 20.0) ** 2)
    return partition, rng.poisson(rate) / NUM_FRAMES


def test_rings_flag_hot_and_dead_pixels():
    partition, img = _ring_image(np.random.default_rng(9))
    img[60, 70] = 0.0       # dead, where the ring holds ~1600 photons a pixel
    img[20, 20] = 5.0       # hot: 5000 photons where the ring holds ~220
    qlist = np.arange(partition.max(), dtype=np.float64)
    saxs1d, bad = outlier_removal_with_saxs(
        qlist, partition, img, method="poisson", cutoff=5.0, num_frames=NUM_FRAMES
    )
    assert sorted(zip(*bad.tolist())) == [(20, 20), (60, 70)]
    assert saxs1d.shape[0] == 5
    assert np.all(saxs1d[2] >= saxs1d[1])   # threshold above reference


def test_boxes_keep_empty_pixels_as_data():
    rng = np.random.default_rng(10)
    img = rng.poisson(0.2, (64, 64)) / NUM_FRAMES   # most pixels are empty
    img[10, 10] = 30 / NUM_FRAMES
    mask = np.ones(img.shape, dtype=bool)
    saxs1d, bad = outlier_removal_adjacent_boxes(
        img, mask, box_size=32, method="poisson", cutoff=5.0, num_frames=NUM_FRAMES
    )
    assert list(zip(*bad.tolist())) == [(10, 10)]
    # the reference is the mean over all the pixels of a box, the empty included
    assert np.all(saxs1d[1] * NUM_FRAMES < 0.4)


def test_unknown_method_is_rejected():
    img = np.ones((32, 32))
    mask = np.ones(img.shape, dtype=bool)
    with pytest.raises(ValueError, match="Unknown method"):
        outlier_removal_adjacent_boxes(img, mask, box_size=16, method="nope")
    with pytest.raises(ValueError, match="Unknown method"):
        outlier_removal_with_saxs(np.zeros(1), mask.astype(int), img, method="nope")


# ── box_label_map ────────────────────────────────────────────────────────────


def test_box_label_map_numbers_complete_tiles_only():
    labels = box_label_map((40, 70), 32)
    assert labels[:32, :32].min() == labels[:32, :32].max() == 1
    assert labels[:32, 32:64].min() == labels[:32, 32:64].max() == 2
    assert not labels[32:].any() and not labels[:, 64:].any()


def test_box_label_map_covers_a_region_with_clipped_tiles():
    region = np.zeros((40, 70), dtype=bool)
    region[4:40, 10:60] = True
    labels = box_label_map(region.shape, 32, region)
    assert np.array_equal(labels > 0, region)
    assert labels.max() == 4          # 2 x 2 tiles from the corner (4, 10)
    assert labels[4, 10] == 1 and labels[39, 59] == 4
