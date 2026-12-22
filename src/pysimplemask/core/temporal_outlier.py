# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Bad pixels found from the way a pixel's counts vary in time.

The mean image cannot tell a pixel that flickers from one that counts steadily
at the same rate, nor, when the sample is slow, a hot pixel from a bright
speckle. The frames can: a working pixel spreads its photons over the frames
as Poisson noise and the sample's own dynamics dictate, and its neighbours in
q show what that looks like.
"""

from typing import NamedTuple

import numpy as np

# Median of a chi-square variate over its degrees of freedom is close to
# (1 - 2 / (9 nu))**3 (Wilson-Hilferty), whose cube root is normal.


class TemporalOutliers(NamedTuple):
    """Result of :func:`temporal_dispersion_outliers`."""

    # (2, M) row / column indices of the flagged pixels
    bad_pixels: np.ndarray
    # (H, W) float32 z-score of each tested pixel; NaN where not tested
    zscore: np.ndarray
    # (H, W) float32 index of dispersion (1 for Poisson noise); NaN where not tested
    dispersion: np.ndarray
    # (G,) labels of the groups that were tested on their own
    group_labels: np.ndarray
    # (3, G) per group: median dispersion, dispersion at the cutoff, largest
    # finite dispersion
    group_stats: np.ndarray


def _group_slices(lab):
    """Yield ``(label, indices)`` for each run of equal values of ``lab``."""
    order = np.argsort(lab, kind="stable")
    sorted_lab = lab[order]
    starts = np.flatnonzero(np.diff(sorted_lab, prepend=sorted_lab[:1] - 1))
    stops = np.append(starts[1:], sorted_lab.size)
    for start, stop in zip(starts, stops):
        yield int(sorted_lab[start]), order[start:stop]


def _dispersion(blocks, idx, lab, total, weights):
    """Index of dispersion of the pixels ``idx`` (flat) over the blocks.

    ``weights[label, k]`` is the share of its counts that a pixel of that
    label is expected to put in block ``k``. Returns the chi-square of each
    pixel against that expectation over its degrees of freedom (the blocks of
    non-zero weight, less one), and those degrees of freedom; a group left
    with none gets NaN.
    """
    chi2 = np.zeros(idx.size, dtype=np.float64)
    for k in range(blocks.shape[0]):
        observed = blocks[k].ravel()[idx].astype(np.float64)
        expected = total * weights[lab, k]
        empty = expected <= 0
        with np.errstate(divide="ignore", invalid="ignore"):
            term = (observed - expected) ** 2 / expected
        # counts in a block where the group has none: impossible, not undefined
        term[empty] = np.where(observed[empty] > 0, np.inf, 0.0)
        chi2 += term
    dof = (np.count_nonzero(weights > 0, axis=1) - 1)[lab].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(dof >= 1, chi2 / dof, np.nan)
    return dispersion, dof


def _zscores(dispersion, dof, total, lab, cutoff):
    """Z-score of each pixel's dispersion among the pixels of its group.

    Poisson noise alone gives a dispersion of 1. Intensity fluctuations that
    the group shares (speckle dynamics, drift the weights missed) add a term
    that grows with the pixel's counts, ``dispersion = 1 + beta * counts per
    block``, with one ``beta`` per group, fitted by a median. What is left is
    made normal by the Wilson-Hilferty cube root, then centred on the group
    median and scaled by the group MAD where that is wider than theory.

    Returns ``(z, stats)``; ``stats`` maps a label to its (median dispersion,
    dispersion at ``cutoff``, largest finite dispersion).
    """
    z = np.full(dispersion.size, np.nan)
    stats = {}
    for label, sel in _group_slices(lab):
        d, nu = dispersion[sel], dof[sel][0]
        if not nu >= 1:
            continue
        per_block = total[sel] / (nu + 1)
        beta = max(0.0, float(np.median((d - 1.0) / per_block)))
        scale = 1.0 + beta * per_block
        center, width = 1.0 - 2.0 / (9.0 * nu), np.sqrt(2.0 / (9.0 * nu))
        raw = (np.cbrt(d / scale) - center) / width
        median = float(np.median(raw))
        with np.errstate(invalid="ignore"):  # inf - inf where most are inf
            sigma = max(1.0, 1.4826 * float(np.nanmedian(np.abs(raw - median))))
            z[sel] = (raw - median) / sigma
        finite = d[np.isfinite(d)]
        at_cutoff = max(0.0, (cutoff * sigma + median) * width + center) ** 3
        stats[label] = (
            float(np.median(d)),
            at_cutoff * float(np.median(scale)),
            float(finite.max()) if finite.size else np.nan,
        )
    return z, stats


def temporal_dispersion_outliers(
    block_sums,
    block_frames,
    labels=None,
    mask=None,
    cutoff=5.0,
    min_block_counts=10.0,
    min_group_size=50,
):
    """Flag the pixels whose counts are spread over time unlike their peers'.

    The frames are summed in ``K`` consecutive blocks. For each pixel, the
    chi-square of its block sums against the share of counts that its group
    put in each block, over ``K - 1``, is an index of dispersion: 1 for a
    pixel that follows the group with Poisson noise, far above for one that
    flickers or fires in bursts, near 0 for one that is stuck on a value. The
    index is compared with those of the group (see :func:`_zscores`), so a
    sample whose intensity fluctuates does not turn every pixel into an
    outlier.

    Two passes. The first expects each block to hold counts in proportion to
    its frames, which no bad pixel can distort; the pixels it flags are left
    out of the group sums that give the second, sharper expectation, which
    follows a beam or a sample that drifts.

    A pixel is tested only if it collected ``min_block_counts`` photons per
    block on average: below that the chi-square tail is not to be trusted.
    Pixels in groups of fewer than ``min_group_size`` tested pixels are tested
    together, as one group. What is not tested is not flagged: dim regions,
    and a region where every pixel misbehaves alike, are for the spatial
    methods.

    Parameters
    ----------
    block_sums : np.ndarray, shape (K, H, W)
        Photons that each pixel collected in each block of frames.
    block_frames : sequence of K numbers
        Frames in each block.
    labels : np.ndarray of int, shape (H, W), optional
        Groups of pixels that see the same intensity and dynamics, such as
        q-rings or adjacent boxes; 0 is no group. Default: one group.
    mask : np.ndarray of bool, shape (H, W), optional
        True for the pixels to consider.
    cutoff : float
        Z-score, in either direction, from which a pixel is flagged.
    min_block_counts : float
        Mean photons per block that a pixel needs to be tested.
    min_group_size : int
        Tested pixels that a group needs to be tested on its own.

    Returns
    -------
    TemporalOutliers
    """
    blocks = np.asarray(block_sums)
    if blocks.ndim != 3 or blocks.shape[0] < 2:
        raise ValueError("block_sums must be (K, H, W) with at least 2 blocks")
    num_blocks, shape = blocks.shape[0], blocks.shape[1:]
    frames = np.asarray(block_frames, dtype=np.float64)
    if frames.shape != (num_blocks,) or np.any(frames <= 0):
        raise ValueError("block_frames must give a positive frame count per block")
    if labels is None:
        labels = np.ones(shape, dtype=np.int32)
    labels = np.asarray(labels)
    if labels.shape != shape:
        raise ValueError(f"labels shape {labels.shape} does not match {shape}")

    total = blocks.sum(axis=0, dtype=np.float64)
    # a negative or non-finite block is a reserved value, not a count
    valid = (labels > 0) & np.isfinite(total) & (blocks.min(axis=0) >= 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    tested = valid & (total >= min_block_counts * num_blocks)

    # groups too small to stand on their own are tested together
    lab_all = labels.ravel().astype(np.int64)
    pooled = int(lab_all.max(initial=0)) + 1
    group_size = np.bincount(lab_all[tested.ravel()], minlength=pooled + 1)
    lab_all = np.where(group_size[lab_all] < min_group_size, pooled, lab_all)
    if np.count_nonzero(tested.ravel() & (lab_all == pooled)) < min_group_size:
        tested &= (lab_all != pooled).reshape(shape)

    idx = np.flatnonzero(tested)
    lab = lab_all[idx]
    total_t = total.ravel()[idx]

    # pass 1: counts in proportion to the frames of each block
    weights = np.tile(frames / frames.sum(), (pooled + 1, 1))
    dispersion, dof = _dispersion(blocks, idx, lab, total_t, weights)
    z, _ = _zscores(dispersion, dof, total_t, lab, cutoff)

    # pass 2: in proportion to what the unflagged pixels of the group counted
    trusted = valid.ravel().copy()
    trusted[idx[np.abs(z) >= cutoff]] = False
    trusted_idx = np.flatnonzero(trusted)
    group_sums = np.stack(
        [
            np.bincount(
                lab_all[trusted_idx],
                weights=blocks[k].ravel()[trusted_idx],
                minlength=pooled + 1,
            )
            for k in range(num_blocks)
        ],
        axis=1,
    )
    group_total = group_sums.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(group_total > 0, group_sums / group_total, weights)
    dispersion, dof = _dispersion(blocks, idx, lab, total_t, weights)
    z, stats = _zscores(dispersion, dof, total_t, lab, cutoff)

    done = ~np.isnan(z)
    zscore = np.full(shape, np.nan, dtype=np.float32)
    zscore.ravel()[idx[done]] = z[done]
    dispersion_map = np.full(shape, np.nan, dtype=np.float32)
    dispersion_map.ravel()[idx[done]] = dispersion[done]
    with np.errstate(invalid="ignore"):
        bad_pixels = np.array(np.nonzero(np.abs(zscore) >= cutoff))

    group_labels = np.array(sorted(k for k in stats if k != pooled), dtype=np.int64)
    group_stats = np.array([stats[k] for k in group_labels], dtype=np.float64).T
    return TemporalOutliers(
        bad_pixels=bad_pixels,
        zscore=zscore,
        dispersion=dispersion_map,
        group_labels=group_labels,
        group_stats=group_stats.reshape(3, group_labels.size),
    )
