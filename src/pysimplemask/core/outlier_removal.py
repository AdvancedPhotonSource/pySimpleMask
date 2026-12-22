# Copyright © UChicago Argonne LLC
# See LICENSE file for details
import numpy as np


def compute_outlier_percentile(values, cutoff, percentiles, eps=1e-16):
    """
    For a given 1D array 'values', clip extremes based on the given 'percentiles',
    compute mean/std of the clipped subset, then define:
       reference = mean_clipped
       threshold = mean_clipped + cutoff * std_clipped
    Returns:
       reference_val, threshold_val, outlier_mask
    where outlier_mask is a boolean array of the same shape as 'values'.
    """
    p_lo, p_hi = np.percentile(values, percentiles)

    # Guard against degenerate p_lo == p_hi
    if p_lo >= p_hi:
        p_lo, p_hi = values.min() - eps, values.max() + eps

    clipped_vals = values[(values >= p_lo) & (values <= p_hi)]
    if clipped_vals.size == 0:
        # If everything is outside the clip range => no outliers
        # We'll treat it like a degenerate case: reference=0 => skip
        return 0.0, 0.0, np.zeros_like(values, dtype=bool)

    mean_c = np.mean(clipped_vals)
    std_c = np.std(clipped_vals)

    if std_c < eps:
        # Region is essentially constant => no outliers
        reference_val = mean_c
        threshold_val = mean_c
        outlier_mask = np.zeros_like(values, dtype=bool)
    else:
        reference_val = mean_c
        threshold_val = mean_c + cutoff * std_c
        outlier_mask = np.abs(values - mean_c) >= (cutoff * std_c)

    return reference_val, threshold_val, outlier_mask


def compute_outlier_mad(values, cutoff, eps=1e-16):
    """
    For a given 1D array 'values', compute:
       median_val = median(values)
       mad_val = median(|x - median_val|)
       reference = median_val
       threshold = median_val + cutoff * mad_val
    Returns:
       reference_val, threshold_val, outlier_mask
    where outlier_mask is a boolean array of the same shape as 'values'.
    """
    median_val = np.median(values)
    abs_dev = np.abs(values - median_val)
    mad_val = np.median(abs_dev)

    if mad_val < eps:
        # Region is essentially constant => no outliers
        reference_val = median_val
        threshold_val = median_val
        outlier_mask = np.zeros_like(values, dtype=bool)
    else:
        reference_val = median_val
        threshold_val = median_val + cutoff * mad_val
        outlier_mask = abs_dev >= (cutoff * mad_val)

    return reference_val, threshold_val, outlier_mask


# A group of fewer pixels than this says too little about its own photon
# statistics for the "poisson" method to test it.
_MIN_POISSON_PIXELS = 16
# Above this many speckle modes the excess over Poisson noise is not worth a
# negative-binomial model (and its parameters lose precision).
_MAX_SPECKLE_MODES = 1e7
# A group may hold this share of outliers that counted photons, and at least
# this many, before it is taken for two populations instead (see
# poisson_count_limits). Empty pixels are not held against it: a block of
# them is a gap, a shadow or dead pixels, not a second level of intensity.
_MAX_OUTLIER_FRACTION = 0.02
_MIN_ALLOWED_OUTLIERS = 4


def _count_limits(lam, var, alpha):
    """Lowest and highest count that photon statistics allow at tail ``alpha``.

    The counts have mean ``lam`` and variance ``var``. Poisson noise alone
    gives ``var == lam``; an excess (speckle, an intensity gradient across the
    group, pixel-to-pixel gain) makes them negative-binomial, the photon
    statistics of a speckle pattern of ``lam**2 / (var - lam)`` modes. A count
    below the first or above the second limit has a one-sided tail
    probability of at most ``alpha``.
    """
    from scipy import stats  # imported late: it is slow to load

    if lam <= 0:
        return 0.0, 0.0
    excess = var - lam
    modes = lam * lam / excess if excess > 0 else np.inf
    if modes > _MAX_SPECKLE_MODES:
        dist = stats.poisson(lam)
    else:
        dist = stats.nbinom(modes, modes / (modes + lam))
    return float(dist.ppf(alpha)), float(dist.isf(alpha))


def _within(counts, c_lo, c_hi):
    # half a count of slack: the counts are a float32 mean times a frame count
    return (counts >= c_lo - 0.5) & (counts <= c_hi + 0.5)


def poisson_count_limits(
    counts, cutoff, max_iter=20, max_outlier_fraction=_MAX_OUTLIER_FRACTION
):
    """Limits that photon statistics set on the counts of one group of pixels.

    ``counts`` (1-D, non-negative) are the photons each pixel of the group
    collected; the pixels are expected to see the same intensity. The mean and
    the variance of the pixels inside the limits give the limits
    (:func:`_count_limits`), which give the pixels inside them, until the two
    agree. The first set of pixels is a robust guess, so that a hot pixel does
    not widen its own limits:

    * around the median, by ``cutoff`` MAD-sigmas, when the MAD is not zero;
    * else, when most pixels count nothing, the Poisson limits of the rate
      that explains the share of empty pixels (``-log`` of it);
    * else the Poisson limits around the median.

    This takes the majority of the group for what a good pixel looks like. A
    group that is lit at two levels (a q-ring or a box that a shadow crosses,
    strongly anisotropic scattering) has no such majority: its dimmer or
    brighter part would all be outliers. So when more than
    ``max_outlier_fraction`` of the pixels end up as outliers that counted
    photons, the limits are widened to hold every level that such a share of
    the group sits at: they are those of the mean and variance of the group
    without that share at either end, and no narrower than the Poisson limits
    below its dimmest and above its brightest pixel. A truly hot pixel is
    still far outside.

    ``cutoff`` is in Gaussian sigmas: each tail holds ``norm.sf(cutoff)``.

    Returns:
        (lam, c_lo, c_hi, keep): the mean count, the limits, and a boolean
        array that is False for the pixels outside them.
    """
    from scipy.special import ndtr

    counts = np.asarray(counts, dtype=np.float64)
    alpha = float(ndtr(-cutoff))
    median = np.median(counts)
    mad = np.median(np.abs(counts - median))
    if mad > 0:
        keep = np.abs(counts - median) <= cutoff * 1.4826 * mad
    else:
        num_empty = np.count_nonzero(counts == 0)
        if median == 0 and num_empty < counts.size:
            lam0 = -np.log(num_empty / counts.size)
        else:
            lam0 = median
        keep = _within(counts, *_count_limits(lam0, lam0, alpha))

    lam, c_lo, c_hi = float(median), 0.0, np.inf
    for _ in range(max_iter):
        kept = counts[keep]
        if kept.size < 2:
            break
        lam = float(kept.mean())
        c_lo, c_hi = _count_limits(lam, float(kept.var()), alpha)
        new_keep = _within(counts, c_lo, c_hi)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    allowed = max(_MIN_ALLOWED_OUTLIERS, max_outlier_fraction * counts.size)
    if np.count_nonzero(~keep & (counts > 0)) > allowed:
        tail = 100.0 * max_outlier_fraction
        dimmest, brightest = np.percentile(counts, (tail, 100.0 - tail))
        central = counts[(counts >= dimmest) & (counts <= brightest)]
        lam = float(central.mean())
        c_lo, c_hi = _count_limits(lam, float(central.var()), alpha)
        c_lo = min(c_lo, _count_limits(dimmest, dimmest, alpha)[0])
        c_hi = max(c_hi, _count_limits(brightest, brightest, alpha)[1])
        keep = _within(counts, c_lo, c_hi)
    return lam, c_lo, c_hi, keep


def compute_outlier_poisson(values, cutoff, num_frames=1):
    """Outliers of a 1D array ``values`` against its own photon statistics.

    ``values`` are per-frame mean counts over ``num_frames`` frames, so that
    ``values * num_frames`` are the photons each pixel collected. Unlike the
    percentile and MAD methods the threshold is a probability: a pixel is an
    outlier when its count is less likely than a ``cutoff``-sigma Gaussian
    tail, under Poisson noise plus the excess spread that the group itself
    shows (see :func:`poisson_count_limits`). This holds for sparse data,
    where most pixels count nothing, and it finds dead pixels: an empty pixel
    is an outlier only where its neighbours make an empty pixel improbable.

    Negative and non-finite values are not counts: they take no part in the
    statistics and are never flagged.

    Returns:
       reference_val, threshold_val, outlier_mask
    in the units of ``values``: the mean of the pixels inside the limits, the
    upper limit, and a boolean array of the shape of ``values``.
    """
    values = np.asarray(values)
    outlier_mask = np.zeros(values.shape, dtype=bool)
    valid = np.isfinite(values) & (values >= 0)
    counts = values[valid].astype(np.float64) * num_frames
    if counts.size < _MIN_POISSON_PIXELS:
        mean = float(counts.mean() / num_frames) if counts.size else 0.0
        return mean, mean, outlier_mask
    lam, _c_lo, c_hi, keep = poisson_count_limits(counts, cutoff)
    outlier_mask[valid] = ~keep
    return lam / num_frames, c_hi / num_frames, outlier_mask


_METHODS = ("percentile", "mad", "poisson")


def _compute_outlier(values, method, cutoff, percentile, eps, num_frames):
    """Dispatch one group of pixels to the outlier statistic ``method``."""
    if method == "percentile":
        return compute_outlier_percentile(
            values, cutoff=cutoff, percentiles=percentile, eps=eps
        )
    if method == "mad":
        return compute_outlier_mad(values, cutoff=cutoff, eps=eps)
    if method == "poisson":
        return compute_outlier_poisson(values, cutoff=cutoff, num_frames=num_frames)
    raise ValueError(f"Unknown method '{method}'. Use one of {_METHODS}.")


def outlier_removal_with_saxs(
    qlist,
    partition,
    saxs_lin,
    method="percentile",
    cutoff=3.0,
    percentile=(5, 95),
    eps=1e-16,
    num_frames=1,
):
    """
    Unified outlier removal for SAXS data using a percentile-based method, a
    Median Absolute Deviation (MAD) method or the photon statistics of the
    region ('poisson'), separated into helper functions.

    For each region (label = 1..N in 'partition'):
      - Gathers all pixels in that region.
      - Depending on 'method':
          'percentile': uses compute_outlier_percentile(...)
          'mad': uses compute_outlier_mad(...)
          'poisson': uses compute_outlier_poisson(...)
      - The reference, threshold, max_value, and raw_avg are recorded.

    Finally, it filters out columns where reference <= 0, and returns:
      - saxs1d: shape (5, k)
        Rows: [q, reference, threshold, max_val, raw_avg]
      - bad_pixel_all: shape (2, M) listing outlier pixel indices.

    Parameters
    ----------
    qlist : 1D array
        The q-values for each labeled region (labels 1..num_q).
    partition : array-like (same shape as saxs_lin)
        Integer mask of region labels. 0 = invalid region, 1..num_q = valid.
    saxs_lin : array-like (same shape as partition)
        SAXS intensity data.
    method : {'percentile', 'mad', 'poisson'}, optional
        Determines the outlier removal strategy. Default is 'percentile'.
    cutoff : float, optional
        Multiplier for outlier detection. Default is 3.0.
    percentile : tuple of two floats, optional
        The (low, high) percentile used for clipping if method='percentile'.
        Default is (5, 95).
    eps : float, optional
        Small value to avoid division by zero or near-zero. Default is 1e-16.
    num_frames : int, optional
        Frames that 'saxs_lin' is the mean of; method='poisson' needs it to
        turn the mean into photon counts. Default is 1 (a single exposure).

    Returns
    -------
    saxs1d : np.ndarray of shape (5, k)
        Rows: [q_value, reference, threshold, max_val, raw_avg],
        filtered so that reference > 0.
    bad_pixel_all : np.ndarray of shape (2, M)
        2D indices (row, col) of all outlier pixels in 'saxs_lin'.
    """
    method = method.lower()
    if method not in _METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of {_METHODS}.")

    # 1) Precompute raw average for each region label=1..num_q using bincount
    partition_r = partition.ravel()
    saxs_lin_r = saxs_lin.ravel()

    scat_sum = np.bincount(partition_r, weights=saxs_lin_r)
    scat_cnt = np.bincount(partition_r)
    scat_avg_full = scat_sum / np.clip(scat_cnt, 1, None)  # shape: (max_label+1,)

    # label=0 is invalid region => we skip, region labels => [1..num_q]
    # We'll have an array of raw averages for region i = i-1 index
    scat_avg_raw = scat_avg_full[1:]  # shape: (num_q,)

    # We'll store [q, reference, threshold, max_val, raw_avg] for each region
    saxs1d = np.zeros((5, qlist.size), dtype=np.float64)

    # Collect outlier indices in a list
    bad_pixel_list = []

    for n in range(qlist.size):
        region_label = n + 1
        roi_mask = partition == region_label
        if not np.any(roi_mask):
            # No pixels for this label => skip
            continue

        idx_2d = np.nonzero(roi_mask)  # (2, #pixels_in_region)
        values = saxs_lin[idx_2d]

        # 2) Dispatch to the selected method
        ref_val, thr_val, outlier_mask = _compute_outlier(
            values, method, cutoff, percentile, eps, num_frames
        )

        # 3) Record region stats
        saxs1d[0, n] = qlist[n]  # q
        saxs1d[1, n] = ref_val  # reference (mean_clipped or median)
        saxs1d[2, n] = thr_val  # threshold
        saxs1d[3, n] = values.max()  # max value
        saxs1d[4, n] = scat_avg_raw[n]  # raw average (from bincount)

        # 4) Accumulate outlier indices
        if np.any(outlier_mask):
            bad_pix_coords = np.array(idx_2d)[:, outlier_mask]
            bad_pixel_list.append(bad_pix_coords)

    # 5) Filter out columns where the reference <= 0
    valid_cols = saxs1d[1] > 0
    saxs1d = saxs1d[:, valid_cols]

    # 6) Combine all outlier indices
    if bad_pixel_list:
        bad_pixel_all = np.hstack(bad_pixel_list)
    else:
        bad_pixel_all = np.zeros((2, 0), dtype=int)

    return saxs1d, bad_pixel_all


def _tile_bounds(start, stop, box_size, include_partial):
    """``[(a, b), ...]`` of adjacent ``box_size`` tiles laid over ``[start, stop)``.

    Only complete tiles fit unless ``include_partial`` is set, in which case
    the last tile is clipped to ``stop`` so the whole span is covered.
    """
    span = stop - start
    n = span // box_size
    if include_partial and span % box_size:
        n += 1
    return [
        (start + i * box_size, min(start + (i + 1) * box_size, stop)) for i in range(n)
    ]


def _box_tiles(shape, box_size, region=None):
    """Row and column bounds of the adjacent ``box_size`` tiles of an image.

    Without ``region`` the tiles are laid from the top-left corner of the
    image and only complete ones are kept. With ``region`` (bool array of the
    image ``shape``) they are laid from the top-left corner of its bounding
    box and the edge tiles are clipped to that box, so all of it is covered.
    Both lists are empty when no tile fits or the region is empty.
    """
    if box_size < 1:
        raise ValueError(f"box_size must be >= 1, got {box_size}")
    H, W = shape
    if region is None:
        return (
            _tile_bounds(0, H, box_size, False),
            _tile_bounds(0, W, box_size, False),
        )
    region = np.asarray(region, dtype=bool)
    if region.shape != tuple(shape):
        raise ValueError(
            f"region shape {region.shape} does not match image shape {tuple(shape)}"
        )
    rows = np.flatnonzero(region.any(axis=1))
    cols = np.flatnonzero(region.any(axis=0))
    if rows.size == 0:
        return [], []
    return (
        _tile_bounds(int(rows[0]), int(rows[-1]) + 1, box_size, True),
        _tile_bounds(int(cols[0]), int(cols[-1]) + 1, box_size, True),
    )


def box_label_map(shape, box_size, region=None):
    """Label the pixels of an image by the adjacent box that holds them.

    The boxes are those of :func:`outlier_removal_adjacent_boxes`, numbered
    from 1 in row-major order; 0 marks the pixels that no box holds (the edge
    remainder of the image, or what lies outside ``region``).

    Returns:
        np.ndarray: int32 label map of the image ``shape``.
    """
    labels = np.zeros(shape, dtype=np.int32)
    row_tiles, col_tiles = _box_tiles(shape, box_size, region)
    label = 0
    for r0, r1 in row_tiles:
        for c0, c1 in col_tiles:
            label += 1
            labels[r0:r1, c0:c1] = label
    if region is not None:
        labels[~np.asarray(region, dtype=bool)] = 0
    return labels


def outlier_removal_adjacent_boxes(
    saxs_lin,
    mask,
    box_size=32,
    method="percentile",
    cutoff=3.0,
    percentile=(5, 95),
    eps=1e-16,
    region=None,
    num_frames=1,
):
    """Outlier removal by dividing the detector into adjacent square boxes.

    The image is split into non-overlapping ``box_size × box_size`` tiles
    (only complete tiles; edge remainder is ignored). Masked or non-positive
    pixels are excluded, except that method='poisson' keeps the empty ones:
    a pixel that counted nothing is data to it. Within each box the chosen
    metric (percentile, MAD or photon statistics) flags outlier pixels. Boxes
    are then sorted by their mean valid-pixel intensity so the result plots
    as a 1-D curve analogous to the q-ring curve.

    Parameters
    ----------
    saxs_lin : np.ndarray, shape (H, W)
        Raw scattering image (linear, not log).
    mask : np.ndarray, shape (H, W), dtype bool
        True = valid pixel.
    box_size : int
        Side length of each square box in pixels.
    method : {'percentile', 'mad', 'poisson'}
        Outlier detection strategy.
    cutoff : float
        Multiplier for the outlier threshold.
    percentile : tuple of two floats
        (low, high) percentile for clipping when method='percentile'.
    eps : float
        Guard against near-zero division.
    num_frames : int
        Frames that ``saxs_lin`` is the mean of, for method='poisson'.
    region : np.ndarray, shape (H, W), dtype bool, optional
        Restrict the removal to the pixels where ``region`` is True (e.g. the
        rectangle ROI drawn in the GUI's Outlier tab). The tile grid is then
        anchored at the top-left corner of the region's bounding box and the
        edge tiles are clipped to that box, so the whole region is covered
        even when its extent is not a multiple of ``box_size`` (unlike the
        whole-image case, where the edge remainder is ignored). ``None``
        processes the whole image.

    Returns
    -------
    saxs1d : np.ndarray, shape (5, k)
        Rows: [box_index_sorted, reference, threshold, max_val, raw_avg].
        Only boxes with at least one valid pixel and reference > 0 are kept.
        ``box_index_sorted`` is a monotonically increasing float rank (0, 1, 2, …).
    bad_pixel_all : np.ndarray, shape (2, M)
        Row/col indices of all detected outlier pixels.
    """
    row_tiles, col_tiles = _box_tiles(saxs_lin.shape, box_size, region)
    if not row_tiles or not col_tiles:
        return np.zeros((5, 0)), np.zeros((2, 0), dtype=int)
    if region is not None:
        mask = mask & np.asarray(region, dtype=bool)

    method_lc = method.lower()
    if method_lc not in _METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of {_METHODS}.")

    records = []   # (raw_avg, ref, thr, max_val, bad_coords)

    for r0, r1 in row_tiles:
        for c0, c1 in col_tiles:
            box_mask = mask[r0:r1, c0:c1]
            box_data = saxs_lin[r0:r1, c0:c1]

            if method_lc == "poisson":
                valid = box_mask & (box_data >= 0)
            else:
                valid = box_mask & (box_data > 0)
            if not np.any(valid):
                continue

            rows_v, cols_v = np.nonzero(valid)
            values = box_data[rows_v, cols_v]
            raw_avg = float(values.mean())

            ref, thr, om = _compute_outlier(
                values, method_lc, cutoff, percentile, eps, num_frames
            )

            if ref <= 0:
                continue

            # Convert local box coords back to global image coords
            global_rows = rows_v + r0
            global_cols = cols_v + c0
            if np.any(om):
                bad_coords = np.array(
                    [global_rows[om], global_cols[om]], dtype=int
                )
            else:
                bad_coords = np.zeros((2, 0), dtype=int)

            records.append((raw_avg, ref, thr, float(values.max()), bad_coords))

    if not records:
        return np.zeros((5, 0)), np.zeros((2, 0), dtype=int)

    # Sort boxes by raw mean intensity (descending: brightest first).
    records.sort(key=lambda r: r[0], reverse=True)

    k = len(records)
    saxs1d = np.zeros((5, k), dtype=np.float64)
    bad_list = []
    for i, (raw_avg, ref, thr, max_val, bad_coords) in enumerate(records):
        saxs1d[0, i] = float(i)      # sorted box rank (x-axis)
        saxs1d[1, i] = ref           # reference
        saxs1d[2, i] = thr           # threshold
        saxs1d[3, i] = max_val       # max value
        saxs1d[4, i] = raw_avg       # raw average
        if bad_coords.shape[1] > 0:
            bad_list.append(bad_coords)

    bad_pixel_all = np.hstack(bad_list) if bad_list else np.zeros((2, 0), dtype=int)
    return saxs1d, bad_pixel_all
