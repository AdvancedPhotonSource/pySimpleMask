# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Measurements of the image that tell where to put a mask.

They change nothing: they are what one reads off the image before deciding,
such as how far the shadow of the beamstop reaches.
"""

from __future__ import annotations

import numpy as np


def radial_profile(image, mask, center_vh, max_radius=200):
    """Mean of ``image`` against the distance from ``center_vh`` (row, col).

    Rings are one pixel wide: ring ``r`` holds the pixels at a distance in
    ``[r, r + 1)``. Only pixels that ``mask`` keeps (True) and that are finite
    and not negative count (a negative value is a flag of the detector, not an
    intensity).

    Returns ``(mean, counts)``, each of length ``max_radius``: the mean
    intensity of each ring (``nan`` where it has no pixel) and its number of
    pixels.
    """
    image = np.asarray(image, dtype=float)
    max_radius = int(max_radius)
    cy, cx = float(center_vh[0]), float(center_vh[1])
    # only the box that holds the rings: the image may be much larger
    r0, r1 = int(np.floor(cy - max_radius)), int(np.ceil(cy + max_radius)) + 1
    c0, c1 = int(np.floor(cx - max_radius)), int(np.ceil(cx + max_radius)) + 1
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, image.shape[0]), min(c1, image.shape[1])
    mean = np.full(max_radius, np.nan)
    counts = np.zeros(max_radius, dtype=np.int64)
    if r1 <= r0 or c1 <= c0:
        return mean, counts

    crop = image[r0:r1, c0:c1]
    yy, xx = np.indices(crop.shape)
    radius = np.hypot(yy + r0 - cy, xx + c0 - cx)
    use = np.isfinite(crop) & (crop >= 0) & (radius < max_radius)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)[r0:r1, c0:c1]
    ring = radius[use].astype(np.int64)
    counts = np.bincount(ring, minlength=max_radius)[:max_radius]
    total = np.bincount(ring, weights=crop[use], minlength=max_radius)[:max_radius]
    filled = counts > 0
    mean[filled] = total[filled] / counts[filled]
    return mean, counts


def find_shadow_edge(profile, fraction=0.1):
    """Where the shadow of the beamstop ends on a radial profile.

    Scattering falls with the distance from the beam, so the profile peaks
    just outside the shadow. Returns ``(peak, edge)``: the ring of the largest
    mean, and the first ring, going out, whose mean exceeds ``fraction`` of
    it. Both are None when the profile has no positive value.
    """
    profile = np.asarray(profile, dtype=float)
    finite = np.where(np.isfinite(profile), profile, -np.inf)
    if finite.size == 0 or finite.max() <= 0:
        return None, None
    peak = int(np.argmax(finite))
    above = np.flatnonzero(finite[: peak + 1] > fraction * finite[peak])
    return peak, int(above[0])


def region_stats(image, mask, region, brightest=5):
    """What a rectangle of ``image`` holds: ``region`` is
    ``(row0, row1, col0, col1)``, the ends not included.

    The numbers are of the pixels that ``mask`` keeps (True) and that are
    finite. Returns a dict of plain values: ``pixels`` of the rectangle,
    ``masked_pixels`` among them, ``min``, ``max``, ``mean``, ``median``, the
    1st and 99th percentile (``p01``, ``p99``), the number of ``zeros`` and of
    ``negative`` values, and ``brightest``: up to that many ``(row, col,
    value)``, brightest first. The statistics are None when no pixel is left.
    """
    row0, row1, col0, col1 = region
    crop = np.asarray(image[row0:row1, col0:col1], dtype=float)
    keep = np.isfinite(crop)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)[row0:row1, col0:col1]
    values = crop[keep]
    stats = {
        "pixels": int(crop.size),
        "masked_pixels": int(crop.size - values.size),
        "min": None, "max": None, "mean": None, "median": None, "p01": None, "p99": None,
        "zeros": int(np.count_nonzero(values == 0)),
        "negative": int(np.count_nonzero(values < 0)),
        "brightest": [],
    }
    if values.size == 0:
        return stats
    p01, median, p99 = np.percentile(values, [1, 50, 99])
    stats.update(
        min=float(values.min()), max=float(values.max()), mean=float(values.mean()),
        median=float(median), p01=float(p01), p99=float(p99),
    )
    count = min(int(brightest), values.size)
    if count > 0:
        rows, cols = np.nonzero(keep)
        order = np.argsort(values)[::-1][:count]
        stats["brightest"] = [
            (int(rows[i] + row0), int(cols[i] + col0), float(values[i])) for i in order
        ]
    return stats


def map_profile(image, mask, xmap, num=100, low=None, high=None):
    """Mean of ``image`` in ``num`` equal bins of a map (``xmap``: q for
    I(q)), over the pixels that ``mask`` keeps and that are finite and not
    negative. ``low`` and ``high`` bound the bins; by default they are the
    range of the map over those pixels.

    Returns ``(centers, mean, counts)``, each of length ``num``; ``mean`` is
    ``nan`` in a bin without a pixel. All three are empty when no pixel is
    left or the range is empty.
    """
    image = np.asarray(image, dtype=float)
    xmap = np.asarray(xmap, dtype=float)
    use = np.isfinite(image) & (image >= 0) & np.isfinite(xmap)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)
    empty = (np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64))
    if not use.any():
        return empty
    low = float(xmap[use].min()) if low is None else float(low)
    high = float(xmap[use].max()) if high is None else float(high)
    if not high > low:
        return empty
    num = int(num)
    use &= (xmap >= low) & (xmap <= high)
    index = np.minimum(((xmap[use] - low) / (high - low) * num).astype(np.int64), num - 1)
    counts = np.bincount(index, minlength=num)
    total = np.bincount(index, weights=image[use], minlength=num)
    mean = np.full(num, np.nan)
    filled = counts > 0
    mean[filled] = total[filled] / counts[filled]
    edges = np.linspace(low, high, num + 1)
    return (edges[:-1] + edges[1:]) / 2, mean, counts
