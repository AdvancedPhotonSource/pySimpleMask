# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Build a blemish, the mask of a detector's bad pixels, from several scans.

One scan cannot tell a bad pixel from a feature of its sample: a Bragg spot, a
parasitic streak and the shadow of a beamstop are outliers too. What they are
not is persistent. The pixels that are outliers in scan after scan, whatever
the sample, belong to the detector.
"""

import logging

import numpy as np
import tifffile

from .model import SimpleMaskModel

logger = logging.getLogger(__name__)


def detect_bad_pixels(
    model, cutoff=5.0, box_size=32, num_rings=180, temporal=True, num_blocks=16
):
    """Outlier pixels of the dataset that ``model`` holds.

    The unmasked pixels are compared by photon statistics (hot and dead
    pixels, see ``compute_outlier_poisson``) within adjacent boxes, which need
    no beam center, and within ``num_rings`` q-rings (0 to skip them), which
    tell more where the intensity falls steeply but the pattern is isotropic,
    around the beam. A center that is off costs the rings detections, not
    false ones. With ``temporal``, pixels are also compared, within the boxes,
    by the way their counts vary over the frames (flickering, bursting and
    stuck pixels, see ``temporal_dispersion_outliers``); a file whose frames
    cannot be read in blocks goes without.

    Returns:
        (bad, alive): boolean maps of the outliers and of the other unmasked
        pixels that counted at least one photon. An unmasked pixel in neither
        counted nothing where that is no surprise: it may be dead or not.
    """
    region = np.ones(model.shape, dtype=bool)   # cover the edge remainder too
    bad = np.zeros(model.shape, dtype=bool)

    def boxes(method):
        return model.compute_adjacent_saxs1d(
            method=method,
            cutoff=cutoff,
            box_size=box_size,
            region=region,
            num_blocks=num_blocks,
        )[1]

    def rings():
        return model.compute_saxs1d(method="poisson", cutoff=cutoff, num=num_rings)[1]

    tests = [("poisson in boxes", lambda: boxes("poisson"))]
    if num_rings > 0:
        tests.append(("poisson in q-rings", rings))
    if temporal:
        tests.append(("temporal in boxes", lambda: boxes("temporal")))
    for name, test in tests:
        try:
            zero_loc = test()
        except ValueError as exc:
            if not name.startswith("temporal"):
                raise
            logger.warning("no temporal test: %s", exc)
            continue
        bad[tuple(zero_loc)] = True
        logger.info("%s: %d outlier pixels", name, zero_loc.shape[1])
    alive = model.mask & (model.dset.scat > 0) & ~bad
    return bad, alive


def vote_bad_pixels(bad_votes, good_votes, min_votes=2, min_fraction=0.5):
    """Pixels that the scans agree are bad.

    ``bad_votes`` counts the scans in which a pixel was an outlier and
    ``good_votes`` those in which it counted photons without being one. A
    pixel is bad when it was an outlier in at least ``min_votes`` scans and in
    at least ``min_fraction`` of the scans that have a say. The scans in which
    it counted nothing unremarkably have none: a dead pixel is an outlier
    only where the scattering is strong enough to tell.
    """
    bad_votes = np.asarray(bad_votes)
    informative = bad_votes + np.asarray(good_votes)
    return (bad_votes >= min_votes) & (bad_votes >= min_fraction * informative)


def build_blemish(
    fnames,
    beamline="APS_8IDI",
    begin_idx=0,
    num_frames=0,
    cutoff=5.0,
    box_size=32,
    num_rings=180,
    temporal=True,
    num_blocks=16,
    min_votes=2,
    min_fraction=0.5,
    blemish=None,
    blemish_key="/qmap/mask",
):
    """Find the persistent bad pixels of a detector in the scans ``fnames``.

    Each scan is loaded (``begin_idx``, ``num_frames`` as ``read_data``: all
    the frames by default, the more photons the better) and searched with
    :func:`detect_bad_pixels`; :func:`vote_bad_pixels` keeps what recurs. The
    scans should differ in sample or detector position, or a feature of the
    one sample recurs as well.

    The search starts from the detector's default blemish, and from the file
    ``blemish`` if given (TIFF, or HDF5 with ``blemish_key``): the pixels they
    mask are not searched and stay masked.

    Returns:
        dict with ``blemish`` (bool, True = good pixel), ``new_bad`` (bool,
        the pixels found here), ``bad_votes`` and ``good_votes`` (uint16).

    Raises:
        ValueError: If there are fewer scans than ``min_votes``, or the scans
            are not of one detector shape.
        RuntimeError: If a scan cannot be loaded.
    """
    fnames = list(fnames)
    if len(fnames) < min_votes:
        raise ValueError(
            f"{len(fnames)} scan(s) cannot give the {min_votes} votes that a "
            "bad pixel needs; add scans or lower min_votes"
        )

    base = bad_votes = good_votes = None
    for fname in fnames:
        model = SimpleMaskModel()
        if not model.read_data(
            fname, beamline=beamline, begin_idx=begin_idx, num_frames=num_frames
        ):
            raise RuntimeError(f"failed to load dataset: {fname}")
        if blemish:
            model.mask_evaluate("mask_blemish", fname=blemish, key=blemish_key)
            model.mask_apply("mask_blemish")
        if base is None:
            base = model.mask.copy()
            bad_votes = np.zeros(model.shape, dtype=np.uint16)
            good_votes = np.zeros(model.shape, dtype=np.uint16)
        elif model.shape != base.shape:
            raise ValueError(
                f"{fname} has shape {model.shape}, not the {base.shape} of {fnames[0]}"
            )
        logger.info("searching %s (%s frames)", fname, model.averaged_frames())
        bad, alive = detect_bad_pixels(
            model,
            cutoff=cutoff,
            box_size=box_size,
            num_rings=num_rings,
            temporal=temporal,
            num_blocks=num_blocks,
        )
        bad_votes += bad
        good_votes += alive

    new_bad = base & vote_bad_pixels(bad_votes, good_votes, min_votes, min_fraction)
    logger.info(
        "%d persistent bad pixels in %d scans (%d pixels were an outlier at least once)",
        int(new_bad.sum()),
        len(fnames),
        int(np.count_nonzero(bad_votes)),
    )
    return {
        "blemish": base & ~new_bad,
        "new_bad": new_bad,
        "bad_votes": bad_votes,
        "good_votes": good_votes,
    }


def save_blemish(fname, blemish):
    """Write a blemish as the TIFF that ``mask_blemish`` and ``--blemish``
    read: 1 for a good pixel, 0 for a bad one."""
    tifffile.imwrite(fname, np.asarray(blemish).astype(np.uint8), compression="LZW")
