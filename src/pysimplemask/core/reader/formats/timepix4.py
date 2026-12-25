# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Timepix4 raw files: tempus (one chip, ``<name>_TOP.bin`` + ``<name>_BOT.bin``)
and aeon750k (three chips, ``<name>.tpx.000`` / ``.001`` / ``.002``).

The detector has no frames: it writes one word per photon hit, with its time.
The hits are decoded by ``timepix4_reader``, the reader of boost_corr, and
sorted into frames of ``bin_time_s`` when the file is loaded.

The reader needs numba, the ``timepix`` extra. This module does not, so that
the files are recognized, and what is missing can be said, without it.
"""

import logging
import os
import sys

import numpy as np

from ..io_utils import resolve_frame_range
from .base import ScatteringDataset

logger = logging.getLogger(__name__)

# Width of a frame, in seconds.
DEFAULT_BIN_TIME_S = 100e-6
# Pixel size of the Timepix4 chip, in meters.
PIXEL_SIZE = 55e-6

TIMEPIX_ENDINGS = (".tpx", ".tpx.000", ".tpx.001", ".tpx.002")

# A tempus capture is made of UDP frames of this size, with a magic number in
# the header of each. The files end in .bin as those of a Rigaku detector do,
# which have no header at all.
_UDP_HEADER = 54
_UDP_FRAME = _UDP_HEADER + 4960
_UDP_MAGIC = bytes.fromhex("12345678")
_UDP_MAGIC_POS = 49

# The counters of the reader for the hits that it leaves out.
_LEFT_OUT = (
    "tot_cut", "pixel_cut", "saturated_tot", "bad_uftoa", "bad_column",
    "before_clock_start", "no_heartbeat",
)

# Table rows summed at a time: np.bincount makes 8-byte copies of its inputs.
_CHUNK_ROWS = 4 * 1024 * 1024


def is_tempus_raw(fname):
    """Whether ``fname`` is a raw capture of the tempus detector."""
    try:
        if os.path.getsize(fname) % _UDP_FRAME:
            return False
        with open(fname, "rb") as f:
            head = f.read(_UDP_HEADER)
    except OSError:
        return False
    return head[_UDP_MAGIC_POS : _UDP_MAGIC_POS + 4] == _UDP_MAGIC


def is_timepix4_raw(fname):
    """Whether ``fname`` is a raw file of a Timepix4 detector: a ``.tpx`` file
    by its name, a ``.bin`` file by its header."""
    if fname.endswith(TIMEPIX_ENDINGS):
        return True
    return fname.endswith(".bin") and is_tempus_raw(fname)


def load_reader():
    """Return the module ``timepix4_reader``.

    Raises:
        ImportError: If numba, which it needs, cannot be imported.
    """
    try:
        from . import timepix4_reader
    except ImportError as err:
        if getattr(sys, "frozen", False):
            hint = "this build of the desktop app was made without it"
        else:
            hint = (
                "install it with: pip install 'pysimplemask[timepix]' "
                f"({err.__cause__ or err})"
            )
        raise ImportError(f"Timepix raw files need numba; {hint}") from err
    return timepix4_reader


class Timepix4Dataset(ScatteringDataset):
    """Loader for one acquisition of a Timepix4 detector.

    ``fname`` is any of its raw files; the others are found by their names.
    The frames start at the earliest hit, as those of boost_corr do for the
    same ``bin_time_s``, and the last one, which the end of the exposure cuts
    short, is left out.
    """

    pixel_size = PIXEL_SIZE

    def __init__(self, fname, bin_time_s=DEFAULT_BIN_TIME_S, **kwargs):
        super().__init__(fname)
        self.frame_time_s = float(bin_time_s)
        events = load_reader().read_events(fname)
        self.det_size = tuple(events.shape)
        totals = events.totals()
        logger.info(
            "Timepix4 %s: %d hits decoded in %.1f s, left out: %s",
            events.detector, events.index.size, events.timing["wall"],
            {key: totals[key] for key in _LEFT_OUT if totals.get(key)},
        )
        if events.index.size == 0:
            raise ValueError(f"no photon hits in {fname}")

        # one row per pixel and frame that has hits, sorted by frame
        index, frame, count = events.binned(self.frame_time_s)
        del events
        last = int(frame[-1])
        self.num_frames_total = max(last, 1)
        self.num_browsable_frames = self.num_frames_total
        # the rows of frame n are _first_row[n] : _first_row[n + 1]
        self._first_row = np.searchsorted(frame, np.arange(self.num_frames_total + 1))
        num_rows = int(self._first_row[-1])
        # copies: the arrays of the reader are views that keep all its rows
        self._index = index[:num_rows].copy()
        self._count = count[:num_rows].astype(np.min_scalar_type(int(count.max())))

    def _mean(self, begin_idx, end_idx):
        num_pixels = self.det_size[0] * self.det_size[1]
        total = np.zeros(num_pixels, dtype=np.float64)
        begin, end = self._first_row[begin_idx], self._first_row[end_idx]
        for lo in range(begin, end, _CHUNK_ROWS):
            rows = slice(lo, min(lo + _CHUNK_ROWS, end))
            total += np.bincount(
                self._index[rows], weights=self._count[rows], minlength=num_pixels
            )
        mean = total / (end_idx - begin_idx)
        return mean.reshape(self.det_size).astype(np.float32)

    def get_scattering(self, num_frames=-1, begin_idx=0, num_processes=None):
        n_frames = resolve_frame_range(self.num_frames_total, begin_idx, num_frames)
        return self._mean(begin_idx, begin_idx + n_frames)

    def get_frames_mean(self, begin_idx, end_idx):
        self._check_frame_range(begin_idx, end_idx)
        return self._mean(begin_idx, end_idx)
