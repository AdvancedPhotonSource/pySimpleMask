# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Read single raw frames (or short averages of them) from a multi-frame HDF5 file.

The readers average a frame range into the one scattering image the model works
on; the raw-frame browsers of the GUIs show individual frames of the same file
instead. Only the NeXus layout written at 8-ID-I (``/entry/data/data`` as a frame
stack) is supported; any other file simply has no raw frames.
"""

import h5py
import numpy as np

RAW_DATA_PATH = "/entry/data/data"


def count_raw_frames(fname, data_path=RAW_DATA_PATH):
    """Number of frames of the stack at ``data_path`` in ``fname``: 0 when the file is
    not HDF5, has no such stack, or holds a single frame."""
    try:
        if not h5py.is_hdf5(fname):
            return 0
        with h5py.File(fname, "r") as f:
            if data_path not in f:
                return 0
            shape = f[data_path].shape
    except Exception:
        return 0
    if len(shape) != 3 or shape[0] <= 1:
        return 0
    return int(shape[0])


def frame_window(index, average, total):
    """``(start, end)`` of the frames averaged into browser frame ``index`` when every
    frame shown is the mean of ``average`` consecutive raw frames of ``total``.
    ``index`` is clamped to the last complete window."""
    average = max(1, int(average))
    available = max(1, total // average)
    index = min(max(0, int(index)), available - 1)
    start = index * average
    return start, min(start + average, total)


def read_raw_frames(fname, start, end, data_path=RAW_DATA_PATH):
    """The mean of frames ``start`` to ``end`` (excluded) as float32. Unsigned frames are
    read as the signed type of the same width (uint16 → int16), as the GUIs do, so the
    type's maximum used to mark detector gaps comes out negative, not bright."""
    with h5py.File(fname, "r") as f:
        raw = f[data_path][start:end]
    if raw.dtype.kind == "u":
        raw = raw.astype(np.dtype(f"int{raw.dtype.itemsize * 8}"))
    if raw.ndim == 3:
        return raw.mean(axis=0).astype(np.float32)
    return raw.astype(np.float32)
