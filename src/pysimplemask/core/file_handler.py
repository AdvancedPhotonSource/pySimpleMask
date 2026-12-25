# Copyright © UChicago Argonne LLC
# See LICENSE file for details
import logging
import os

import h5py

from .reader import get_reader
from .reader.formats import HDF_ENDINGS, count_frames, is_timepix4_raw
from .reader.metadata import METADATA_SUFFIX

logger = logging.getLogger(__name__)

_HDF_DATA_PATH = "/entry/data/data"   # as HdfDataset
_TIFF_ENDINGS = (".tif", ".tiff")
# first four bytes of a TIFF and of a BigTIFF, in either byte order
_TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def get_handler(beamline, fname, **kwargs):
    """Return a reader for the given file, or ``None`` on failure.

    If ``fname`` is an HDF5 file containing a top-level ``/xpcs`` group it is
    treated as an XPCS result file regardless of ``beamline``; otherwise the
    ``beamline`` string drives dispatch as usual.
    """
    try:
        if h5py.is_hdf5(fname):
            with h5py.File(fname, "r") as f:
                if "/xpcs" in f:
                    from .reader.beamlines.xpcs_result import XPCSResultReader

                    return XPCSResultReader(fname)
        return get_reader(beamline, fname, **kwargs)
    except Exception:
        logger.error(
            "failed to create a reader for beamline=%s file=%s",
            beamline,
            fname,
            exc_info=True,
        )
        return None


def looks_like_dataset(fname):
    """Whether ``fname`` looks like a dataset that one of the readers loads.

    This is a quick look, not a load: the name, then what locates the data in
    the file (the HDF5 layout, the TIFF signature, the frame count of a Rigaku
    or IMM file). No frame is read, so a file that passes can still fail to
    load, and which beamline reads it is not considered. A Timepix4 file is
    taken on its name (``.tpx``) or its header (``.bin``) alone. A ``*_metadata.hdf`` sidecar is never a dataset.
    """
    if fname.endswith(METADATA_SUFFIX):
        return False
    try:
        if fname.lower().endswith(_TIFF_ENDINGS):   # the NativeFiles reader
            with open(fname, "rb") as f:
                return f.read(4) in _TIFF_SIGNATURES
        if is_timepix4_raw(fname):
            return True
        if h5py.is_hdf5(fname):
            with h5py.File(fname, "r") as f:
                if "/xpcs" in f:   # a result file, as get_handler
                    return True
                data = f.get(_HDF_DATA_PATH) if fname.endswith(HDF_ENDINGS) else None
                return isinstance(data, h5py.Dataset) and data.ndim in (2, 3)
        return count_frames(fname) > 0   # Rigaku and IMM; 0 for any other file
    except Exception:
        logger.debug("could not look into %s", fname, exc_info=True)
        return False


def find_dataset(folder, max_files=10):
    """Return the first file of ``folder``, in name order, that looks like a
    dataset (:func:`looks_like_dataset`), or ``None`` if there is none.

    Only the files directly in ``folder`` are looked at, never those of its
    subfolders. A folder that holds more than ``max_files`` files is not
    searched at all.
    """
    names = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                if len(names) == max_files:
                    return None
                names.append(entry.name)
    except OSError:
        return None
    for name in sorted(names):
        path = os.path.join(folder, name)
        if looks_like_dataset(path):
            return path
    return None
