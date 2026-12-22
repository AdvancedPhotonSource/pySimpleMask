# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""HDF5 scattering loader (APS NeXus-style ``/entry/data/data``)."""

import logging

import h5py
import hdf5plugin  # noqa: F401  # registers HDF5 compression plugins
import numpy as np

from ..io_utils import average_frames_parallel
from .base import ScatteringDataset

logger = logging.getLogger(__name__)


def count_hdf_frames(fname):
    """Number of frames in the ``/entry/data/data`` stack of the HDF5 file
    ``fname``; 0 if it is not such a file (a single image included)."""
    try:
        if not h5py.is_hdf5(fname):
            return 0
        with h5py.File(fname, "r") as f:
            if "/entry/data/data" not in f:
                return 0
            shape = f["/entry/data/data"].shape
            return int(shape[0]) if len(shape) == 3 else 0
    except Exception:
        return 0


class HdfDataset(ScatteringDataset):
    """Loader for 2-D or 3-D (frame, y, x) detector data stored in HDF5."""

    def __init__(self, fname, data_path="/entry/data/data", **kwargs):
        super().__init__(fname)
        self.data_path = data_path
        with h5py.File(self.fname, "r") as f:
            if data_path not in f:
                raise KeyError(f"dataset {data_path!r} not found in {fname}")
            shape = f[data_path].shape
        self.ndim = len(shape)
        if self.ndim == 2:
            self.det_size = tuple(shape)
            self.num_frames_total = 1
        elif self.ndim == 3:
            self.det_size = tuple(shape[1:])
            self.num_browsable_frames = int(shape[0])
            self.num_frames_total = int(shape[0])
        else:
            raise ValueError(f"unexpected dataset rank {self.ndim} for {data_path!r}")

    def get_scattering(self, num_frames=-1, begin_idx=0, num_processes=None):
        # A 2-D dataset is already a single image; there is nothing to average.
        if self.ndim == 2:
            with h5py.File(self.fname, "r") as f:
                data = f[self.data_path][()]
            if data.dtype.kind == "u":
                data = data.astype(np.dtype(f"int{data.dtype.itemsize * 8}"))
            return data.astype(np.float32)
        return average_frames_parallel(
            self.fname,
            dataset_name=self.data_path,
            start_frame=begin_idx,
            num_frames=num_frames,
            chunk_size=32,
            num_processes=num_processes,
        )

    def get_frames_mean(self, begin_idx, end_idx):
        self._check_frame_range(begin_idx, end_idx)
        with h5py.File(self.fname, "r") as f:
            data = f[self.data_path][begin_idx:end_idx]
        # as get_scattering: unsigned counts are read as signed ones
        if data.dtype.kind == "u":
            data = data.astype(np.dtype(f"int{data.dtype.itemsize * 8}"))
        return data.mean(axis=0).astype(np.float32)
