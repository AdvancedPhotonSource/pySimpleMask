# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Parsing helpers for pixel-coordinate input (text and files)."""

import json

import numpy as np


def text_to_array(pts, dtype=np.int64):
    """Parse a free-form string of numbers (brackets/commas ignored) into a 1-D array."""
    for symbol in "[](),":
        pts = pts.replace(symbol, " ")
    tokens = [tok for tok in pts.split(" ") if tok != ""]
    if dtype == np.int64:
        values = [int(tok) for tok in tokens]
    elif dtype == np.float64:
        values = [float(tok) for tok in tokens]
    else:
        values = [dtype(tok) for tok in tokens]
    return np.array(values).astype(dtype)


def load_pixel_list(fname):
    """Load an (N, 2) array of [x, y] pixel coordinates from .json/.txt/.csv.

    JSON format: ``{"Bad pixels": [{"Pixel": [x, y]}, ...]}``.
    Text/CSV: two columns, comma- or whitespace-separated.
    """
    if fname.endswith(".json"):
        with open(fname, "r") as f:
            entries = json.load(f)["Bad pixels"]
        xy = np.array([entry["Pixel"] for entry in entries])
    elif fname.endswith(".txt") or fname.endswith(".csv"):
        try:
            xy = np.loadtxt(fname, delimiter=",")
        except ValueError:
            xy = np.loadtxt(fname)
    else:
        raise ValueError(f"unsupported pixel-list file: {fname}")
    return xy.astype(np.int64).reshape(-1, 2)


def find_hdf_datasets_matching_shape(fname, target_shape, max_depth=5):
    """Paths of the HDF5 datasets in ``fname`` whose shape is ``target_shape`` (H, W), or
    a single-frame stack (1, H, W) of it, visiting at most ``max_depth`` group levels.
    Used to offer the datasets of a mask file that can be a mask for the loaded image."""
    import h5py

    h, w = target_shape
    matching = []

    def _visit(group, depth):
        if depth > max_depth:
            return
        for key in group:
            obj = group[key]
            if isinstance(obj, h5py.Dataset):
                s = obj.shape
                if s == (h, w) or (len(s) == 3 and s[0] == 1 and s[1] == h and s[2] == w):
                    matching.append(obj.name)
            elif isinstance(obj, h5py.Group):
                _visit(obj, depth + 1)

    with h5py.File(fname, "r") as f:
        _visit(f, 0)
    return matching
