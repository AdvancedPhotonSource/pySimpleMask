# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Shared NeXus/HDF5 metadata helpers used by the beamline readers."""

import glob
import logging
import os

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# A raw data folder holds the data file(s) plus this companion metadata
# sidecar, which is never the data file to load.
METADATA_SUFFIX = "_metadata.hdf"


# The mark that pySimpleMask puts on the q-map group it saves (attribute
# ``creator``), and where that group is: in a q-map file, and in a result
# file that the q-map was copied into.
QMAP_CREATOR = "pysimplemask"
QMAP_GROUPS = ("/qmap", "/xpcs/qmap")


class InvalidMetadataError(ValueError):
    """Metadata was read but cannot be used (e.g. an unsupported geometry).

    Readers re-raise it instead of falling back to default metadata, which
    would be silently wrong for the file.
    """


def _normalize(value):
    """Turn a raw HDF5 value into a plain Python/NumPy scalar where possible.

    Decodes byte strings and collapses single-element arrays so downstream
    arithmetic and formatting behave consistently.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.reshape(-1)[0]
        return value
    return value


def read_saved_metadata(fname):
    """Read the geometry that pySimpleMask saved with a partition.

    ``SimpleMaskModel.save_partition`` writes it as the group ``metadata`` of
    the q-map group: the values of the parameter tree, each with its origin.
    The file is a q-map file or a result file that the q-map was copied
    into; the q-map group must carry the mark of pySimpleMask.

    Returns:
        None if ``fname`` is no such file (not HDF5, not of pySimpleMask, or
        saved without its geometry). Else a dict with ``values`` (key ->
        float), ``origins`` (key -> ``"file"``, ``"default"``, ``"edited"``
        or ``"image"``), the ``scattering_geometry``, and the ``shape``
        (rows, columns) of the image they are for, None if it is not told.
    """
    try:
        if not h5py.is_hdf5(fname):
            return None
        with h5py.File(fname, "r") as f:
            for root in QMAP_GROUPS:
                qmap = f.get(root)
                if not isinstance(qmap, h5py.Group):
                    continue
                if qmap.attrs.get("creator") != QMAP_CREATOR:
                    continue
                group = qmap.get("metadata")
                if not isinstance(group, h5py.Group):
                    continue
                values, origins = {}, {}
                for key, dset in group.items():
                    if not isinstance(dset, h5py.Dataset) or dset.shape != ():
                        continue
                    if dset.dtype.kind not in "iuf":
                        continue
                    values[key] = float(dset[()])
                    origins[key] = str(dset.attrs.get("origin", ""))
                shape = None
                if "detector_shape_y" in values and "detector_shape_x" in values:
                    shape = (
                        int(values["detector_shape_y"]),
                        int(values["detector_shape_x"]),
                    )
                return {
                    "values": values,
                    "origins": origins,
                    "scattering_geometry": str(
                        group.attrs.get("scattering_geometry", "")
                    ),
                    "shape": shape,
                }
    except (OSError, TypeError, ValueError):
        logger.warning("cannot read the saved geometry of %s", fname, exc_info=True)
    return None


def has_nexus_fields(fname, keymap, optional_fields=None):
    """Return True if ``fname`` is an HDF5 file containing every required field.

    Args:
        fname: Path to the candidate file.
        keymap: Mapping of metadata key -> HDF5 path.
        optional_fields: Keys allowed to be absent.
    """
    if not h5py.is_hdf5(fname):
        return False

    optional_fields = set(optional_fields or ())
    with h5py.File(fname, "r") as f:
        for key, hdf_path in keymap.items():
            if key in optional_fields:
                continue
            if hdf_path not in f:
                return False
    return True


def read_keymap(fname, keymap, optional_fields=None):
    """Read metadata values from an HDF5 file using a key -> path mapping.

    Optional fields that are missing are returned as ``None``. All values are
    normalized via :func:`_normalize`.
    """
    optional_fields = set(optional_fields or ())
    metadata = {}
    with h5py.File(fname, "r") as f:
        for key, hdf_path in keymap.items():
            if hdf_path not in f:
                if key in optional_fields:
                    metadata[key] = None
                    continue
                raise KeyError(f"required field {hdf_path!r} missing in {fname}")
            metadata[key] = _normalize(f[hdf_path][()])
    return metadata


def find_metadata_file(fname):
    """Find a ``*_metadata.hdf`` file in the same folder as ``fname``.

    Returns:
        str: Path to the metadata file (the first one if several exist).

    Raises:
        FileNotFoundError: If no metadata file is present.
    """
    pattern = os.path.join(os.path.dirname(fname), "*" + METADATA_SUFFIX)
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no *_metadata.hdf found in the folder of {fname}")
    if len(matches) > 1:
        logger.warning(
            "multiple *_metadata.hdf found in the folder of %s; using %s",
            fname,
            matches[0],
        )
    return matches[0]


def read_nexus_metadata(fname, keymap, optional_fields=None, metadata_fname=None):
    """Locate and read NeXus metadata for ``fname``.

    An explicit ``metadata_fname`` override takes precedence when the file
    exists and contains all required fields.  When omitted or invalid, the
    normal discovery chain runs: data file itself → sibling ``*_metadata.hdf``
    → ``FileNotFoundError``.

    Args:
        fname: Primary data file path (used for self-check and sibling glob).
        keymap: Mapping of metadata key -> HDF5 path.
        optional_fields: Keys allowed to be absent.
        metadata_fname: Optional explicit metadata file path.  When provided
            and valid, it is used directly; otherwise a warning is logged and
            the automatic discovery chain runs.

    Returns:
        tuple: ``(metadata_dict, meta_fname)``.
    """
    if metadata_fname and has_nexus_fields(metadata_fname, keymap, optional_fields):
        meta_fname = metadata_fname
    elif has_nexus_fields(fname, keymap, optional_fields):
        meta_fname = fname
    else:
        if metadata_fname:
            logger.warning(
                "metadata_fname %s is missing required fields; "
                "falling back to automatic discovery", metadata_fname,
            )
        meta_fname = find_metadata_file(fname)
        if not has_nexus_fields(meta_fname, keymap, optional_fields):
            raise FileNotFoundError(f"No valid metadata found in {meta_fname}")

    logger.info("using metadata file: %s", meta_fname)
    metadata = read_keymap(meta_fname, keymap, optional_fields)
    metadata["meta_fname"] = meta_fname
    return metadata, meta_fname
