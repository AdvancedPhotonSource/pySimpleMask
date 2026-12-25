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


def _scalars(group):
    """The numeric 0-d datasets directly in ``group``, as floats."""
    values = {}
    for key, dset in group.items():
        if not isinstance(dset, h5py.Dataset) or dset.shape != ():
            continue
        if dset.dtype.kind in "iuf":
            values[key] = float(dset[()])
    return values


def read_saved_metadata(fname):
    """Read the geometry that was saved with a partition, as far as the file
    has it.

    It is looked for in the q-map group (``/qmap`` of a q-map file,
    ``/xpcs/qmap`` of a result file that the q-map was copied into), in two
    forms:

    - the group ``metadata`` that ``SimpleMaskModel.save_partition`` writes:
      the values of the parameter tree, each with its origin;
    - the scalars next to the partition (energy, detector_distance,
      pixel_size, beam_center_x, beam_center_y), which is all that a q-map of
      an older pySimpleMask has. Their beam center is where the direct beam
      meets the detector plane, the shift of the swing angles included.

    The file need be neither complete nor marked as written by pySimpleMask:
    whatever it has of this is returned.

    Returns:
        None if ``fname`` has none of it (not HDF5, no q-map group, no value).
        Else a dict with

        - ``values``: key -> float, as in the parameter tree: those of the
          group ``metadata``, and the scalars for what it lacks, but for the
          beam center;
        - ``display_center``: the ``beam_center_x`` / ``beam_center_y`` of the
          scalars, where the group ``metadata`` does not give that one. It is
          not the value of the parameter tree unless the swing angles are 0;
        - ``origins``: key -> ``"file"``, ``"default"``, ``"edited"``,
          ``"detector"`` or ``"image"``, for the values of the group ``metadata``;
        - ``scattering_geometry``: ``""`` if the file does not tell;
        - ``shape``: (rows, columns) of the image, None if it does not tell.
    """
    try:
        if not h5py.is_hdf5(fname):
            return None
        with h5py.File(fname, "r") as f:
            for root in QMAP_GROUPS:
                qmap = f.get(root)
                if not isinstance(qmap, h5py.Group):
                    continue
                values, origins, geometry = {}, {}, ""
                group = qmap.get("metadata")
                if isinstance(group, h5py.Group):
                    values = _scalars(group)
                    origins = {
                        key: str(group[key].attrs.get("origin", "")) for key in values
                    }
                    geometry = str(group.attrs.get("scattering_geometry", ""))
                display_center = {}
                for key, value in _scalars(qmap).items():
                    if key in values:
                        continue
                    if key in ("beam_center_x", "beam_center_y"):
                        display_center[key] = value
                    else:
                        values[key] = value
                if not values and not display_center:
                    continue
                shape = None
                if "detector_shape_y" in values and "detector_shape_x" in values:
                    shape = (
                        int(values["detector_shape_y"]),
                        int(values["detector_shape_x"]),
                    )
                return {
                    "values": values,
                    "display_center": display_center,
                    "origins": origins,
                    "scattering_geometry": geometry,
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
