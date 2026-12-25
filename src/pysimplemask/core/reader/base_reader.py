# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""App-facing reader base class shared by all beamline readers.

``FileReader`` owns the metadata, q-map, display-channel stack, mask state, and
beam-center handling that the kernel and GUI consume. Beamline subclasses supply
the raw scattering image (:meth:`get_scattering`) and metadata
(:meth:`_get_metadata`).
"""

import logging
import re

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

from ..qmap import compute_display_center, compute_qmap
from .io_utils import resolve_frame_range
from .metadata import InvalidMetadataError

logger = logging.getLogger(__name__)


DISPLAY_FIELD = [
    "scattering",
    "scattering * mask",
    "mask",
    "dqmap_partition",
    "sqmap_partition",
    "preview",
]


def dict_to_params(name, data_dict, meta_units_formats=None):
    """Build a pyqtgraph ParameterTree group definition from a metadata dict."""

    def get_param_type(value):
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        if isinstance(value, float):
            return "float"
        return "str"

    children = []
    for key, value in data_dict.items():
        line = {"name": key, "type": get_param_type(value), "value": value}
        if meta_units_formats and key in meta_units_formats:
            _, unit, fmt_str = meta_units_formats[key]
            line["suffix"] = f" {unit}"
            line["siPrefix"] = False
            match = re.search(r"%\.(\d+)f", fmt_str)
            if match:
                line["decimals"] = int(match.group(1))
        children.append(line)

    return {"name": name, "type": "group", "children": children}


def get_fake_metadata():
    """Return placeholder metadata used when real metadata cannot be read.

    Includes every field required by ``compute_transmission_qmap`` so that
    any reader that falls back to this dict can complete qmap computation.
    ``detector_shape_x/y`` are omitted here because ``prepare_data`` sets
    them from the actual image shape after ``get_scattering()`` returns.
    """
    return {
        "energy": 12.3,               # keV
        "detector_distance": 12.3456, # meter
        "pixel_size": 75e-6,          # meter
        "beam_center_x": 512.0,       # pixel
        "beam_center_y": 256.0,       # pixel
        "swing_angle_horizontal": 0.0,  # degree
        "swing_angle_vertical": 0.0,    # degree
    }


def smart_float(x, precision=4):
    """Format a float as a clean fixed-point or scientific string."""
    if x == 0 or (1e-2 <= abs(x) < 1e2):
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return f"{x:.{precision}e}"


def _coerce_float(value):
    """Cast numeric scalars (incl. NumPy types) to float, leaving others as-is."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, np.ndarray) and value.size == 1:
        return float(value.reshape(-1)[0])
    return value


# Keys that are derived from the image shape and must not appear in the
# GUI's metadata editor.  They remain in self.metadata for qmap computation.
_HIDDEN_METADATA_KEYS: frozenset = frozenset({"detector_shape_x", "detector_shape_y"})

# What the readers name the metadata file when there is none.
DEFAULT_METADATA_FNAME = "default_metadata"


class FileReader(object):
    # Class attributes, so that a subclass can name its own as one: set in
    # __init__ they would hide those of the subclass.
    ftype = "Base Class"
    stype = "Transmission"

    def __init__(self, fname) -> None:
        self.fname = fname
        self.metadata = None
        # Keys of metadata whose value is a default, because no file gave one
        # (filled by get_metadata and by the readers' _get_metadata), and
        # metadata as it was loaded: what differs from it was edited since.
        self.metadata_defaults = set()
        self.metadata_loaded = {}
        self.shape = None
        self.qmap = None
        self.qmap_unit = None
        self.meta_units_fmts = None
        self.data_display = None
        self.scat = None
        self.scat_log = None
        # The format loader (reader/formats) of the readers that use one.
        self.loader = None
        # (begin_idx, count) of the frames that scat is the mean of; None when
        # the reader cannot tell (an image that was averaged elsewhere).
        self.frame_range = None

    def prepare_data(self, *args, metadata_fname=None, **kwargs):
        self.metadata = self.get_metadata(metadata_fname=metadata_fname)
        self.scat = self.get_scattering(*args, **kwargs).astype(np.float32)
        self.frame_range = self._averaged_frame_range(**kwargs)
        self.shape = self.scat.shape
        # update metadata shape with the real values
        self.metadata["detector_shape_x"] = self.shape[1]
        self.metadata["detector_shape_y"] = self.shape[0]
        self.metadata_loaded = dict(self.metadata)
        len_qmap = 7 if self.stype == "Transmission" else 11
        self.data_display = np.zeros((len(DISPLAY_FIELD) + len_qmap, *self.shape))
        self.scat_log = self.get_scat_with_mask(mask=None, mode="log")
        self.data_display[DISPLAY_FIELD.index("scattering")] = self.scat_log
        self.update_mask()

    def get_scat_with_mask(self, mask=None, mode="log"):
        if mask is None:
            mask = np.ones(self.shape, dtype=bool)
        temp = self.scat * mask
        positive = temp[temp > 0]
        # Avoid np.min of an empty array when a frame has no positive pixels.
        floor = positive.min() if positive.size else 1.0
        temp[temp <= 0] = floor
        if mode == "log":
            return np.log10(temp)
        return temp

    def update_mask(self, mask=None):
        if mask is None:
            mask = np.ones(self.shape, dtype=bool)
        self.data_display[DISPLAY_FIELD.index("mask")] = mask
        self.data_display[DISPLAY_FIELD.index("scattering * mask")] = (
            self.get_scat_with_mask(mask)
        )

    def update_partitions(self, dqmap, sqmap):
        self.data_display[DISPLAY_FIELD.index("dqmap_partition")] = dqmap
        self.data_display[DISPLAY_FIELD.index("sqmap_partition")] = sqmap

    def get_pts_with_similar_intensity(self, cen=None, radius=50, variation=50):
        vmin = max(0, int(cen[0] - radius))
        vmax = min(self.shape[0], int(cen[0] + radius))
        hmin = max(0, int(cen[1] - radius))
        hmax = min(self.shape[1], int(cen[1] + radius))
        crop = self.scat[vmin:vmax, hmin:hmax]
        val = self.scat[cen]
        idx = np.abs(crop - val) <= variation / 100.0 * val
        pos = np.array(np.nonzero(idx))
        pos[0] += vmin
        pos[1] += hmin
        pos = np.roll(pos, shift=1, axis=0)
        return pos.T

    def get_scattering(self, *args, **kwargs):
        raise NotImplementedError

    @property
    def num_browsable_frames(self):
        """Number of frames that :meth:`get_frames_mean` can read; 0 if the
        frames cannot be browsed (a single image, or a format without it)."""
        return getattr(self.loader, "num_browsable_frames", 0)

    @property
    def default_frame_average(self):
        """Frames to average into one image, by default, when browsing them."""
        return getattr(self.loader, "default_frame_average", 1)

    def get_frames_mean(self, begin_idx, end_idx):
        """Return the per-pixel mean of the frames ``[begin_idx, end_idx)``,
        to browse the frames a few at a time (see
        ``ScatteringDataset.get_frames_mean``)."""
        if self.num_browsable_frames == 0:
            raise ValueError(f"the frames of {self.fname} cannot be browsed")
        return self.loader.get_frames_mean(begin_idx, end_idx)

    def _averaged_frame_range(self, num_frames=-1, begin_idx=0, **_kwargs):
        """``(begin_idx, count)`` of the frames that :meth:`get_scattering`
        averages for these arguments; None when the loader cannot tell."""
        total = getattr(self.loader, "num_frames_total", 0)
        if not total:
            return None
        return begin_idx, resolve_frame_range(total, begin_idx, num_frames)

    def get_block_sums(self, num_blocks=16):
        """Photons of each pixel in consecutive blocks of the averaged frames.

        The frames that ``scat`` is the mean of are cut in ``num_blocks``
        blocks of (nearly) equal length, fewer when there are not that many
        frames, and each block is read as its mean was at load: this reads
        all of those frames again.

        Returns:
            (sums, frames): float32 ``(K, H, W)`` sums and the ``(K,)`` number
            of frames in each block.

        Raises:
            ValueError: If the file has no frames to cut in blocks.
        """
        if self.loader is None or self.frame_range is None:
            raise ValueError(f"the frames of {self.fname} cannot be read in blocks")
        begin, count = self.frame_range
        num_blocks = min(int(num_blocks), count)
        if num_blocks < 2:
            raise ValueError(
                f"{self.fname}: {count} frame(s) cannot be cut in blocks"
            )
        edges = np.linspace(begin, begin + count, num_blocks + 1).astype(np.int64)
        frames = np.diff(edges)
        sums = np.empty((num_blocks, *self.shape), dtype=np.float32)
        for k in range(num_blocks):
            mean = self.loader.get_scattering(
                num_frames=int(frames[k]), begin_idx=int(edges[k])
            )
            np.multiply(mean, frames[k], out=sums[k])
        return sums, frames

    def get_metadata(self, *args, **kwargs):
        self.metadata_defaults = set()
        try:
            metadata = self._get_metadata(*args, **kwargs)
        except InvalidMetadataError:
            raise
        except Exception:
            logger.warning(
                "failed to get the real metadata, using default values instead",
                exc_info=True,
            )
            metadata = get_fake_metadata()
            self.metadata_defaults = set(metadata)
            return metadata
        if metadata.get("meta_fname") == DEFAULT_METADATA_FNAME:
            self.metadata_defaults.update(metadata)
        # convert numerics to float for consistent downstream processing
        return {key: _coerce_float(value) for key, value in metadata.items()}

    def describe_metadata(self):
        """The geometry as the parameter tree has it, and where it is from.

        Returns a dict with the ``beamline``, the ``scattering_geometry``, the
        ``metadata_file`` that was read (``"default_metadata"`` if none) and
        ``values``: for each key its ``value``, ``unit`` and ``origin``, which
        is ``"file"`` (read from the metadata file), ``"default"`` (no file
        gave it), ``"edited"`` (changed since the data was loaded: typed in, or
        a center that was searched for), ``"detector"`` (a pixel size that the
        loader knows, whatever the file says) or ``"image"`` (the shape of the
        data).
        """
        values = {}
        for key, value in self.metadata.items():
            if key == "meta_fname":
                continue
            if key in _HIDDEN_METADATA_KEYS:
                origin = "image"
            elif key not in self.metadata_loaded or self.metadata_loaded[key] != value:
                origin = "edited"
            elif key == "pixel_size" and getattr(self.loader, "pixel_size", None):
                origin = "detector"
            elif key in self.metadata_defaults:
                origin = "default"
            else:
                origin = "file"
            unit = ""
            if self.meta_units_fmts and key in self.meta_units_fmts:
                unit = self.meta_units_fmts[key][1]
            values[key] = {"value": value, "unit": unit, "origin": origin}

        metadata_file = self.metadata.get("meta_fname")
        if metadata_file is None:
            # a reader that names no file: its own, unless all are defaults
            loaded = set(self.metadata_loaded) - _HIDDEN_METADATA_KEYS
            all_default = loaded <= self.metadata_defaults
            metadata_file = DEFAULT_METADATA_FNAME if all_default else self.fname
        return {
            "beamline": self.ftype,
            "scattering_geometry": self.stype,
            "metadata_file": str(metadata_file),
            "values": values,
        }

    def find_maximal_intensity_center(
        self, median_size: int = 3, gaussian_sigma: float = 1.0
    ) -> tuple:
        """Locate the brightest point of the masked image after denoising.

        Median then Gaussian filtering reduces the influence of hot pixels.

        Returns:
            tuple: ``(row, col)`` of the maximum in the smoothed image.
        """
        scat_mask = self.data_display[DISPLAY_FIELD.index("scattering * mask")]
        cleaned = median_filter(scat_mask, size=median_size)
        smoothed = gaussian_filter(cleaned, sigma=gaussian_sigma)
        return np.unravel_index(np.argmax(smoothed), smoothed.shape)

    def _get_metadata(self, *args, **kwargs):
        raise NotImplementedError

    def get_parametertree_structure(self):
        visible = {
            k: v for k, v in self.metadata.items()
            if k not in _HIDDEN_METADATA_KEYS
        }
        return dict_to_params("metadata", visible, self.meta_units_fmts)

    def update_metadata_from_changes(self, changes):
        for changed_param, _change_type, new_value in changes:
            self.metadata[changed_param.name()] = new_value

    def update_metadata(self, new_metadata):
        if new_metadata:
            self.metadata.update(new_metadata)

    def takes_metadata(self, key):
        """Whether ``key`` is a geometry value of this reader that can be set
        from a file: not the shape of the image, not a name."""
        if key not in self.metadata or key in _HIDDEN_METADATA_KEYS:
            return False
        return not isinstance(self.metadata[key], str)

    def resolve_saved_metadata(self, values, display_center=None):
        """What ``take_saved_metadata`` would set, as key -> value. Nothing is
        changed.

        ``values`` are geometry values that were saved with a partition (see
        ``reader.metadata.read_saved_metadata``); those of them that this
        reader has are kept, which can be a part.

        ``display_center`` is a beam center given as the point where the
        direct beam meets the detector plane, as an older q-map has it. It
        gives the center of the metadata that puts the beam there, with the
        distance, pixel size and swing angles that hold once ``values`` are
        set: the swing angles of the file if it has them, else the present
        ones.
        """
        taken = {
            key: value for key, value in values.items() if self.takes_metadata(key)
        }
        if display_center:
            meta = {**self.metadata, **taken}
            shift_v, shift_h = compute_display_center(
                (0.0, 0.0),
                meta["detector_distance"],
                meta["pixel_size"],
                meta.get("swing_angle_horizontal", 0),
                meta.get("swing_angle_vertical", 0),
            )
            for key, shift in (("beam_center_x", shift_h), ("beam_center_y", shift_v)):
                if key in display_center and self.takes_metadata(key):
                    taken[key] = display_center[key] - shift
        return taken

    def take_saved_metadata(self, values, origins, display_center=None):
        """Set the geometry values that were saved with a partition: those
        that ``resolve_saved_metadata`` gives. A value that was a default
        there is still one here; the others count as edited.

        Returns the values that were set.
        """
        taken = self.resolve_saved_metadata(values, display_center)
        for key, value in taken.items():
            self.metadata[key] = value
            if key in values and origins.get(key) == "default":
                self.metadata_loaded[key] = value
                self.metadata_defaults.add(key)
        return taken

    def compute_qmap(self):
        # Always derive detector shape from the actual scattering image so that
        # a manually-edited ParameterTree value (detector_shape_x/y) or a
        # stale metadata entry can never produce a qmap whose shape disagrees
        # with data_display and causes a broadcast ValueError.
        self.metadata["detector_shape_x"] = self.shape[1]
        self.metadata["detector_shape_y"] = self.shape[0]
        self.qmap, self.qmap_unit = compute_qmap(self.stype, self.metadata)
        for index, value in enumerate(self.qmap.values()):
            self.data_display[len(DISPLAY_FIELD) + index] = value
        labels = list(DISPLAY_FIELD) + list(self.qmap.keys())
        return self.qmap, self.qmap_unit, labels

    def get_center(self, mode="vh", metadata=None):
        """Where the direct beam meets the detector plane, the shift of the
        swing angles included: the center that is shown. With ``metadata``,
        where it would be if those values were set."""
        if mode not in ("xy", "vh"):
            raise ValueError(f"mode must be 'xy' or 'vh', got {mode!r}")
        meta = self.metadata if metadata is None else {**self.metadata, **metadata}
        display_center = compute_display_center(
            (meta["beam_center_y"], meta["beam_center_x"]),
            meta["detector_distance"],
            meta["pixel_size"],
            meta.get("swing_angle_horizontal", 0),
            meta.get("swing_angle_vertical", 0),
        )
        if mode == "xy":
            return (display_center[1], display_center[0])
        return display_center

    def swapxy(self):
        self.metadata["beam_center_x"], self.metadata["beam_center_y"] = (
            self.metadata["beam_center_y"],
            self.metadata["beam_center_x"],
        )

    def set_center_vh(self, new_center_vh):
        self.metadata["beam_center_y"] = float(new_center_vh[0])
        self.metadata["beam_center_x"] = float(new_center_vh[1])

    def get_coordinates(self, col, row, index):
        shape = self.shape
        if col < 0 or col >= shape[1]:
            return None
        if row < 0 or row >= shape[0]:
            return None

        if self.stype == "Reflection":
            labels = ["phi", "tth", "alpha_f", "qx", "qy", "qz", "qr", "q"]
        else:
            labels = ["phi", "TTH", "qx", "qy", "q"]

        msg = f"xy=[{col:d},{row:d}]  "
        if self.qmap:
            qmap_labels = list(self.qmap.keys())
            begin = len(DISPLAY_FIELD)
            selection = [begin + qmap_labels.index(k) for k in labels]
            selection.append(index)
            labels.append("data")

            values = self.data_display[:, row, col][selection]
            values = [smart_float(v) for v in values]
            for k, v in zip(labels, values):
                if k in ["qx", "qy", "qz", "q", "qr"]:
                    v = f"{v}Å⁻¹"
                elif k in ["tth", "alpha_f", "phi", "TTH"]:
                    v = f"{v}°"
                msg += f"{k}={v}, "

        return msg[:-2]

    def set_preview(self, img):
        self.data_display[DISPLAY_FIELD.index("preview")] = img
