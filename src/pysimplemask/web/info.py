# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""What the data column and the readout show of the model: the metadata as rows of
fields, the display channels, and the values under the cursor."""

from __future__ import annotations

import re

import numpy as np

from pysimplemask.core.reader.base_reader import _HIDDEN_METADATA_KEYS, DISPLAY_FIELD

RAWDATA = "rawdata"                      # the channel of the raw-frame browser
INTENSITY_CHANNELS = ("scattering", "scattering * mask", RAWDATA)
BINARY_CHANNELS = ("mask", "preview")
PARTITION_CHANNELS = ("dqmap_partition", "sqmap_partition")
_ANGLE_UNITS = ("degree", "deg")


def metadata_rows(dset) -> list[dict]:
    """The editable metadata of ``dset`` as ``{"key", "label", "value", "unit", "decimals"}``
    rows, in the reader's order, without the keys derived from the image shape."""
    rows = []
    formats = getattr(dset, "meta_units_fmts", None) or {}
    for key, value in (dset.metadata or {}).items():
        if key in _HIDDEN_METADATA_KEYS or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        unit, decimals = "", 6
        if key in formats:
            _, unit, fmt = formats[key]
            match = re.search(r"%\.(\d+)f", fmt)
            if match:
                decimals = int(match.group(1))
        rows.append({"key": key, "label": key.replace("_", " "), "value": float(value), "unit": unit,
                     "decimals": decimals})
    return rows


def shown_value(value, decimals: int = 6):
    """A metadata value as its field shows it."""
    return None if value is None else round(float(value), int(decimals))


def changed_metadata(values: dict, shown: dict | None) -> dict:
    """The metadata fields whose typed value differs from the value they were filled with."""
    shown = shown or {}
    out = {}
    for key, value in values.items():
        if value is None:
            continue
        if key not in shown or float(value) != float(shown[key]):
            out[key] = float(value)
    return out


def channel_names(model) -> list[str]:
    """The display channels: the model's image channels, its geometry maps, and the raw
    frames of the file (``rawdata``) when the file has several."""
    names = list(DISPLAY_FIELD)
    if model.is_ready() and model.qmap:
        names += list(model.qmap.keys())
    return names


def channel_options(model, raw_frames: int = 0) -> list[dict]:
    options = [{"label": name, "value": name} for name in channel_names(model)]
    options.append({"label": "raw frames", "value": RAWDATA, "disabled": raw_frames <= 0})
    return options


def channel_array(model, channel: str) -> np.ndarray | None:
    """The 2-D array of a display channel other than the intensity ones (those are
    computed from the scattering image and the mask for the display scale)."""
    names = channel_names(model)
    if channel not in names:
        return None
    return model.dset.data_display[names.index(channel)]


def _fmt(value) -> str:
    if value == 0 or 1e-2 <= abs(value) < 1e3:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:.4e}"


def pixel_readout(model, col: int, row: int, channel: str | None = None, frame=None) -> str:
    """One line on the pixel ``(col, row)``: its intensity (of the raw ``frame`` when given),
    whether it is masked, the partition bins, and the geometry maps there."""
    if not model.is_ready():
        return ""
    h, w = model.shape
    if not (0 <= col < w and 0 <= row < h):
        return ""
    parts = [f"x {col}, y {row}"]
    if frame is not None:
        parts.append(f"frame I {_fmt(float(frame[row, col]))}")
    parts.append(f"I {_fmt(float(model.dset.scat[row, col]))}")
    if model.mask is not None and not model.mask[row, col]:
        parts.append("masked")
    if model.new_partition is not None:
        d = int(model.new_partition["dynamic_roi_map"][row, col])
        s = int(model.new_partition["static_roi_map"][row, col])
        parts.append(f"dyn {d}, stat {s}")
    if channel in ("preview",):
        kept = bool(channel_array(model, "preview")[row, col])
        parts.append("preview keep" if kept else "preview mask")
    qmap, units = model.qmap or {}, model.qmap_unit or {}
    if getattr(model.dset, "stype", "") == "Reflection":
        labels = ["phi", "tth", "alpha_f", "qx", "qy", "qz", "qr", "q"]
    else:
        labels = ["phi", "TTH", "qx", "qy", "q"]
    for name in labels:
        if name not in qmap:
            continue
        value = float(qmap[name][row, col])
        unit = str(units.get(name, ""))
        if unit in _ANGLE_UNITS:
            parts.append(f"{name} {_fmt(value)}°")
        elif unit:
            parts.append(f"{name} {_fmt(value)} {unit}")
        else:
            parts.append(f"{name} {_fmt(value)}")
    return "  ·  ".join(parts)
