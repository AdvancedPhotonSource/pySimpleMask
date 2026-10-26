# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Callbacks of the shell: the folder browser, loading, the metadata and beam-center tools,
the image and its readout.

The model changes through actions (load, update parameters, mask, partition); each action
writes a new value to the ``VIEW`` store (and to ``META`` when the metadata changed), and
:func:`draw_image` / :func:`fill_metadata` redraw from the model. The figure has one owner,
:func:`draw_image`; the Draw tab patches its shapes and drag mode only.
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile

import numpy as np
from dash import (
    ALL,
    Input,
    Output,
    State,
    callback,
    clientside_callback,
    ctx,
    no_update,
)
from dash.exceptions import PreventUpdate

from pysimplemask.core.raw_frames import count_raw_frames, frame_window, read_raw_frames
from pysimplemask.web import ids
from pysimplemask.web.browse import count_files, list_entries
from pysimplemask.web.figures import (
    DRAGMODES,
    image_figure,
    intensity_limits,
    log_image,
    placeholder_figure,
)
from pysimplemask.web.info import (
    BINARY_CHANNELS,
    INTENSITY_CHANNELS,
    PARTITION_CHANNELS,
    RAWDATA,
    channel_array,
    channel_names,
    channel_options,
    metadata_rows,
    pixel_readout,
    shown_value,
)
from pysimplemask.web.layout import (
    MAX_FILE_ROWS,
    default_save_path,
    file_hint,
    metadata_body,
)
from pysimplemask.web.pixels import add_pixels
from pysimplemask.web.server import model, settings
from pysimplemask.web.state import tick

logger = logging.getLogger(__name__)


def _shown_metadata() -> dict:
    return {row["key"]: shown_value(row["value"], row["decimals"]) for row in metadata_rows(model.dset)}


# ── folder browser ────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.FILE_TABLE, "data"), Output(ids.FILE_HINT, "children"),
          Input(ids.FOLDER, "value"), Input(ids.FILE_FILTER, "value"), Input(ids.FILE_RESCAN, "n_clicks"),
          prevent_initial_call=True)
def list_files(folder, pattern, _rescan):
    """The entries of the folder in the box matching the filter."""
    folder = folder or settings["root"]
    rows = list_entries(folder, pattern or "", limit=MAX_FILE_ROWS)
    shown = sum(1 for r in rows if r["kind"] == "file")
    return rows, file_hint(shown, count_files(folder, pattern or ""))


@callback(Output(ids.FOLDER, "value"), Output(ids.FILE_PATH, "value"), Output(ids.FILE_TABLE, "active_cell"),
          Input(ids.FILE_TABLE, "active_cell"), Input(ids.FOLDER_UP, "n_clicks"),
          State(ids.FILE_TABLE, "data"), State(ids.FOLDER, "value"), prevent_initial_call=True)
def navigate(active_cell, _up, rows, folder):
    """A click on a folder row opens it, on a file row puts its path in the file box; the
    up button opens the parent folder. The clicked cell is released at once."""
    if ctx.triggered_id == ids.FOLDER_UP:
        current = os.path.abspath(folder or settings["root"])
        return os.path.dirname(current) or current, no_update, None
    if not active_cell or rows is None:
        raise PreventUpdate
    try:
        row = rows[active_cell["row"]]
    except (IndexError, KeyError, TypeError):
        raise PreventUpdate from None
    if row.get("kind") in ("dir", "up"):
        return row["id"], no_update, None
    return no_update, row["id"], None


# ── loading ───────────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.ACTIVE, "data"), Output(ids.LOADED, "data"), Output(ids.LOAD_NOTE, "children"),
          Output(ids.STATUS, "children"), Output(ids.FILE_PATH, "value", allow_duplicate=True),
          Input(ids.LOAD, "n_clicks"), Input(ids.UPLOAD, "contents"),
          State(ids.UPLOAD, "filename"), State(ids.FILE_PATH, "value"), State(ids.BEAMLINE, "value"),
          State(ids.BEGIN_IDX, "value"), State(ids.NUM_FRAMES, "value"), State(ids.METADATA_FNAME, "value"),
          prevent_initial_call=True)
def load_file(_load, contents, upload_name, path, beamline, begin_idx, num_frames, metadata_fname):
    """Load the file in the box (or the uploaded file, written to a temporary folder) into
    the model; the ``LOADED`` tick then refills every panel."""
    if ctx.triggered_id == ids.UPLOAD:
        if not contents:
            raise PreventUpdate
        _, b64 = contents.split(",", 1)
        folder = tempfile.mkdtemp(prefix="pysimplemask-upload-")
        path = os.path.join(folder, os.path.basename(upload_name or "upload.h5"))
        with open(path, "wb") as f:
            f.write(base64.b64decode(b64))
    if not path or not str(path).strip():
        return no_update, no_update, "Give the path of a file, or pick one in the table.", no_update, no_update
    path = os.path.abspath(os.path.expanduser(str(path).strip()))
    if not os.path.isfile(path):
        return no_update, no_update, f"Not a file: {path}", no_update, no_update
    kwargs = {"begin_idx": int(begin_idx or 0), "num_frames": int(num_frames if num_frames is not None else -1)}
    if metadata_fname and str(metadata_fname).strip():
        kwargs["metadata_fname"] = str(metadata_fname).strip()
    try:
        ok = model.read_data(path, beamline=beamline or "APS_8IDI", **kwargs)
    except Exception as exc:
        logger.exception("failed to load %s", path)
        return no_update, no_update, f"Could not load {os.path.basename(path)}: {exc}", no_update, no_update
    if not ok:
        return no_update, no_update, f"Could not load {os.path.basename(path)} (see the server log).", no_update, no_update
    h, w = model.shape
    name = os.path.basename(path)
    return path, tick(), "", f"{name}  ·  {w} × {h} px", path


@callback(Output(ids.CHANNEL, "options"), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.FRAME, "max"), Output(ids.FRAME, "value"), Output(ids.FRAME_AVG, "max"), Output(ids.FRAME_AVG, "value"),
          Output(ids.PIXELS, "data", allow_duplicate=True), Output(ids.EVALUATED, "data", allow_duplicate=True),
          Output(ids.SAVE_PATH, "value"),
          Output(ids.PARAM_MAP, "options"), Output(ids.PARAM_MAP, "value"),
          Output(ids.GEN_MAP0, "options"), Output(ids.GEN_MAP0, "value"),
          Output(ids.GEN_MAP1, "options"), Output(ids.GEN_MAP1, "value"),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True),
          Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.META, "data", allow_duplicate=True),
          Input(ids.LOADED, "data"), State(ids.ACTIVE, "data"), prevent_initial_call=True)
def after_load(_loaded, active):
    """Refill the panels from the freshly loaded model: channels, raw frames, geometry maps,
    output path; forget the previous file's pixel list and evaluated mask."""
    if not model.is_ready():
        raise PreventUpdate
    frames = count_raw_frames(active) if active else 0
    maps = list(model.qmap.keys())
    options = [{"label": m, "value": m} for m in maps]
    return (channel_options(model, frames), "scattering * mask",
            max(frames - 1, 0), 0, max(frames, 1), 1,
            [], None, default_save_path(model, settings),
            options, maps[0] if maps else None, options, maps[0] if maps else None,
            options, maps[1] if len(maps) > 1 else None,
            "", tick(), tick())


# ── metadata and beam center ──────────────────────────────────────────────────────────────────────

@callback(Output(ids.META_CARD, "children"), Output(ids.META_SHOWN, "data"), Input(ids.META, "data"),
          prevent_initial_call=True)
def fill_metadata(_meta):
    """The metadata fields from the model (after a load, a center move, an update)."""
    if not model.is_ready():
        return metadata_body(model), {}
    return metadata_body(model), _shown_metadata()


# the Update-parameters button stands out while a field differs from the value it was filled with
clientside_callback(
    """function (values, fields, shown) {
        shown = shown || {};
        var changed = false;
        for (var i = 0; i < values.length; i++) {
            var key = fields[i].key, value = values[i];
            if (value === null || value === undefined || value === "") { continue; }
            if (!(key in shown) || Number(value) !== Number(shown[key])) { changed = true; break; }
        }
        return changed ? "button primary" : "button";
    }""",
    Output(ids.UPDATE_PARAMS, "className"),
    Input({"type": ids.META_FIELD, "key": ALL}, "value"), State({"type": ids.META_FIELD, "key": ALL}, "id"),
    State(ids.META_SHOWN, "data"))


@callback(Output(ids.META, "data", allow_duplicate=True), Output(ids.VIEW, "data", allow_duplicate=True),
          Output(ids.META_NOTE, "children"),
          Input(ids.UPDATE_PARAMS, "n_clicks"),
          State({"type": ids.META_FIELD, "key": ALL}, "value"), State({"type": ids.META_FIELD, "key": ALL}, "id"),
          prevent_initial_call=True)
def update_parameters(_n, values, fields):
    """Recompute the geometry from the fields (and a computed partition with it)."""
    if not model.is_ready():
        return no_update, no_update, "Load a file first."
    new_meta = {f["key"]: float(v) for f, v in zip(fields, values) if v is not None and v != ""}
    try:
        model.update_parameters(new_meta)
    except Exception as exc:
        logger.exception("update_parameters failed")
        return no_update, no_update, f"Could not update: {exc}"
    return tick(), tick(), "Geometry updated from the fields."


@callback(Output(ids.META, "data", allow_duplicate=True), Output(ids.VIEW, "data", allow_duplicate=True),
          Output(ids.META_NOTE, "children", allow_duplicate=True),
          Input(ids.FIND_CENTER, "n_clicks"), Input(ids.GOTO_MAX, "n_clicks"), Input(ids.SWAP_XY, "n_clicks"),
          State(ids.BEAMSTOP, "value"), prevent_initial_call=True)
def beam_center(_find, _max, _swap, beamstop):
    """Find center (cross-correlation, with an optional beamstop mask), go to the brightest
    pixel, or swap X and Y; the geometry follows."""
    if not model.is_ready():
        return no_update, no_update, "Load a file first."
    before = model.get_center("vh")
    try:
        if ctx.triggered_id == ids.FIND_CENTER:
            diameter = int(beamstop or 0)
            center = model.find_center(beamstop_diameter=diameter)
            if center is None:
                return no_update, no_update, "Find center failed."
            model.dset.set_center_vh(center)
            what = "Center found"
            if diameter > 0:
                what += f" and a {diameter} px beamstop masked"
        elif ctx.triggered_id == ids.GOTO_MAX:
            model.goto_max()
            what = "Center put on the brightest pixel"
        else:
            model.dset.swapxy()
            what = "X and Y swapped"
        model.update_parameters()
    except Exception as exc:
        logger.exception("beam center action failed")
        return no_update, no_update, f"Failed: {exc}"
    after = model.get_center("vh")
    return tick(), tick(), (f"{what}: (row, col) ({before[0]:.2f}, {before[1]:.2f}) → "
                            f"({after[0]:.2f}, {after[1]:.2f}).")


@callback(Output(ids.META, "data", allow_duplicate=True), Output(ids.VIEW, "data", allow_duplicate=True),
          Output(ids.META_NOTE, "children", allow_duplicate=True), Output(ids.PIXELS, "data", allow_duplicate=True),
          Input(ids.IMAGE, "clickData"),
          State(ids.PICK, "value"), State(ids.PIXELS, "data"), State(ids.PIXEL_SIMILAR, "value"),
          State(ids.PIXEL_RADIUS, "value"), State(ids.PIXEL_VARIATION, "value"), prevent_initial_call=True)
def on_click(click, pick, pixels, similar, radius, variation):
    """A click on the image in the "set center" mode moves the beam center there; in the
    "add pixel" mode it adds the pixel (and its neighbors of similar intensity, when asked)
    to the Manual tab's list."""
    if not click or pick in (None, "none") or not model.is_ready() or not click.get("points"):
        raise PreventUpdate
    point = click["points"][0]
    if "x" not in point or "y" not in point:
        raise PreventUpdate
    col, row = round(float(point["x"])), round(float(point["y"]))
    h, w = model.shape
    if not (0 <= col < w and 0 <= row < h):
        raise PreventUpdate
    if pick == "center":
        model.dset.set_center_vh((row, col))
        model.update_parameters()
        return tick(), tick(), f"Beam center set to (row, col) ({row}, {col}).", no_update
    if "similar" in (similar or []):
        pos = model.get_pts_with_similar_intensity(cen=(row, col), radius=float(radius or 50),
                                                   variation=float(variation or 50))
        new = [[int(x), int(y)] for x, y in np.asarray(pos).reshape(-1, 2)]
    else:
        new = [[col, row]]
    return no_update, no_update, no_update, add_pixels(pixels, new)


# ── the image ─────────────────────────────────────────────────────────────────────────────────────

def _channel_image(channel: str, scale: str, contrast, frame, frame_avg, active):
    """``(array, (vmin, vmax), label)`` of a display channel for the current scale and contrast."""
    if channel == RAWDATA:
        total = count_raw_frames(active) if active else 0
        if total <= 0:
            return None
        start, end = frame_window(frame or 0, frame_avg or 1, total)
        arr = read_raw_frames(active, start, end)
        label = f"frames {start}–{end - 1}" if end - start > 1 else f"frame {start}"
        if scale == "log":
            arr = log_image(arr)
            label = "log<sub>10</sub> I, " + label
        return arr, intensity_limits(arr, contrast), label
    if channel in INTENSITY_CHANNELS:
        mask = model.mask if channel == "scattering * mask" else None
        arr = model.dset.get_scat_with_mask(mask, mode="log" if scale == "log" else "linear")
        return arr, intensity_limits(arr, contrast), "log<sub>10</sub> I" if scale == "log" else "I"
    arr = channel_array(model, channel)
    if arr is None:
        return None
    if channel in BINARY_CHANNELS:
        return arr, (0.0, 1.0), "keep"
    if channel in PARTITION_CHANNELS:
        return arr, (0.0, max(float(np.nanmax(arr)), 1.0)), "bin"
    unit = (model.qmap_unit or {}).get(channel, "")
    finite = arr[np.isfinite(arr)]
    limits = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if not limits[1] > limits[0]:
        limits = (limits[0], limits[0] + 1.0)
    return arr, limits, f"{channel} ({unit})" if unit else channel


@callback(Output(ids.IMAGE, "figure"), Output(ids.FRAME_BOX, "style"), Output(ids.FRAME_TOTAL, "children"),
          Input(ids.VIEW, "data"), Input(ids.CHANNEL, "value"), Input(ids.COLORMAP, "value"), Input(ids.SCALE, "value"),
          Input(ids.CONTRAST, "value"), Input(ids.SHOW_CENTER, "value"), Input(ids.FRAME, "value"),
          Input(ids.FRAME_AVG, "value"),
          State(ids.DRAW_TABLE, "data"), State(ids.DRAW_SHAPE, "value"), State(ids.DRAW_MODE, "value"),
          State(ids.ACTIVE, "data"))
def draw_image(_view, channel, colormap, scale, contrast, show_center, frame, frame_avg, rows, draw_shape, draw_mode,
               active):
    """The detector image of the channel chosen, with the crosshair and the drawn shapes."""
    from pysimplemask.web.shapes import layout_shapes

    frame_style = {"display": "flex" if channel == RAWDATA else "none"}
    total = no_update
    if channel == RAWDATA and active:
        total = f"of {max(1, count_raw_frames(active) // max(1, int(frame_avg or 1)))}"
    if not model.is_ready():
        return placeholder_figure("Load a file on the left."), frame_style, total
    if channel not in channel_names(model) and channel != RAWDATA:
        channel = "scattering * mask"
    try:
        packed = _channel_image(channel, scale, contrast, frame, frame_avg, active)
    except Exception as exc:
        logger.exception("cannot draw channel %s", channel)
        return placeholder_figure(f"Cannot show {channel}: {exc}"), frame_style, total
    if packed is None:
        return placeholder_figure(f"No {channel} to show."), frame_style, total
    arr, limits, label = packed
    center = model.get_center("vh") if "center" in (show_center or []) else None
    fig = image_figure(arr, colormap=colormap or "viridis", limits=limits, center_vh=center, label=label,
                       shapes=layout_shapes(rows or []), dragmode=DRAGMODES.get(draw_shape or "off", "pan"),
                       newshape_mode=draw_mode or "exclusive", uirevision=f"{active}:{model.shape}")
    return fig, frame_style, total


@callback(Output(ids.READOUT, "children"), Input(ids.IMAGE, "hoverData"), State(ids.CHANNEL, "value"),
          prevent_initial_call=True)
def readout(hover, channel):
    if not hover or not model.is_ready() or not hover.get("points"):
        raise PreventUpdate
    point = hover["points"][0]
    if "x" not in point or "y" not in point:
        raise PreventUpdate
    text = pixel_readout(model, round(float(point["x"])), round(float(point["y"])), channel)
    if not text:
        raise PreventUpdate
    return text
