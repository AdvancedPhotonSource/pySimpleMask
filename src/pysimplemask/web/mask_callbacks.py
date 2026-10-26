# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Callbacks of the Mask card: the shared Evaluate / Apply / Undo / Redo / Reset bar
(dispatching on the active tab, as the Qt GUI does) and the controls of the six tabs."""

from __future__ import annotations

import base64
import json
import logging
import os

import numpy as np
from dash import Input, Output, Patch, State, callback, ctx, dcc, no_update
from dash.exceptions import PreventUpdate
from scipy import ndimage

from pysimplemask.core.io import find_hdf_datasets_matching_shape
from pysimplemask.web import ids
from pysimplemask.web.figures import (
    DRAGMODES,
    SHAPE_STYLE,
    outlier_figure,
)
from pysimplemask.web.mask_layout import (
    MASK_TAB_TARGETS,
    OUTLIER_INFO,
    OUTLIER_NUM_DEFAULTS,
    OUTLIER_NUM_LABELS,
    THRESHOLD_PRESETS,
)
from pysimplemask.web.pixels import (
    add_pixels,
    parse_pixel_file,
    parse_pixel_text,
    pixel_list_text,
    pixels_to_zero_loc,
)
from pysimplemask.web.server import model
from pysimplemask.web.shapes import (
    layout_shapes,
    renumber,
    rows_after_relayout,
    rows_to_rois,
)
from pysimplemask.web.state import tick

logger = logging.getLogger(__name__)

_ANGLE_MAPS = {"phi", "chi", "alpha"}
_PREFERRED_KEYS = ("/qmap/mask", "/xpcs/qmap/mask")
_MORPHOLOGY = {ids.MORPH_ERODE: ("erode", ndimage.binary_erosion), ids.MORPH_DILATE: ("dilate", ndimage.binary_dilation),
               ids.MORPH_OPEN: ("open", ndimage.binary_opening), ids.MORPH_CLOSE: ("close", ndimage.binary_closing)}


def mask_summary() -> str:
    """How much of the image the working mask keeps."""
    if not model.is_ready() or model.mask is None:
        return ""
    bad = int(model.mask.size - model.mask.sum())
    return f"Working mask: {bad} px masked ({bad / model.mask.size * 100:.3f}%)."


# ── evaluate / apply / history ────────────────────────────────────────────────────────────────────

def constraints_from_rows(rows) -> list:
    """The Parametrize rows as the ``[map, logic, unit, begin, end]`` constraints of the engine."""
    out = []
    for row in rows or []:
        if row.get("map") is None or row.get("begin") is None or row.get("end") is None:
            continue
        begin, end = float(row["begin"]), float(row["end"])
        if begin > end:
            begin, end = end, begin
        out.append([row["map"], row.get("logic") or "AND", row.get("unit") or "", begin, end])
    return out


def outlier_profiles(target, method, cutoff, num):
    """Run an outlier evaluation: ``(saxs1d, zero_loc, x_label)``."""
    cutoff = float(cutoff) if cutoff is not None else 3.0
    num = int(num) if num else OUTLIER_NUM_DEFAULTS.get(target, 180)
    method = method or "percentile"
    if target == "boxes":
        saxs1d, zero_loc = model.compute_adjacent_saxs1d(method=method, cutoff=cutoff, box_size=num)
        return saxs1d, zero_loc, "box index (brightest first)"
    saxs1d, zero_loc = model.compute_saxs1d(method=method, cutoff=cutoff, num=num)
    return saxs1d, zero_loc, "q (Å⁻¹)"


def evaluate_tab(tab, *, maskfile, maskfile_key, blemish, blemish_key, low_on, low, high_on, high, rows, pixels,
                 outlier, constraints):
    """Evaluate the mask of ``tab`` on the model; ``(message, outlier figure or None)``."""
    messages = []
    figure = None
    if tab == "files":
        for target, path, key in (("mask_blemish", blemish, blemish_key), ("mask_file", maskfile, maskfile_key)):
            if not path or not str(path).strip():
                continue
            path = os.path.expanduser(str(path).strip())
            if not os.path.isfile(path):
                raise ValueError(f"not a file: {path}")
            messages.append(model.mask_evaluate(target, fname=path, key=key))
        if not messages:
            raise ValueError("give a mask file or a blemish file")
    elif tab == "draw":
        rois = rows_to_rois(rows or [])
        if not rois:
            raise ValueError("draw a shape on the image first")
        model.set_draw_rois(rois)
        messages.append(model.evaluate_draw())
    elif tab == "threshold":
        messages.append(model.mask_evaluate(
            "mask_threshold", low=float(low) if low is not None else 0.0,
            high=float(high) if high is not None else 1e8, low_enable=bool(low_on), high_enable=bool(high_on)))
    elif tab == "manual":
        if not pixels:
            raise ValueError("the pixel list is empty")
        messages.append(model.mask_evaluate("mask_list", zero_loc=pixels_to_zero_loc(pixels)))
    elif tab == "outlier":
        saxs1d, zero_loc, x_label = outlier_profiles(*outlier)
        messages.append(model.mask_evaluate("mask_outlier", zero_loc=zero_loc))
        figure = outlier_figure(saxs1d, x_label)
    elif tab == "parametrize":
        rows_ = constraints_from_rows(constraints)
        if not rows_:
            raise ValueError("add at least one constraint row")
        messages.append(model.mask_evaluate("mask_parameter", constraints=rows_))
    else:
        raise ValueError(f"unknown tab {tab!r}")
    return "; ".join(str(m) for m in messages if m), figure


@callback(Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True), Output(ids.EVALUATED, "data", allow_duplicate=True),
          Output(ids.OUTLIER_GRAPH, "figure", allow_duplicate=True),
          Input(ids.MASK_EVALUATE, "n_clicks"),
          State(ids.MASK_TABS, "value"),
          State(ids.MASKFILE_PATH, "value"), State(ids.MASKFILE_KEY, "value"),
          State(ids.BLEMISH_PATH, "value"), State(ids.BLEMISH_KEY, "value"),
          State(ids.THRESH_LOW_ON, "value"), State(ids.THRESH_LOW, "value"),
          State(ids.THRESH_HIGH_ON, "value"), State(ids.THRESH_HIGH, "value"),
          State(ids.DRAW_TABLE, "data"), State(ids.PIXELS, "data"),
          State(ids.OUTLIER_TARGET, "value"), State(ids.OUTLIER_METHOD, "value"), State(ids.OUTLIER_CUTOFF, "value"),
          State(ids.OUTLIER_NUM, "value"), State(ids.PARAM_TABLE, "data"), prevent_initial_call=True)
def mask_evaluate(_n, tab, maskfile, maskfile_key, blemish, blemish_key, low_on, low, high_on, high, rows, pixels,
                  outlier_target, outlier_method, outlier_cutoff, outlier_num, constraints):
    """Evaluate the active tab's mask and show it as the preview channel."""
    if not model.is_ready():
        return no_update, no_update, "Load a file first.", no_update, no_update
    try:
        message, figure = evaluate_tab(
            tab, maskfile=maskfile, maskfile_key=maskfile_key, blemish=blemish, blemish_key=blemish_key,
            low_on=low_on, low=low, high_on=high_on, high=high, rows=rows, pixels=pixels,
            outlier=(outlier_target, outlier_method, outlier_cutoff, outlier_num), constraints=constraints)
    except Exception as exc:
        logger.exception("mask evaluate failed")
        return no_update, no_update, f"Could not evaluate: {exc}", None, no_update
    return tick(), "preview", f"Evaluated — {message}. Apply to combine it into the working mask.", tab, \
        figure if figure is not None else no_update


@callback(Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True), Output(ids.EVALUATED, "data", allow_duplicate=True),
          Output(ids.PIXELS, "data", allow_duplicate=True), Output(ids.OUTLIER_GRAPH, "figure", allow_duplicate=True),
          Input(ids.MASK_APPLY, "n_clicks"), State(ids.EVALUATED, "data"),
          State(ids.OUTLIER_TARGET, "value"), State(ids.OUTLIER_METHOD, "value"), State(ids.OUTLIER_CUTOFF, "value"),
          State(ids.OUTLIER_NUM, "value"), prevent_initial_call=True)
def mask_apply(_n, evaluated, outlier_target, outlier_method, outlier_cutoff, outlier_num):
    """Combine the evaluated mask into the working mask. The Manual tab's list is emptied;
    the Outlier tab's profiles are recomputed on the new mask."""
    if not model.is_ready():
        return no_update, no_update, "Load a file first.", no_update, no_update, no_update
    if not evaluated:
        return no_update, no_update, "Evaluate a mask first.", no_update, no_update, no_update
    pixels, figure = no_update, no_update
    try:
        for target in MASK_TAB_TARGETS[evaluated]:
            model.mask_apply(target)
        if evaluated == "manual":
            pixels = []
        elif evaluated == "outlier":
            saxs1d, zero_loc, x_label = outlier_profiles(outlier_target, outlier_method, outlier_cutoff, outlier_num)
            model.mask_evaluate("mask_outlier", zero_loc=zero_loc)
            figure = outlier_figure(saxs1d, x_label)
    except Exception as exc:
        logger.exception("mask apply failed")
        return no_update, no_update, f"Could not apply: {exc}", no_update, no_update, no_update
    return tick(), "scattering * mask", f"Applied the {evaluated} mask. {mask_summary()}", None, pixels, figure


@callback(Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True), Output(ids.EVALUATED, "data", allow_duplicate=True),
          Input(ids.MASK_UNDO, "n_clicks"), Input(ids.MASK_REDO, "n_clicks"), Input(ids.MASK_RESET, "n_clicks"),
          prevent_initial_call=True)
def mask_history(_undo, _redo, _reset):
    if not model.is_ready():
        return no_update, no_update, "Load a file first.", no_update
    action = {ids.MASK_UNDO: "undo", ids.MASK_REDO: "redo", ids.MASK_RESET: "reset"}[ctx.triggered_id]
    model.mask_action(action)
    return tick(), "mask", f"Mask {action}. {mask_summary()}", None


@callback(Output(ids.MASK_APPLY, "disabled"), Output(ids.MASK_APPLY, "className"), Output(ids.MASK_EVALUATE, "className"),
          Input(ids.EVALUATED, "data"))
def apply_state(evaluated):
    """Apply stands out once a mask was evaluated; Evaluate before."""
    ready = bool(evaluated)
    return (not ready, "button small primary" if ready else "button small",
            "button small" if ready else "button small primary")


# ── Files tab ─────────────────────────────────────────────────────────────────────────────────────

def dataset_keys(path) -> tuple[list, str | None, bool]:
    """``(options, value, disabled)`` of the dataset dropdown for a mask file path."""
    if not path or not str(path).strip() or not model.is_ready():
        return [], None, True
    path = os.path.expanduser(str(path).strip())
    if path.lower().endswith((".tif", ".tiff")) or not os.path.isfile(path):
        return [], None, True
    try:
        keys = find_hdf_datasets_matching_shape(path, model.shape)
    except Exception:
        logger.warning("cannot list the datasets of %s", path, exc_info=True)
        keys = []
    value = next((k for k in _PREFERRED_KEYS if k in keys), keys[0] if keys else None)
    return [{"label": k, "value": k} for k in keys], value, not keys


@callback(Output(ids.MASKFILE_KEY, "options"), Output(ids.MASKFILE_KEY, "value"), Output(ids.MASKFILE_KEY, "disabled"),
          Output(ids.BLEMISH_KEY, "options"), Output(ids.BLEMISH_KEY, "value"), Output(ids.BLEMISH_KEY, "disabled"),
          Input(ids.MASKFILE_PATH, "value"), Input(ids.BLEMISH_PATH, "value"), Input(ids.LOADED, "data"))
def mask_file_keys(maskfile, blemish, _loaded):
    """The datasets of the image's shape in each mask file, /qmap/mask first when present
    (listed again after a load, since the image's shape may have changed)."""
    return (*dataset_keys(maskfile), *dataset_keys(blemish))


# ── Draw tab ──────────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.DRAW_TABLE, "data"),
          Input(ids.IMAGE, "relayoutData"), Input(ids.DRAW_TABLE, "data"), Input(ids.DRAW_CLEAR, "n_clicks"),
          Input(ids.LOADED, "data"), State(ids.DRAW_MODE, "value"), prevent_initial_call=True)
def edit_shapes(relayout, rows, _clear, _loaded, mode):
    """The shape rows after a drawing action on the image (a new, moved, resized or erased
    shape), an edit of the table (a mode changed, a row deleted: the groups are renumbered),
    Remove all, or a new file (the shapes belonged to the previous one)."""
    trigger = ctx.triggered_id
    if trigger in (ids.DRAW_CLEAR, ids.LOADED):
        return [] if rows else no_update
    if trigger == ids.DRAW_TABLE:
        out = renumber(rows or [])
        if out == list(rows or []):
            raise PreventUpdate
        return out
    out = rows_after_relayout(relayout, rows or [], mode or "exclusive")
    if out is None:
        raise PreventUpdate
    return out


@callback(Output(ids.IMAGE, "figure", allow_duplicate=True), Input(ids.DRAW_TABLE, "data"), prevent_initial_call=True)
def draw_shapes(rows):
    patch = Patch()
    patch["layout"]["shapes"] = layout_shapes(rows or [])
    return patch


@callback(Output(ids.IMAGE, "figure", allow_duplicate=True), Input(ids.DRAW_SHAPE, "value"), Input(ids.DRAW_MODE, "value"),
          prevent_initial_call=True)
def set_dragmode(shape, mode):
    """The drag mode of the image follows the shape chosen; the next shape takes the mode's color."""
    patch = Patch()
    patch["layout"]["dragmode"] = DRAGMODES.get(shape or "off", "pan")
    patch["layout"]["newshape"] = dict(line=SHAPE_STYLE.get(mode or "exclusive"), fillcolor="rgba(255,255,255,0.06)")
    return patch


# ── Threshold tab ─────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.THRESH_LOW, "value"), Output(ids.THRESH_HIGH, "value"),
          Input(ids.THRESH_LOW_PRESET, "value"), Input(ids.THRESH_HIGH_PRESET, "value"), prevent_initial_call=True)
def threshold_presets(low_preset, high_preset):
    key = low_preset if ctx.triggered_id == ids.THRESH_LOW_PRESET else high_preset
    value = THRESHOLD_PRESETS.get(key)
    if value is None:
        raise PreventUpdate
    return (value, no_update) if ctx.triggered_id == ids.THRESH_LOW_PRESET else (no_update, value)


@callback(Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True), Output(ids.EVALUATED, "data", allow_duplicate=True),
          Input(ids.MORPH_ERODE, "n_clicks"), Input(ids.MORPH_DILATE, "n_clicks"), Input(ids.MORPH_OPEN, "n_clicks"),
          Input(ids.MORPH_CLOSE, "n_clicks"), prevent_initial_call=True)
def morphology(_e, _d, _o, _c):
    """Erode, dilate, open or close the evaluated threshold candidate (not the working mask,
    so the change still goes through Apply and can be undone)."""
    if not model.is_ready():
        return no_update, no_update, "Load a file first.", no_update
    name, op = _MORPHOLOGY[ctx.triggered_id]
    worker = model.mask_kernel.workers["mask_threshold"]
    if worker.zero_loc is None:
        return no_update, no_update, "Evaluate the threshold first.", no_update
    masked = op(~worker.get_mask()).astype(bool)       # the ops act on the masked region, as in the Qt GUI
    worker.zero_loc = np.array(np.nonzero(masked))
    model.dset.set_preview(worker.get_mask())
    return tick(), "preview", f"Threshold candidate after {name}: {worker.describe()}.", "threshold"


# ── Manual tab ────────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.PIXELS, "data", allow_duplicate=True), Output(ids.PIXEL_TEXT, "value"),
          Output(ids.MASK_STATUS, "children", allow_duplicate=True),
          Input(ids.PIXEL_ADD, "n_clicks"), Input(ids.PIXEL_UPLOAD, "contents"), Input(ids.PIXEL_CLEAR, "n_clicks"),
          State(ids.PIXEL_UPLOAD, "filename"), State(ids.PIXEL_TEXT, "value"), State(ids.PIXEL_OPTIONS, "value"),
          State(ids.PIXELS, "data"), prevent_initial_call=True)
def edit_pixels(_add, contents, _clear, filename, text, options, pixels):
    options = options or []
    rowcol, one_based = "rowcol" in options, "onebased" in options
    if ctx.triggered_id == ids.PIXEL_CLEAR:
        return [], no_update, no_update
    try:
        if ctx.triggered_id == ids.PIXEL_UPLOAD:
            if not contents:
                raise PreventUpdate
            _, b64 = contents.split(",", 1)
            new = parse_pixel_file(filename or "", base64.b64decode(b64), rowcol=rowcol, one_based=one_based)
            return add_pixels(pixels, new), no_update, f"{len(new)} pixels read from {filename}."
        new = parse_pixel_text(text or "", rowcol=rowcol, one_based=one_based)
    except PreventUpdate:
        raise
    except Exception as exc:
        logger.warning("cannot read the pixel list", exc_info=True)
        return no_update, no_update, f"Could not read the pixels: {exc}"
    if not new:
        return no_update, no_update, "No pixel pairs found in the text."
    return add_pixels(pixels, new), "", no_update


@callback(Output(ids.PIXEL_COUNT, "children"), Output(ids.PIXEL_LIST, "children"), Input(ids.PIXELS, "data"))
def show_pixels(pixels):
    n = len(pixels or [])
    return (f"{n} pixel{'s' if n != 1 else ''} in the list (x, y)." if n else "No pixels in the list.",
            pixel_list_text(pixels))


# ── Outlier tab ───────────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.OUTLIER_NUM_LABEL, "children"), Output(ids.OUTLIER_NUM, "value"), Output("outlier-info", "children"),
          Input(ids.OUTLIER_TARGET, "value"), Input(ids.OUTLIER_METHOD, "value"), prevent_initial_call=True)
def outlier_controls(target, method):
    target = target or "rings"
    info = OUTLIER_INFO.get((target, method or "percentile"), "")
    if ctx.triggered_id == ids.OUTLIER_TARGET:
        return OUTLIER_NUM_LABELS[target], OUTLIER_NUM_DEFAULTS[target], info
    return no_update, no_update, info


# ── Parametrize tab ───────────────────────────────────────────────────────────────────────────────

@callback(Output(ids.PARAM_RANGE, "children"), Output(ids.PARAM_BEGIN, "value"), Output(ids.PARAM_END, "value"),
          Input(ids.PARAM_MAP, "value"), Input(ids.LOADED, "data"))
def param_range(name, _loaded):
    """The range of the chosen map over the unmasked pixels, as the row's default."""
    if not model.is_ready() or not name or name not in (model.qmap or {}):
        return "", no_update, no_update
    xmap = model.qmap[name]
    mask = model.mask
    valid = xmap[mask] if mask is not None and mask.any() else xmap
    vmin, vmax = float(np.nanmin(valid)), float(np.nanmax(valid))
    unit = (model.qmap_unit or {}).get(name, "")
    return f"{name} spans {vmin:.7g} to {vmax:.7g} {unit} over the unmasked pixels.", round(vmin, 7), round(vmax, 7)


def _renumber_constraints(rows) -> list:
    out = []
    for i, row in enumerate(rows or []):
        row = dict(row)
        row["group"] = i + 1
        out.append(row)
    return out


@callback(Output(ids.PARAM_TABLE, "data"), Output(ids.MASK_STATUS, "children", allow_duplicate=True),
          Input(ids.PARAM_ADD, "n_clicks"), Input(ids.PARAM_UPLOAD, "contents"), Input(ids.PARAM_CLEAR, "n_clicks"),
          Input(ids.PARAM_TABLE, "data"),
          State(ids.PARAM_UPLOAD, "filename"), State(ids.PARAM_MAP, "value"), State(ids.PARAM_BEGIN, "value"),
          State(ids.PARAM_END, "value"), State(ids.PARAM_LOGIC, "value"), prevent_initial_call=True)
def edit_constraints(_add, contents, _clear, rows, filename, name, begin, end, logic):
    """Add a row from the fields, load rows from a JSON file (the Qt GUI's format: a list of
    ``[map, logic, unit, begin, end]``), clear, or renumber after a row was deleted."""
    rows = list(rows or [])
    trigger = ctx.triggered_id
    if trigger == ids.PARAM_CLEAR:
        return [], no_update
    if trigger == ids.PARAM_TABLE:
        out = _renumber_constraints(rows)
        if out == rows:
            raise PreventUpdate
        return out, no_update
    if trigger == ids.PARAM_UPLOAD:
        if not contents:
            raise PreventUpdate
        try:
            _, b64 = contents.split(",", 1)
            loaded = json.loads(base64.b64decode(b64).decode("utf-8"))
            new = [{"map": r[0], "logic": r[1], "unit": r[2], "begin": float(r[3]), "end": float(r[4])} for r in loaded]
        except Exception as exc:
            logger.warning("cannot read the constraints of %s", filename, exc_info=True)
            return no_update, f"Could not read {filename}: {exc}"
        return _renumber_constraints(new), f"{len(new)} constraint rows loaded from {filename}."
    if not model.is_ready():
        return no_update, "Load a file first."
    if not name or begin is None or end is None:
        return no_update, "Choose a map and give both ends of its range."
    begin, end = float(begin), float(end)
    if begin > end:
        begin, end = end, begin
    unit = (model.qmap_unit or {}).get(name, "deg" if name in _ANGLE_MAPS else "")
    rows.append({"map": name, "logic": logic or "AND", "unit": unit, "begin": begin, "end": end})
    return _renumber_constraints(rows), no_update


@callback(Output(ids.PARAM_DOWNLOAD, "data"), Input(ids.PARAM_SAVE, "n_clicks"), State(ids.PARAM_TABLE, "data"),
          prevent_initial_call=True)
def save_constraints(_n, rows):
    constraints = constraints_from_rows(rows)
    if not constraints:
        raise PreventUpdate
    return dcc.send_string(json.dumps(constraints, indent=4), "mask_constraints.json")
