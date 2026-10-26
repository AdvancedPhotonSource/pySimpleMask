# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Callbacks of the Partition card (compute, group-index sub-partitioning) and of the Output
card (save on the server, download, the summary report)."""

from __future__ import annotations

import base64
import logging
import os
import tempfile

from dash import Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from pysimplemask.core.partition import least_multiple
from pysimplemask.web import ids
from pysimplemask.web.partition_layout import BIN_BOXES, STATIC_BOXES, groupindex_label
from pysimplemask.web.server import model
from pysimplemask.web.state import tick

logger = logging.getLogger(__name__)

_TAB_ORDER = ("q-phi", "xy-mesh", "ellipse", "general")


def partition_kwargs(tab, values: dict, groupindex: bool) -> dict:
    """The ``compute_partition`` arguments of ``tab`` from its boxes (``values`` by id)."""
    def count(key, default):
        v = values.get(key)
        return int(v) if v else default

    if tab == "q-phi":
        kwargs = dict(mode="q-phi", dq_num=count(ids.QPHI_DQ, 10), sq_num=count(ids.QPHI_SQ, 100),
                      dp_num=count(ids.QPHI_DP, 36), sp_num=count(ids.QPHI_SP, 360),
                      style=values.get(ids.QPHI_STYLE) or "linear",
                      phi_offset=float(values.get(ids.QPHI_OFFSET) or 0.0),
                      symmetry_fold=count(ids.QPHI_FOLD, 1))
    elif tab == "xy-mesh":
        kwargs = dict(mode="x-y", dq_num=count(ids.XY_DX, 10), sq_num=count(ids.XY_SX, 100),
                      dp_num=count(ids.XY_DY, 10), sp_num=count(ids.XY_SY, 100))
    elif tab == "ellipse":
        kwargs = dict(mode="eq-ephi", dq_num=count(ids.EQ_DQ, 10), sq_num=count(ids.EQ_SQ, 100),
                      dp_num=count(ids.EQ_DP, 36), sp_num=count(ids.EQ_SP, 360))
    elif tab == "general":
        map0, map1 = values.get(ids.GEN_MAP0), values.get(ids.GEN_MAP1)
        if not map0 or not map1:
            raise ValueError("choose both axes")
        if map0 == map1:
            raise ValueError("the two axes must differ")
        kwargs = dict(mode=f"{map0}-{map1}", dq_num=count(ids.GEN_DN0, 10), sq_num=count(ids.GEN_SN0, 100),
                      dp_num=count(ids.GEN_DN1, 36), sp_num=count(ids.GEN_SN1, 360),
                      style=values.get(ids.GEN_STYLE) or "linear")
    else:
        raise ValueError(f"unknown partition tab {tab!r}")
    # static counts are multiples of the dynamic ones (every dynamic bin holds whole static bins)
    kwargs["sq_num"] = least_multiple(kwargs["dq_num"], kwargs["sq_num"])
    kwargs["sp_num"] = least_multiple(kwargs["dp_num"], kwargs["sp_num"])
    kwargs["use_groupindex_for_subpartition"] = bool(groupindex)
    return kwargs


def partition_summary() -> str:
    p = model.new_partition
    if p is None:
        return ""
    names = p.get("map_names", ["", ""])
    dyn = int(p["dynamic_roi_map"].max())
    stat = int(p["static_roi_map"].max())
    return f"{names[0]}–{names[1]}: {dyn} dynamic bins, {stat} static bins"


# ── group-index sub-partitioning ──────────────────────────────────────────────────────────────────

@callback(Output(ids.GROUPINDEX, "options"), Output(ids.GROUPINDEX, "value"),
          Input(ids.VIEW, "data"), State(ids.GROUPINDEX, "value"))
def refresh_groups(_view, value):
    """The checkbox shows how many groups the Parametrize rows or inclusive shapes define
    (whichever was evaluated last) and is enabled only when there are some."""
    count = model.get_active_group_count() if model.is_ready() else 0
    options = [{"label": groupindex_label(count), "value": "on", "disabled": count == 0}]
    return options, [] if count == 0 else (value or [])


@callback(*[Output(box, "value", allow_duplicate=True) for tab in _TAB_ORDER for box in BIN_BOXES[tab]],
          Input(ids.GROUPINDEX, "value"), State(ids.PARTITION_TABS, "value"), prevent_initial_call=True)
def groupindex_defaults(value, tab):
    """Switching group-index sub-partitioning on sets the active tab's bins to 1 dynamic and
    9 static per group on both axes (editable afterwards), as the Qt GUI does."""
    outputs = [no_update] * (4 * len(_TAB_ORDER))
    if "on" not in (value or []) or tab not in _TAB_ORDER:
        raise PreventUpdate
    base = 4 * _TAB_ORDER.index(tab)
    outputs[base:base + 4] = [1, 9, 1, 9]
    return outputs


# ── compute ───────────────────────────────────────────────────────────────────────────────────────

_VALUE_IDS = (ids.QPHI_DQ, ids.QPHI_SQ, ids.QPHI_DP, ids.QPHI_SP, ids.QPHI_STYLE, ids.QPHI_OFFSET, ids.QPHI_FOLD,
              ids.XY_DX, ids.XY_SX, ids.XY_DY, ids.XY_SY,
              ids.EQ_DQ, ids.EQ_SQ, ids.EQ_DP, ids.EQ_SP,
              ids.GEN_MAP0, ids.GEN_MAP1, ids.GEN_DN0, ids.GEN_SN0, ids.GEN_DN1, ids.GEN_SN1, ids.GEN_STYLE)
_STATIC_IDS = tuple(box for tab in _TAB_ORDER for box in STATIC_BOXES[tab])


@callback(Output(ids.VIEW, "data", allow_duplicate=True), Output(ids.CHANNEL, "value", allow_duplicate=True),
          Output(ids.PARTITION_STATUS, "children"),
          *[Output(box, "value", allow_duplicate=True) for box in _STATIC_IDS],
          Input(ids.COMPUTE, "n_clicks"), State(ids.PARTITION_TABS, "value"), State(ids.GROUPINDEX, "value"),
          State(ids.EVALUATED, "data"), *[State(i, "value") for i in _VALUE_IDS], prevent_initial_call=True)
def compute(_n, tab, groupindex, evaluated, *values):
    """Compute the dynamic and static maps of the active tab and show the dynamic one. Static
    counts raised to a multiple of the dynamic ones are written back to their boxes."""
    keep = [no_update] * len(_STATIC_IDS)
    if not model.is_ready():
        return no_update, no_update, "Load a file first.", *keep
    try:
        kwargs = partition_kwargs(tab, dict(zip(_VALUE_IDS, values)), "on" in (groupindex or []))
        model.compute_partition(**kwargs)
    except Exception as exc:
        logger.exception("compute partition failed")
        return no_update, no_update, f"Could not compute: {exc}", *keep
    boxes = STATIC_BOXES[tab]
    for box, key in zip(boxes, ("sq_num", "sp_num")):
        keep[_STATIC_IDS.index(box)] = kwargs[key]
    note = f"Partition computed — {partition_summary()}."
    if evaluated:
        note += " (An evaluated mask was not applied; apply it and compute again if it should count.)"
    return tick(), "dqmap_partition", note, *keep


# ── output ────────────────────────────────────────────────────────────────────────────────────────

def _report_params() -> dict:
    kwargs = dict(model._partition_kwargs or {})
    meta = model.dset.metadata if model.is_ready() else {}
    params = {"beamline": getattr(model.dset, "ftype", "") if model.is_ready() else "",
              "beam_center_x": meta.get("beam_center_x"), "beam_center_y": meta.get("beam_center_y")}
    params.update(kwargs)
    return params


def _write(kind: str, path: str, orientation: str) -> str:
    """Write the qmap (.hdf), the mask (.tif) or the report (.pdf) at ``path`` (an extension
    is added); the path written."""
    base = os.path.expanduser(path)
    folder = os.path.dirname(base)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    if kind == "qmap":
        if model.new_partition is None:
            raise ValueError("compute a partition first")
        out = base if base.lower().endswith((".hdf", ".h5", ".hdf5")) else base + ".hdf"
        model.save_partition(out)
    elif kind == "mask":
        out = base if base.lower().endswith((".tif", ".tiff")) else base + ".tif"
        model.save_mask(out)
    else:
        from pysimplemask.core.report import generate_report

        out = base if base.lower().endswith((".pdf", ".png")) else base + ".pdf"
        generate_report(model, out, params=_report_params(), orientation=orientation or "landscape")
    return out


@callback(Output(ids.SAVE_STATUS, "children"),
          Input(ids.SAVE_QMAP, "n_clicks"), Input(ids.SAVE_MASK, "n_clicks"), Input(ids.SAVE_REPORT, "n_clicks"),
          State(ids.SAVE_PATH, "value"), State(ids.REPORT_ORIENTATION, "value"), prevent_initial_call=True)
def save(_q, _m, _r, path, orientation):
    if not model.is_ready():
        return "Load a file first."
    if not path or not str(path).strip():
        return "Give an output path."
    kind = {ids.SAVE_QMAP: "qmap", ids.SAVE_MASK: "mask", ids.SAVE_REPORT: "report"}[ctx.triggered_id]
    try:
        out = _write(kind, str(path).strip(), orientation)
    except Exception as exc:
        logger.exception("save %s failed", kind)
        return f"Could not save the {kind}: {exc}"
    return f"Saved the {kind} to {out}"


@callback(Output(ids.DOWNLOAD, "data"), Output(ids.SAVE_STATUS, "children", allow_duplicate=True),
          Input(ids.DOWNLOAD_QMAP, "n_clicks"), Input(ids.DOWNLOAD_MASK, "n_clicks"), Input(ids.DOWNLOAD_REPORT, "n_clicks"),
          State(ids.SAVE_PATH, "value"), State(ids.REPORT_ORIENTATION, "value"), prevent_initial_call=True)
def download(_q, _m, _r, path, orientation):
    """Write the file to a temporary folder and send it to the browser."""
    if not model.is_ready():
        return no_update, "Load a file first."
    kind = {ids.DOWNLOAD_QMAP: "qmap", ids.DOWNLOAD_MASK: "mask", ids.DOWNLOAD_REPORT: "report"}[ctx.triggered_id]
    stem = os.path.basename(str(path or "").strip()) or "pysimplemask"
    stem = os.path.splitext(stem)[0] if stem.lower().endswith((".hdf", ".h5", ".tif", ".pdf")) else stem
    folder = tempfile.mkdtemp(prefix="pysimplemask-download-")
    try:
        out = _write(kind, os.path.join(folder, stem), orientation)
        with open(out, "rb") as f:
            data = f.read()
    except Exception as exc:
        logger.exception("download %s failed", kind)
        return no_update, f"Could not prepare the {kind}: {exc}"
    finally:
        try:
            for name in os.listdir(folder):
                os.unlink(os.path.join(folder, name))
            os.rmdir(folder)
        except OSError:
            pass
    return dcc.send_bytes(data, os.path.basename(out)), f"Sent the {kind} ({os.path.basename(out)})."


@callback(Output(ids.REPORT_PREVIEW, "children"), Output(ids.SAVE_STATUS, "children", allow_duplicate=True),
          Input(ids.REPORT_PREVIEW_BTN, "n_clicks"), State(ids.REPORT_ORIENTATION, "value"), prevent_initial_call=True)
def preview_report(_n, orientation):
    """Render the report as PNG and show it in the card."""
    if not model.is_ready():
        return no_update, "Load a file first."
    folder = tempfile.mkdtemp(prefix="pysimplemask-report-")
    try:
        out = _write("report", os.path.join(folder, "report.png"), orientation)
        with open(out, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
    except Exception as exc:
        logger.exception("report preview failed")
        return no_update, f"Could not render the report: {exc}"
    finally:
        try:
            for name in os.listdir(folder):
                os.unlink(os.path.join(folder, name))
            os.rmdir(folder)
        except OSError:
            pass
    return html.Img(src=f"data:image/png;base64,{data}", alt="report"), "Report rendered below."
