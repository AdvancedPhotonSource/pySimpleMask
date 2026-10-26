# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The Partition card (the four partition modes of the Qt GUI, group-index sub-partitioning)
and the Output card (save to the server, download, the summary report)."""

from __future__ import annotations

from dash import dcc, html

from pysimplemask.web import ids
from pysimplemask.web.widgets import (
    button,
    card,
    dropdown,
    field,
    note,
    number,
    segmented,
    text,
    toggles,
)

STYLES = ("linear", "logarithmic")
GROUPINDEX_LABEL = "Group-index sub-partitions"
# the static bin boxes of each tab, in the order the compute callback writes them back
# (static counts are raised to a multiple of the dynamic ones)
STATIC_BOXES = {"q-phi": (ids.QPHI_SQ, ids.QPHI_SP), "xy-mesh": (ids.XY_SX, ids.XY_SY),
                "ellipse": (ids.EQ_SQ, ids.EQ_SP), "general": (ids.GEN_SN0, ids.GEN_SN1)}
# the four bin boxes of each tab (dynamic 0, static 0, dynamic 1, static 1), set to 1/9 when
# group-index sub-partitioning is switched on
BIN_BOXES = {"q-phi": (ids.QPHI_DQ, ids.QPHI_SQ, ids.QPHI_DP, ids.QPHI_SP),
             "xy-mesh": (ids.XY_DX, ids.XY_SX, ids.XY_DY, ids.XY_SY),
             "ellipse": (ids.EQ_DQ, ids.EQ_SQ, ids.EQ_DP, ids.EQ_SP),
             "general": (ids.GEN_DN0, ids.GEN_SN0, ids.GEN_DN1, ids.GEN_SN1)}


def groupindex_label(count: int) -> str:
    return f"{GROUPINDEX_LABEL} ({count} group{'s' if count != 1 else ''})"


def _bins(dyn_id, dyn, stat_id, stat, name: str) -> list:
    return [field(f"Dynamic {name}", number(dyn_id, dyn, step=1, min_=1), "", title="Bins of the coarse (dynamic) map"),
            field(f"Static {name}", number(stat_id, stat, step=1, min_=1), "", title="Bins of the fine (static) map")]


def _tab_qphi() -> html.Div:
    return html.Div([
        html.Div([*_bins(ids.QPHI_DQ, 10, ids.QPHI_SQ, 100, "q"), *_bins(ids.QPHI_DP, 36, ids.QPHI_SP, 360, "φ"),
                  field("φ offset", number(ids.QPHI_OFFSET, 0.0), "°",
                        title="Rotate the φ = 0 direction so a horizontal or vertical line is not split between sectors"),
                  field("Symmetry", number(ids.QPHI_FOLD, 1, step=1, min_=1, max_=12), "fold",
                        title="N-fold symmetry around the beam center: sectors 360°/N apart are the same bin"),
                  field("Style", dropdown(ids.QPHI_STYLE, STYLES, "linear"), half=True,
                        title="Radial bin spacing: uniform Δq or uniform Δq/q")],
                 className="fields"),
    ], className="tool-panel")


def _tab_xy() -> html.Div:
    return html.Div([html.Div([*_bins(ids.XY_DX, 10, ids.XY_SX, 100, "x"), *_bins(ids.XY_DY, 10, ids.XY_SY, 100, "y")],
                              className="fields")], className="tool-panel")


def _tab_ellipse() -> html.Div:
    return html.Div([
        html.P("q and φ corrected by an ellipse fitted to the mask (equivalent q and φ).", className="hint"),
        html.Div([*_bins(ids.EQ_DQ, 10, ids.EQ_SQ, 100, "eq"), *_bins(ids.EQ_DP, 36, ids.EQ_SP, 360, "eφ")],
                 className="fields"),
    ], className="tool-panel")


def _axis_row(label: str, map_id: str, maps: list, default, dyn_id: str, dyn: int, stat_id: str, stat: int) -> html.Div:
    """One row of the general tab: the axis map and its dynamic and static bin counts, the
    labels above the controls (``.axis-row`` in style.css)."""
    return html.Div([
        field(label, dropdown(map_id, maps, default, placeholder="load a file first"), wide=True),
        field("Dynamic", number(dyn_id, dyn, step=1, min_=1), "", title="Bins of the coarse (dynamic) map"),
        field("Static", number(stat_id, stat, step=1, min_=1), "", title="Bins of the fine (static) map"),
    ], className="axis-row")


def _tab_general(maps: list) -> html.Div:
    return html.Div([
        html.P("Any two geometry maps as the partition axes (GIXS: e.g. qr–qz, or tth–alpha_f).", className="hint"),
        _axis_row("Axis 0", ids.GEN_MAP0, maps, maps[0] if maps else None, ids.GEN_DN0, 10, ids.GEN_SN0, 100),
        _axis_row("Axis 1", ids.GEN_MAP1, maps, maps[1] if len(maps) > 1 else None, ids.GEN_DN1, 36, ids.GEN_SN1, 360),
        html.Div([field("Style", dropdown(ids.GEN_STYLE, STYLES, "linear"), half=True,
                        title="Bin spacing of both axes: uniform width, or uniform ratio (q only)")],
                 className="fields"),
    ], className="tool-panel")


def partition_card(model) -> html.Div:
    maps = list(model.qmap.keys()) if model.is_ready() and model.qmap else []
    count = model.get_active_group_count() if model.is_ready() else 0
    tabs = dcc.Tabs(id=ids.PARTITION_TABS, value="q-phi", className="tabs", children=[
        dcc.Tab(label="q-φ", value="q-phi", children=_tab_qphi(), className="tab", selected_className="tab--selected"),
        dcc.Tab(label="x-y mesh", value="xy-mesh", children=_tab_xy(), className="tab", selected_className="tab--selected"),
        dcc.Tab(label="ellipse", value="ellipse", children=_tab_ellipse(), className="tab",
                selected_className="tab--selected"),
        dcc.Tab(label="general (GIXS)", value="general", children=_tab_general(maps), className="tab",
                selected_className="tab--selected"),
    ])
    actions = [
        html.Div(toggles(ids.GROUPINDEX, [{"label": groupindex_label(count), "value": "on", "disabled": count == 0}], []),
                 title="Treat the groups of the Parametrize rows or of the inclusive drawn shapes (whichever was "
                       "evaluated last) as independent pixel groups, each with its own dynamic/static sub-partition "
                       "on both axes (and its own ellipse fit in ellipse mode). Sets the bin counts to 1/9 when "
                       "switched on; they stay editable."),
        button("Compute", ids.COMPUTE, primary=True, class_name="small",
               title="Compute the dynamic and static partition maps of the active tab from the working mask"),
    ]
    return card("Partition", tabs, note(ids.PARTITION_STATUS), actions=actions)


def _output_row(name: str, extension: str, what: str, save_id: str, download_id: str, *extra,
                primary: bool = False) -> list:
    """One row of the output grid: the artifact, its Save and Download buttons, and any extra
    controls (the cells of ``.output-grid`` in style.css)."""
    return [
        html.Div([html.Span(name), html.Span(f" .{extension}", className="unit")], className="output-name", title=what),
        button("Save", save_id, primary=primary, class_name="small",
               title=f"Write {what} next to the path above, as .{extension}"),
        button("Download", download_id, class_name="small", title=f"Send {what} to this browser, as .{extension}"),
        html.Div(list(extra), className="output-extra"),
    ]


def output_card(model, save_path: str) -> html.Div:
    return card(
        "Output",
        field("Path", text(ids.SAVE_PATH, save_path, "/path/to/output (no extension)"), wide=True,
              title="Files are written on this machine at this path plus the extension of each row"),
        html.Div([
            *_output_row("qmap", "hdf", "the Nexus/XPCS partition file", ids.SAVE_QMAP, ids.DOWNLOAD_QMAP, primary=True),
            *_output_row("mask", "tif", "the mask as TIFF", ids.SAVE_MASK, ids.DOWNLOAD_MASK),
            *_output_row("report", "pdf", "the one-page summary report", ids.SAVE_REPORT, ids.DOWNLOAD_REPORT,
                         button("Preview", ids.REPORT_PREVIEW_BTN, class_name="small",
                                title="Render the report below as PNG"),
                         segmented(ids.REPORT_ORIENTATION, [{"label": "landscape", "value": "landscape"},
                                                            {"label": "portrait", "value": "portrait"}], "landscape",
                                   class_name="segmented tiny")),
        ], className="output-grid"),
        note(ids.SAVE_STATUS),
        html.Div(id=ids.REPORT_PREVIEW, className="report-preview"),
        dcc.Download(id=ids.DOWNLOAD),
    )
