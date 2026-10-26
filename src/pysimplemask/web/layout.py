# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The shell of the web app: a top bar over three resizable columns.

* **Data** (left): a folder browser and the file to load (format options, frame range,
  metadata file), the metadata of the loaded file as editable fields, the beam-center tools.
* **Image** (center): the detector image with its channel, color map, scale, contrast,
  crosshair and click-mode controls, the raw-frame browser, and a readout under the cursor.
* **Tools** (right): the Mask card (six tabs, one Evaluate / Apply / Undo / Redo / Reset
  bar), the Partition card (four modes, group-index sub-partitioning) and the Output card.

The layout is built for every page load from the model, so a reload shows the file
already loaded on the server. The app state lives in ``dcc.Store`` components (``ids``).
"""

from __future__ import annotations

import os

from dash import dash_table, dcc, html

from pysimplemask import __version__
from pysimplemask.core.raw_frames import count_raw_frames
from pysimplemask.web import ids
from pysimplemask.web.browse import count_files, list_entries
from pysimplemask.web.figures import COLORMAPS, IMAGE_CONFIG, placeholder_figure
from pysimplemask.web.info import channel_options, metadata_rows, shown_value
from pysimplemask.web.mask_layout import mask_card
from pysimplemask.web.partition_layout import output_card, partition_card
from pysimplemask.web.widgets import (
    TABLE_DATA,
    TABLE_HEADER,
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

BEAMLINES = ("APS_8IDI", "APS_9IDD", "NativeFiles")
LOGO_SUFFIX = "-web"
MAX_FILE_ROWS = 500
_FILE_HINT = "Click a file to put its path below, a folder to open it."


def file_hint(shown: int, total: int) -> str:
    if shown < total:
        return f"The newest {shown} of {total} files: filter to find the others. " + _FILE_HINT
    return _FILE_HINT


def default_save_path(model, settings: dict) -> str:
    """The output path (without extension) proposed for the loaded file: next to it, same stem."""
    if model.is_ready() and getattr(model.dset, "fname", None):
        return os.path.splitext(os.path.abspath(model.dset.fname))[0]
    return os.path.join(settings.get("root") or os.getcwd(), "qmap")


# ── data column ───────────────────────────────────────────────────────────────────────────────────

def file_table(root: str) -> dash_table.DataTable:
    rows = list_entries(root, limit=MAX_FILE_ROWS)
    return dash_table.DataTable(
        id=ids.FILE_TABLE, data=rows, cell_selectable=True,
        columns=[{"id": "name", "name": "file"}, {"id": "modified", "name": "modified"}, {"id": "size", "name": "size"}],
        tooltip_data=[{"name": {"value": r["id"], "type": "text"}} for r in rows], tooltip_delay=400,
        tooltip_duration=None,
        style_as_list_view=True,
        style_table={"maxHeight": "30vh", "overflowY": "auto", "overflowX": "hidden",
                     "border": "1px solid #e5e4df", "borderRadius": "6px"},
        style_cell={"fontSize": 12, "padding": "4px 6px", "textAlign": "left", "fontFamily": "inherit",
                    "whiteSpace": "normal", "height": "auto", "cursor": "pointer", "verticalAlign": "top"},
        style_cell_conditional=[{"if": {"column_id": "name"}, "wordBreak": "break-all", "lineHeight": "1.35"},
                                {"if": {"column_id": "modified"}, "width": "82px", "minWidth": "82px",
                                 "color": "#77766f", "whiteSpace": "nowrap", "textAlign": "right"},
                                {"if": {"column_id": "size"}, "width": "58px", "minWidth": "58px", "color": "#77766f",
                                 "whiteSpace": "nowrap", "textAlign": "right", "paddingRight": "8px"}],
        style_data_conditional=[{"if": {"filter_query": '{kind} = "dir" || {kind} = "up"'}, "color": "#2a78d6",
                                 "fontWeight": 500}],
        style_header={**TABLE_HEADER, "position": "sticky", "top": 0, "zIndex": 1},
        style_data=TABLE_DATA,
        css=[{"selector": ".dash-spreadsheet td.focused", "rule": "background-color: transparent !important;"}],
    )


def data_card(model, settings: dict) -> html.Div:
    root = settings.get("root") or os.getcwd()
    initial = settings.get("initial_path") or ""
    if model.is_ready() and getattr(model.dset, "fname", None):
        initial = model.dset.fname
    rows = list_entries(root, limit=MAX_FILE_ROWS)
    return card(
        "Data",
        html.Div([
            dcc.Input(id=ids.FOLDER, type="text", value=root, debounce=True, className="text grow",
                      placeholder="folder"),
            button("↑", ids.FOLDER_UP, title="Open the parent folder"),
            button("Rescan", ids.FILE_RESCAN, title="Look for new files"),
        ], className="row"),
        html.Div([
            dcc.Input(id=ids.FILE_FILTER, type="search", placeholder="Filter files (a substring or a *.h5 glob)",
                      debounce=True, className="text grow"),
        ], className="row"),
        html.Div(file_table(root), className="file-table"),
        html.P(file_hint(sum(1 for r in rows if r["kind"] == "file"), count_files(root)), id=ids.FILE_HINT,
               className="hint"),
        field("File", text(ids.FILE_PATH, initial, "/path/to/scan.h5"), wide=True,
              title="Path of the scattering file on this machine"),
        html.Div([
            html.Div(dropdown(ids.BEAMLINE, BEAMLINES, "APS_8IDI", class_name="dropdown beamline"),
                     title="Beamline reader; XPCS result files (with a /xpcs group) are detected whatever the choice"),
            html.Span("Frames", className="label"),
            number(ids.BEGIN_IDX, 0, step=1, min_=0, placeholder="begin"),
            number(ids.NUM_FRAMES, -1, step=1, min_=-1, placeholder="count"),
        ], className="row frames-row",
            title="Begin frame (0-based) and the frames to average: 0 = all remaining, N > 0 = that many, "
                  "-1 = a representative subset"),
        field("Metadata file", text(ids.METADATA_FNAME, "", "optional, instead of the file's own"), wide=True,
              title="An explicit metadata HDF5 file; the file's own metadata is read when blank"),
        html.Div([
            button("Load", ids.LOAD, primary=True, title="Load and average the frame range of the file"),
            dcc.Upload(button("Upload…", "upload-button", title="Send a file from this browser to the server and load it"),
                       id=ids.UPLOAD, accept=".hdf,.h5,.hdf5,.tif,.tiff,.imm,.bin,.bix", className="upload",
                       multiple=False),
        ], className="button-row"),
        note(ids.LOAD_NOTE, class_name="message"),
    )


def metadata_table(rows: list[dict]) -> html.Table:
    """The metadata as a table of number fields (one per key), in the reader's order."""
    body = []
    for row in rows:
        body.append(html.Tr([
            html.Th(row["label"], title=row["key"]),
            html.Td(dcc.Input(id={"type": ids.META_FIELD, "key": row["key"]}, type="number", step="any",
                              value=shown_value(row["value"], row["decimals"]), debounce=True, className="number"),
                    className="value"),
            html.Td(row["unit"], className="unit"),
        ]))
    return html.Table(html.Tbody(body), className="meta-table")


def metadata_body(model) -> list:
    """The children of the metadata card: the fields, or a prompt before a file is loaded."""
    if not model.is_ready():
        return [html.P("Load a file to see and edit its metadata.", className="hint")]
    return [metadata_table(metadata_rows(model.dset))]


def metadata_card(model) -> html.Div:
    return card(
        "Metadata",
        html.Div(metadata_body(model), id=ids.META_CARD),
        html.Div([
            button("Update parameters", ids.UPDATE_PARAMS,
                   title="Recompute the q/φ geometry from the values above (and a computed partition)"),
            button("Swap X/Y", ids.SWAP_XY, title="Swap the X and Y coordinates of the beam center"),
        ], className="button-row"),
        html.Div([
            button("Go to max", ids.GOTO_MAX, title="Put the beam center on the brightest pixel (after denoising)"),
            button("Find center", ids.FIND_CENTER,
                   title="Refine the beam center by centro-symmetry cross-correlation around the current center"),
        ], className="button-row tight"),
        field("Beamstop ⌀", number(ids.BEAMSTOP, 0, step=1, min_=0), "px",
              title="Diameter of a circular beamstop mask applied at the found center (0: none)"),
        note(ids.META_NOTE),
    )


# ── image column ──────────────────────────────────────────────────────────────────────────────────

def image_panel(model, raw_frames: int = 0) -> html.Section:
    channel = "scattering * mask" if model.is_ready() else "scattering"
    toolbar = html.Div([
        dropdown(ids.CHANNEL, channel_options(model, raw_frames), channel, class_name="dropdown channel"),
        html.Div(dropdown(ids.COLORMAP, [{"label": c, "value": c} for c in COLORMAPS], COLORMAPS[0],
                          class_name="dropdown small"), className="control", title="Color map"),
        segmented(ids.SCALE, [{"label": "log", "value": "log"}, {"label": "linear", "value": "linear"}], "log"),
        html.Div([html.Span("contrast", className="label"),
                  dcc.RangeSlider(id=ids.CONTRAST, min=0, max=100, step=0.1, value=[0, 100], marks=None,
                                  allowCross=False, tooltip={"placement": "bottom", "always_visible": False})],
                 className="control slider", title="Percentiles of the image the color map spans"),
        html.Div(toggles(ids.SHOW_CENTER, [{"label": "center", "value": "center"}], ["center"], persistence=True,
                         persistence_type="local"), title="The beam-center crosshair"),
        html.Div([html.Span("click", className="label"),
                  segmented(ids.PICK, [{"label": "off", "value": "none"}, {"label": "set center", "value": "center"},
                                       {"label": "add pixel", "value": "pixel"}], "none")],
                 className="control",
                 title="What a click on the image does: move the beam center there, or add the pixel to the "
                       "Manual tab's list"),
        html.Div([
            html.Span("frame", className="label"),
            number(ids.FRAME, 0, step=1, min_=0, max_=max(raw_frames - 1, 0), class_name="number frame-box"),
            html.Span(f"of {raw_frames}", id=ids.FRAME_TOTAL, className="label"),
            html.Span("avg", className="label"),
            number(ids.FRAME_AVG, 1, step=1, min_=1, max_=max(raw_frames, 1), class_name="number frame-box"),
        ], id=ids.FRAME_BOX, className="control", style={"display": "none"},
            title="Raw frames: the frame shown is the mean of 'avg' consecutive raw frames, so 'of N' is the "
                  "number of such frames"),
    ], className="toolbar")
    return html.Section([
        toolbar,
        dcc.Loading(dcc.Graph(id=ids.IMAGE, figure=placeholder_figure("Load a file on the left."), config=IMAGE_CONFIG,
                              className="image-graph"), type="dot", delay_show=400, parent_className="graph-wrap"),
        html.Div("Hover over the image for the pixel, its intensity and its q. Scroll to zoom, drag to pan, "
                 "double-click to reset.", id=ids.READOUT, className="readout"),
    ], className="image-panel")


# ── shell ─────────────────────────────────────────────────────────────────────────────────────────

def gutter(variable: str, target: str, *, sign: int = 1) -> html.Div:
    """A bar to drag (``assets/layout.js``): it sets the CSS ``variable`` from the size of
    ``target`` (a selector); double-click resets."""
    return html.Div(className="gutter gutter-col", title="Drag to resize; double-click to reset",
                    **{"data-gutter": variable, "data-target": target, "data-axis": "x", "data-sign": str(sign)})


def build_layout(model, settings: dict) -> html.Div:
    """The whole page for the model's current state."""
    active = model.dset.fname if model.is_ready() and getattr(model.dset, "fname", None) else None
    raw_frames = count_raw_frames(active) if active else 0
    return html.Div([
        dcc.Store(id=ids.ACTIVE, data=active),
        dcc.Store(id=ids.LOADED, data=0),
        dcc.Store(id=ids.VIEW, data=0),
        dcc.Store(id=ids.META, data=0),
        dcc.Store(id=ids.META_SHOWN, data={}),
        dcc.Store(id=ids.EVALUATED, data=None),
        dcc.Store(id=ids.PIXELS, data=[]),
        html.Header([
            html.Div([html.Img(src="/resources/logo.svg", alt="", className="brand"),
                      html.Span("pySimpleMask", className="brand-text"),
                      html.Span(LOGO_SUFFIX, className="brand-suffix")], className="brand-name"),
            html.Div(settings.get("root") or os.getcwd(), className="root", title="The folder the file table opened on"),
            html.Div(os.path.basename(active) if active else "No file loaded", id=ids.STATUS, className="status"),
            html.Div(f"v{__version__}", className="version"),
        ], className="topbar"),
        html.Main([
            html.Aside([data_card(model, settings), metadata_card(model)], className="column side-panel data-panel"),
            gutter("--col1", ".data-panel"),
            html.Div(image_panel(model, raw_frames), className="column image-column"),
            gutter("--col3", ".tools-panel", sign=-1),
            html.Aside([mask_card(model), partition_card(model), output_card(model, default_save_path(model, settings))],
                       className="column side-panel tools-panel"),
        ], className="main"),
    ], className="app")
