# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The Mask card: one Evaluate / Apply / Undo / Redo / Reset bar over six tabs, one per mask
method of the engine (``core.mask.MaskAssemble``), as in the Qt GUI."""

from __future__ import annotations

from dash import dcc, html

from pysimplemask.web import ids
from pysimplemask.web.figures import placeholder_figure
from pysimplemask.web.widgets import (
    button,
    card,
    dropdown,
    field,
    link_button,
    note,
    number,
    segmented,
    table,
    toggles,
)

# tab → the mask workers it evaluates and applies (the Files tab both; an unevaluated worker
# proposes an all-ones mask, so applying it changes nothing)
MASK_TAB_TARGETS = {
    "files": ("mask_blemish", "mask_file"),
    "draw": ("mask_draw",),
    "threshold": ("mask_threshold",),
    "manual": ("mask_list",),
    "outlier": ("mask_outlier",),
    "parametrize": ("mask_parameter",),
}
THRESHOLD_PRESETS = {
    "none": None, "0": 0, "1": 1, "-1": -1, "uint8": 255, "int8": 127, "uint16": 65535, "int16": 32767,
    "uint24": 16777215, "int24": 8388607, "uint32": 4294967295, "int32": 2147483647,
}
OUTLIER_TARGETS = {"rings": "Circular q rings", "boxes": "Adjacent boxes"}
OUTLIER_METHODS = {"percentile": "percentile", "mad": "median absolute deviation"}
OUTLIER_NUM_LABELS = {"rings": "q rings", "boxes": "box size"}
OUTLIER_NUM_DEFAULTS = {"rings": 180, "boxes": 32}
OUTLIER_INFO = {
    ("rings", "mad"): "Concentric q rings; in each, pixels farther than cutoff × MAD from the median are flagged.",
    ("rings", "percentile"): "Concentric q rings; in each, extremes are clipped to the 5–95th percentiles, then "
                             "pixels farther than cutoff × std from the clipped mean are flagged.",
    ("boxes", "mad"): "Square boxes (brightest first); in each, pixels farther than cutoff × MAD from the median "
                      "are flagged.",
    ("boxes", "percentile"): "Square boxes (brightest first); in each, extremes are clipped to the 5–95th "
                             "percentiles, then pixels farther than cutoff × std from the clipped mean are flagged.",
}


def _file_row(label: str, path_id: str, key_id: str, hint: str) -> list:
    return [
        field(label, dcc.Input(id=path_id, type="text", debounce=True, className="text", placeholder="/path/to/mask.h5"),
              wide=True, title=hint),
        field("dataset", dropdown(key_id, [], None, placeholder="HDF5 dataset of the image's shape", clearable=False),
              wide=True, title="HDF5 dataset to read; listed from the file once its path is given. Not used for TIFF."),
    ]


def _tab_files() -> html.Div:
    return html.Div([
        *_file_row("Mask file", ids.MASKFILE_PATH, ids.MASKFILE_KEY,
                   "A TIFF or HDF5 mask file (0 or below = masked); /qmap/mask of a qmap file is chosen when present"),
        html.Div(className="section"),
        *_file_row("Blemish file", ids.BLEMISH_PATH, ids.BLEMISH_KEY,
                   "The detector's bad-pixel map, applied as the base of the mask"),
    ], className="tool-panel")


def _tab_draw() -> html.Div:
    return html.Div([
        html.P("Pick a shape, then drag on the image to draw it; drag its edges to adjust, use the eraser of the "
               "image toolbar or the table to remove it. Exclusive shapes mask what is inside; when inclusive shapes "
               "exist, only what is inside them is kept, and each inclusive shape is a group for group-index "
               "sub-partitioning.", className="hint"),
        field("Draw", segmented(ids.DRAW_SHAPE, [{"label": "off", "value": "off"}, {"label": "rectangle", "value": "rect"},
                                                 {"label": "ellipse", "value": "ellipse"},
                                                 {"label": "polygon", "value": "polygon"}], "off"), wide=True),
        field("Mode", segmented(ids.DRAW_MODE, [{"label": "exclusive", "value": "exclusive"},
                                                {"label": "inclusive", "value": "inclusive"}], "exclusive"), wide=True,
              title="The mode of the next shapes drawn; a shape's mode can be changed in the table"),
        table(ids.DRAW_TABLE,
              [{"id": "group", "name": "group", "editable": False},
               {"id": "kind", "name": "shape", "editable": False},
               {"id": "mode", "name": "mode", "presentation": "dropdown"},
               {"id": "center", "name": "center (row, col)", "editable": False},
               {"id": "id", "name": "id"}, {"id": "x0", "name": "x0"}, {"id": "y0", "name": "y0"},
               {"id": "x1", "name": "x1"}, {"id": "y1", "name": "y1"}, {"id": "path", "name": "path"}],
              editable=True, row_deletable=True, hidden_columns=["id", "x0", "y0", "x1", "y1", "path"],
              css=[{"selector": ".show-hide", "rule": "display: none"}],
              dropdown={"mode": {"options": [{"label": "exclusive", "value": "exclusive"},
                                             {"label": "inclusive", "value": "inclusive"}], "clearable": False}},
              style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ("kind", "mode", "center")]),
        link_button("Remove all shapes", ids.DRAW_CLEAR),
    ], className="tool-panel")


def _threshold_row(label: str, on_id: str, value_id: str, preset_id: str, value: float, hint: str) -> html.Div:
    return html.Div([
        html.Label(label),
        html.Div([
            toggles(on_id, [{"label": "on", "value": "on"}], ["on"]),
            number(value_id, value),
            dropdown(preset_id, list(THRESHOLD_PRESETS), "none", class_name="dropdown"),
        ], className="inline"),
    ], className="field wide", title=hint)


def _tab_threshold() -> html.Div:
    return html.Div([
        _threshold_row("Low", ids.THRESH_LOW_ON, ids.THRESH_LOW, ids.THRESH_LOW_PRESET, 0,
                       "Pixels below the low threshold are masked; the presets are the limits of integer types"),
        _threshold_row("High", ids.THRESH_HIGH_ON, ids.THRESH_HIGH, ids.THRESH_HIGH_PRESET, 1e8,
                       "Pixels at or above the high threshold are masked"),
        html.P("Morphology of the evaluated candidate: erode shrinks the masked regions, dilate grows them, open "
               "removes small masked islands, close fills small holes.", className="hint"),
        html.Div([button("Erode", ids.MORPH_ERODE, class_name="small"), button("Dilate", ids.MORPH_DILATE, class_name="small"),
                  button("Open", ids.MORPH_OPEN, class_name="small"), button("Close", ids.MORPH_CLOSE, class_name="small")],
                 className="button-row tight"),
    ], className="tool-panel")


def _tab_manual() -> html.Div:
    return html.Div([
        html.P("Type pixels as (x, y) pairs — any separators — and add them; upload a .txt, .csv or .json list; or "
               "set the image toolbar's click mode to \"add pixel\" and click pixels on the image.", className="hint"),
        dcc.Textarea(id=ids.PIXEL_TEXT, placeholder="(x1, y1), (x2, y2) …", className="textarea"),
        toggles(ids.PIXEL_OPTIONS, [{"label": "(row, col) order", "value": "rowcol"}, {"label": "1-based", "value": "onebased"}],
                []),
        html.Div([
            button("Add", ids.PIXEL_ADD, title="Add the typed pixels to the list"),
            dcc.Upload(button("Upload list…", "pixel-upload-button"), id=ids.PIXEL_UPLOAD, accept=".txt,.csv,.json",
                       className="upload", multiple=False),
            button("Clear", ids.PIXEL_CLEAR, title="Empty the list"),
        ], className="button-row tight"),
        toggles(ids.PIXEL_SIMILAR, [{"label": "a click also adds the neighbors of similar intensity", "value": "similar"}],
                []),
        html.Div([
            field("Radius", number(ids.PIXEL_RADIUS, 50, step=1, min_=1), "px"),
            field("Variation", number(ids.PIXEL_VARIATION, 50, step=1, min_=0), "%"),
        ], className="fields"),
        note(ids.PIXEL_COUNT, "No pixels in the list."),
        html.Pre("", id=ids.PIXEL_LIST, className="pixel-list"),
    ], className="tool-panel")


def _tab_outlier() -> html.Div:
    return html.Div([
        html.Div([
            field("Target", dropdown(ids.OUTLIER_TARGET, [{"label": v, "value": k} for k, v in OUTLIER_TARGETS.items()],
                                     "rings"), half=True),
            field("Method", dropdown(ids.OUTLIER_METHOD, [{"label": v, "value": k} for k, v in OUTLIER_METHODS.items()],
                                     "percentile"), half=True),
            field("Cutoff", number(ids.OUTLIER_CUTOFF, 3.0, min_=0), "σ",
                  title="Pixels farther than this many deviations from the reference are flagged"),
            html.Div([html.Label(OUTLIER_NUM_LABELS["rings"], id=ids.OUTLIER_NUM_LABEL),
                      number(ids.OUTLIER_NUM, OUTLIER_NUM_DEFAULTS["rings"], step=1, min_=1), html.Span("", className="unit")],
                     className="field", title="Number of q rings, or the box size in pixels"),
        ], className="fields"),
        html.P(OUTLIER_INFO[("rings", "percentile")], className="hint", id="outlier-info"),
        dcc.Graph(id=ids.OUTLIER_GRAPH, figure=placeholder_figure("Evaluate to see the profiles."),
                  config={"displaylogo": False, "displayModeBar": False}, className="result-graph"),
    ], className="tool-panel")


def _tab_parametrize(model) -> html.Div:
    maps = list(model.qmap.keys()) if model.is_ready() and model.qmap else []
    return html.Div([
        html.P("Keep the pixels whose geometry map lies in a range; rows are combined in order with their logic. "
               "Each row is a group for group-index sub-partitioning (rows must not overlap).", className="hint"),
        html.Div([
            field("Map", dropdown(ids.PARAM_MAP, maps, maps[0] if maps else None, placeholder="load a file first"),
                  half=True),
            field("Logic", dropdown(ids.PARAM_LOGIC, ["AND", "OR"], "AND"), half=True,
                  title="How this row combines with the rows above it"),
        ], className="fields"),
        note(ids.PARAM_RANGE, "", class_name="muted"),
        html.Div([
            field("Begin", number(ids.PARAM_BEGIN, None), ""),
            field("End", number(ids.PARAM_END, None), ""),
        ], className="fields"),
        html.Div([button("Add row", ids.PARAM_ADD, title="Add the constraint to the table")], className="button-row tight"),
        table(ids.PARAM_TABLE,
              [{"id": "group", "name": "group"}, {"id": "map", "name": "map"}, {"id": "logic", "name": "logic"},
               {"id": "begin", "name": "begin", "type": "numeric"}, {"id": "end", "name": "end", "type": "numeric"},
               {"id": "unit", "name": "unit"}],
              row_deletable=True,
              style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ("map", "logic", "unit")]),
        html.Div([
            button("Save…", ids.PARAM_SAVE, class_name="small", title="Download the rows as JSON"),
            dcc.Upload(button("Load…", "param-upload-button", class_name="small"), id=ids.PARAM_UPLOAD, accept=".json",
                       className="upload", multiple=False),
            button("Clear", ids.PARAM_CLEAR, class_name="small"),
        ], className="button-row tight"),
        dcc.Download(id=ids.PARAM_DOWNLOAD),
    ], className="tool-panel")


def mask_card(model) -> html.Div:
    """The Mask card: the Evaluate / Apply / Undo / Redo / Reset buttons in its title line,
    the status line and the six tabs."""
    actions = [
        button("Evaluate", ids.MASK_EVALUATE, primary=True, class_name="small",
               title="Build the mask of the active tab and preview it (the working mask is not changed)"),
        button("Apply", ids.MASK_APPLY, disabled=True, class_name="small",
               title="Combine the evaluated mask into the working mask"),
        button("Undo", ids.MASK_UNDO, class_name="small sep", title="Undo the last apply"),
        button("Redo", ids.MASK_REDO, class_name="small"),
        button("Reset", ids.MASK_RESET, class_name="small", title="Back to the initial mask (the blemish map only)"),
    ]
    tabs = dcc.Tabs(id=ids.MASK_TABS, value="threshold", className="tabs", children=[
        dcc.Tab(label="Files", value="files", children=_tab_files(), className="tab", selected_className="tab--selected"),
        dcc.Tab(label="Draw", value="draw", children=_tab_draw(), className="tab", selected_className="tab--selected"),
        dcc.Tab(label="Threshold", value="threshold", children=_tab_threshold(), className="tab",
                selected_className="tab--selected"),
        dcc.Tab(label="Manual", value="manual", children=_tab_manual(), className="tab", selected_className="tab--selected"),
        dcc.Tab(label="Outlier", value="outlier", children=_tab_outlier(), className="tab",
                selected_className="tab--selected"),
        dcc.Tab(label="Parametrize", value="parametrize", children=_tab_parametrize(model), className="tab",
                selected_className="tab--selected"),
    ])
    return card("Mask", note(ids.MASK_STATUS), tabs, actions=actions)
