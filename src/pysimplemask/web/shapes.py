# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The ROIs drawn on the image (Draw tab) as rows of its table, and their Plotly shapes.

The table is the source of truth: a row is ``{"id", "kind", "mode", "x0", "y0", "x1", "y1",
"path", "group", "center"}`` — ``kind`` rect, ellipse or polygon; ``mode`` exclusive (the
region is masked out) or inclusive (only the regions of inclusive ROIs are kept);
``x0``…``y1`` the bounding box of a rect or ellipse, ``path`` the SVG path of a polygon,
all in pixel coordinates (x = column, y = row). ``group`` is the 1-based position among
the inclusive rows (0 for exclusive rows), the group index used for group-index
sub-partitioning, and ``center`` the center as text. Plotly reports a drawn, moved,
resized or erased shape through the graph's ``relayoutData``; :func:`rows_after_relayout`
turns that into the new rows, :func:`layout_shapes` draws the rows back on the image
and :func:`rows_to_rois` gives the core polygons to rasterize.
"""

from __future__ import annotations

import re

import numpy as np

from pysimplemask.core.rasterize import (
    RoiPolygon,
    ellipse_vertices,
    rasterize,
    rectangle_vertices,
)
from pysimplemask.web.figures import SHAPE_STYLE

KINDS = {"rect": "rect", "circle": "ellipse", "path": "polygon"}       # Plotly shape type → kind
PLOTLY_TYPES = {"rect": "rect", "ellipse": "circle", "polygon": "path"}
_SHAPE_EDIT = re.compile(r"^shapes\[(\d+)\]\.(x0|x1|y0|y1|path)$")
_PATH_POINT = re.compile(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_path(path: str) -> np.ndarray:
    """The vertices of an SVG path ``"M x,y L x,y … Z"`` as an (N, 2) array of (row, col)."""
    points = _PATH_POINT.findall(path or "")
    if not points:
        return np.empty((0, 2), dtype=float)
    return np.array([(float(y), float(x)) for x, y in points], dtype=float)


def shape_center(row: dict) -> tuple[float, float]:
    """``(row, col)`` of the center of a shape row."""
    if row.get("kind") == "polygon":
        verts = parse_path(row.get("path", ""))
        if len(verts) == 0:
            return float("nan"), float("nan")
        return float(verts[:, 0].mean()), float(verts[:, 1].mean())
    return (float(row["y0"]) + float(row["y1"])) / 2.0, (float(row["x0"]) + float(row["x1"])) / 2.0


def _center_text(row: dict) -> str:
    r, c = shape_center(row)
    return f"({r:.1f}, {c:.1f})"


def renumber(rows: list[dict]) -> list[dict]:
    """The rows with their group index (position among the inclusive rows) and center text."""
    out = []
    group = 0
    for row in rows:
        row = dict(row)
        row["mode"] = "inclusive" if row.get("mode") == "inclusive" else "exclusive"
        if row["mode"] == "inclusive":
            group += 1
            row["group"] = group
        else:
            row["group"] = 0
        row["center"] = _center_text(row)
        out.append(row)
    return out


def _next_id(rows: list[dict]) -> str:
    used = {str(r.get("id")) for r in rows}
    n = len(rows) + 1
    while f"s{n}" in used:
        n += 1
    return f"s{n}"


def row_from_shape(shape: dict, mode: str, rows: list[dict]) -> dict | None:
    """A new row for a Plotly shape dict just drawn (None for a shape type not supported)."""
    kind = KINDS.get(shape.get("type", ""))
    if kind is None:
        return None
    row = {"id": _next_id(rows), "kind": kind, "mode": mode, "x0": None, "y0": None, "x1": None, "y1": None,
           "path": ""}
    if kind == "polygon":
        row["path"] = str(shape.get("path", ""))
        if len(parse_path(row["path"])) < 3:
            return None
    else:
        for key in ("x0", "y0", "x1", "y1"):
            row[key] = float(shape[key])
    return row


def _same_geometry(row: dict, shape: dict) -> dict:
    """``row`` with the geometry of the Plotly ``shape`` reported for it."""
    row = dict(row)
    if row.get("kind") == "polygon":
        row["path"] = str(shape.get("path", row.get("path", "")))
    else:
        for key in ("x0", "y0", "x1", "y1"):
            if key in shape:
                row[key] = float(shape[key])
    return row


def rows_after_relayout(relayout: dict | None, rows: list[dict], mode: str) -> list[dict] | None:
    """The rows after a drawing action reported in the graph's ``relayoutData``, or None if
    it changed none: a new shape (unnamed) adds a row with ``mode``, an erased shape drops
    its row, a moved or resized shape (``shapes[i].x0`` …) updates its row."""
    if not relayout:
        return None
    rows = [dict(r) for r in rows or []]
    if "shapes" in relayout:
        shapes = [s for s in relayout.get("shapes") or [] if isinstance(s, dict)]
        by_name = {str(s.get("name")): s for s in shapes if s.get("name")}
        kept = [_same_geometry(r, by_name[str(r["id"])]) for r in rows if str(r["id"]) in by_name]
        for shape in shapes:
            if shape.get("name"):
                continue
            row = row_from_shape(shape, mode, kept)
            if row is not None:
                kept.append(row)
        out = renumber(kept)
        return out if out != renumber(rows) else None
    edits: dict[int, dict] = {}
    for key, value in relayout.items():
        match = _SHAPE_EDIT.match(key)
        if match:
            edits.setdefault(int(match[1]), {})[match[2]] = value
    if not edits:
        return None
    changed = False
    for index, fields in edits.items():
        if index >= len(rows):
            continue
        rows[index] = _same_geometry(rows[index], fields)
        changed = True
    return renumber(rows) if changed else None


def layout_shapes(rows: list[dict]) -> list[dict]:
    """The Plotly shapes drawing ``rows`` on the image, in row order (so ``shapes[i]``
    edits map to ``rows[i]``), named by row id, editable, styled by mode, inclusive ones
    labeled with their group index."""
    shapes = []
    for row in renumber(rows or []):
        style = SHAPE_STYLE["inclusive" if row["mode"] == "inclusive" else "exclusive"]
        shape = dict(type=PLOTLY_TYPES[row["kind"]], xref="x", yref="y", name=str(row["id"]), editable=True,
                     line=dict(style), fillcolor="rgba(255,255,255,0.06)", layer="above")
        if row["kind"] == "polygon":
            shape["path"] = row["path"]
        else:
            shape.update(x0=row["x0"], y0=row["y0"], x1=row["x1"], y1=row["y1"])
        if row["group"]:
            shape["label"] = dict(text=str(row["group"]), font=dict(color=style["color"], size=12),
                                  textposition="top left")
        shapes.append(shape)
    return shapes


def rows_to_rois(rows: list[dict]) -> list[RoiPolygon]:
    """The core polygons of ``rows``, inclusive ones carrying their group index."""
    rois = []
    for row in renumber(rows or []):
        if row["kind"] == "rect":
            cy, cx = shape_center(row)
            verts = rectangle_vertices(center=(cy, cx),
                                       size=(abs(float(row["y1"]) - float(row["y0"])),
                                             abs(float(row["x1"]) - float(row["x0"]))))
        elif row["kind"] == "ellipse":
            cy, cx = shape_center(row)
            verts = ellipse_vertices(center=(cy, cx),
                                     axes=(abs(float(row["y1"]) - float(row["y0"])) / 2.0,
                                           abs(float(row["x1"]) - float(row["x0"])) / 2.0))
        else:
            verts = parse_path(row["path"])
            if len(verts) < 3:
                continue
        rois.append(RoiPolygon(verts, row["mode"], row["group"]))
    return rois


def rows_to_mask(rows: list[dict], detector_shape: tuple[int, int]) -> np.ndarray:
    """The keep-mask (True = keep) of ``rows`` on an image of ``detector_shape``."""
    rois = rows_to_rois(rows)
    if not rois:
        return np.ones(detector_shape, dtype=bool)
    return rasterize(detector_shape, rois)
