# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The drawn shapes: Plotly relayout events → table rows → Plotly shapes and core polygons."""

import numpy as np
import pytest

dash = pytest.importorskip("dash")

from pysimplemask.web.shapes import (  # noqa: E402
    layout_shapes,
    parse_path,
    renumber,
    rows_after_relayout,
    rows_to_mask,
    rows_to_rois,
    shape_center,
)

RECT = {"type": "rect", "x0": 5.0, "y0": 5.0, "x1": 10.0, "y1": 12.0}
CIRCLE = {"type": "circle", "x0": 6.0, "y0": 4.0, "x1": 14.0, "y1": 16.0}
PATH = {"type": "path", "path": "M5,5L15,5L10,15Z"}


def test_a_drawn_shape_adds_a_row_with_the_current_mode():
    rows = rows_after_relayout({"shapes": [RECT]}, [], "exclusive")
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "rect" and row["mode"] == "exclusive" and row["group"] == 0
    assert row["center"] == "(8.5, 7.5)" and row["id"] == "s1"
    # the same list again (Plotly re-reports it with the shape named) changes nothing
    again = rows_after_relayout({"shapes": [dict(RECT, name="s1")]}, rows, "inclusive")
    assert again is None


def test_inclusive_rows_are_numbered_in_order():
    rows = rows_after_relayout({"shapes": [RECT]}, [], "inclusive")
    rows = rows_after_relayout({"shapes": [dict(RECT, name="s1"), CIRCLE]}, rows, "exclusive")
    rows = rows_after_relayout({"shapes": [dict(RECT, name="s1"), dict(CIRCLE, name="s2"), PATH]}, rows, "inclusive")
    assert [(r["kind"], r["mode"], r["group"]) for r in rows] == [
        ("rect", "inclusive", 1), ("ellipse", "exclusive", 0), ("polygon", "inclusive", 2)]
    rows[0]["mode"] = "exclusive"                     # edited in the table
    assert [r["group"] for r in renumber(rows)] == [0, 0, 1]


def test_erasing_and_editing_shapes():
    rows = rows_after_relayout({"shapes": [RECT, CIRCLE]}, [], "exclusive")
    assert len(rows) == 2
    erased = rows_after_relayout({"shapes": [dict(CIRCLE, name="s2")]}, rows, "exclusive")
    assert [r["id"] for r in erased] == ["s2"]
    moved = rows_after_relayout({"shapes[0].x0": 1.0, "shapes[0].x1": 3.0}, erased, "exclusive")
    assert moved[0]["x0"] == 1.0 and moved[0]["x1"] == 3.0 and moved[0]["center"] == "(10.0, 2.0)"
    assert rows_after_relayout({"xaxis.range[0]": 0}, moved, "exclusive") is None      # a zoom: not a shape
    assert rows_after_relayout(None, moved, "exclusive") is None


def test_layout_shapes_follow_the_rows():
    rows = rows_after_relayout({"shapes": [RECT, PATH]}, [], "inclusive")
    shapes = layout_shapes(rows)
    assert [s["type"] for s in shapes] == ["rect", "path"]
    assert [s["name"] for s in shapes] == ["s1", "s2"]
    assert shapes[0]["label"]["text"] == "1" and shapes[1]["label"]["text"] == "2"
    assert shapes[0]["line"]["dash"] == "dash" and shapes[0]["editable"]


def test_rows_to_rois_and_mask():
    rows = rows_after_relayout({"shapes": [RECT, CIRCLE, PATH]}, [], "exclusive")
    rois = rows_to_rois(rows)
    assert [len(r.vertices) for r in rois] == [4, 180, 3]
    assert all(r.mode == "exclusive" and r.group_index == 0 for r in rois)
    mask = rows_to_mask(rows[:1], (20, 20))
    assert not mask[8, 7] and mask[0, 0]                 # inside the rectangle masked, outside kept
    assert rows_to_mask([], (4, 4)).all()
    inclusive = rows_after_relayout({"shapes": [RECT]}, [], "inclusive")
    mask = rows_to_mask(inclusive, (20, 20))
    assert mask[8, 7] and not mask[0, 0]
    assert rows_to_rois(inclusive)[0].group_index == 1


def test_parse_path_and_center():
    verts = parse_path("M248.1,123.4L300,150L260.5,170.25Z")
    assert verts.shape == (3, 2) and np.allclose(verts[0], (123.4, 248.1))     # (row, col)
    assert parse_path("").shape == (0, 2)
    assert shape_center({"kind": "polygon", "path": "M0,0L10,0L10,10L0,10Z"}) == (5.0, 5.0)
