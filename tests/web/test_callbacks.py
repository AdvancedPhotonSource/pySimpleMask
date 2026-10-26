# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The callbacks, called directly on the model singleton with a synthetic file: load, metadata
and beam center, the image, the mask bar and tabs, the partition, the output."""

import base64
import json
import os

import h5py
import numpy as np
import pytest

dash = pytest.importorskip("dash")
from dash import no_update  # noqa: E402
from dash.exceptions import PreventUpdate  # noqa: E402

from pysimplemask.web import ids  # noqa: E402

from .conftest import set_trigger  # noqa: E402


@pytest.fixture
def cb(web_app):
    from pysimplemask.web import callbacks, mask_callbacks, partition_callbacks

    return callbacks, mask_callbacks, partition_callbacks


def _load(cb, path, beamline="APS_8IDI"):
    set_trigger(ids.LOAD)
    return cb[0].load_file(1, None, None, path, beamline, 0, 0, "")


# ── load ──────────────────────────────────────────────────────────────────────────────────────────

def test_load_file_and_after_load(cb, web_app, synthetic_file):
    callbacks = cb[0]
    active, loaded, note, status, _path = _load(cb, synthetic_file)
    assert active == synthetic_file and loaded and note == "" and status.startswith("scan_0001.h5")
    assert web_app.model.shape == (32, 40)
    out = callbacks.after_load(loaded, active)
    options, channel, frame_max, frame, avg_max, avg = out[:6]
    assert channel == "scattering * mask"
    assert options[-1]["value"] == "rawdata" and not options[-1]["disabled"]      # 4 raw frames
    assert (frame_max, frame, avg_max, avg) == (3, 0, 4, 1)
    pixels, evaluated, save_path = out[6:9]
    assert pixels == [] and evaluated is None and save_path == os.path.splitext(synthetic_file)[0]
    param_options, param_value = out[9:11]
    assert param_value == "q" or param_value in [o["value"] for o in param_options]


def test_load_file_errors(cb, tmp_path):
    set_trigger(ids.LOAD)
    assert cb[0].load_file(1, None, None, "", "APS_8IDI", 0, 0, "")[2].startswith("Give the path")
    assert "Not a file" in cb[0].load_file(1, None, None, str(tmp_path / "nope.h5"), "APS_8IDI", 0, 0, "")[2]


def test_upload_writes_the_file_and_loads_it(cb, synthetic_file):
    with open(synthetic_file, "rb") as f:
        contents = "data:application/octet-stream;base64," + base64.b64encode(f.read()).decode()
    set_trigger(ids.UPLOAD, "contents")
    active, _loaded, note, status, path = cb[0].load_file(0, contents, "uploaded.h5", "", "APS_8IDI", 0, 0, "")
    assert os.path.basename(active) == "uploaded.h5" and os.path.isfile(active) and note == ""
    assert path == active and status.startswith("uploaded.h5")


# ── browsing ──────────────────────────────────────────────────────────────────────────────────────

def test_browse_and_navigate(cb, synthetic_file, tmp_path):
    callbacks = cb[0]
    set_trigger(ids.FOLDER, "value")
    rows, hint = callbacks.list_files(str(tmp_path), "", 0)
    files = [r for r in rows if r["kind"] == "file"]
    assert files[0]["id"] == synthetic_file and "Click a file" in hint
    set_trigger(ids.FILE_TABLE, "active_cell")
    folder, path, cell = callbacks.navigate({"row": rows.index(files[0]), "column": 0}, 0, rows, str(tmp_path))
    assert folder is no_update and path == synthetic_file and cell is None
    folder, path, cell = callbacks.navigate({"row": 0, "column": 0}, 0, rows, str(tmp_path))   # the ".." row
    assert folder == str(tmp_path.parent) and path is no_update
    set_trigger(ids.FOLDER_UP)
    folder, _, _ = callbacks.navigate(None, 1, rows, str(tmp_path))
    assert folder == str(tmp_path.parent)


# ── metadata and beam center ──────────────────────────────────────────────────────────────────────

def test_metadata_fill_and_update(cb, loaded):
    callbacks = cb[0]
    children, shown = callbacks.fill_metadata(1)
    assert "beam_center_x" in shown and children
    fields = [{"type": ids.META_FIELD, "key": k} for k in shown]
    values = [shown[k] for k in shown]
    values[list(shown).index("beam_center_x")] = 7.0
    meta, view, note = callbacks.update_parameters(1, values, fields)
    assert meta and view and "updated" in note
    assert loaded.dset.metadata["beam_center_x"] == 7.0


def test_beam_center_actions(cb, loaded):
    callbacks = cb[0]
    set_trigger(ids.GOTO_MAX)
    meta, view, note = callbacks.beam_center(0, 1, 0, 0)
    assert meta and view and "brightest" in note
    row, col = loaded.get_center("vh")
    assert abs(row - 15) <= 2 and abs(col - 20) <= 2             # the synthetic peak
    set_trigger(ids.SWAP_XY)
    callbacks.beam_center(0, 1, 1, 0)
    assert loaded.get_center("vh") == pytest.approx((col, row))
    callbacks.beam_center(0, 1, 2, 0)                            # swap back
    set_trigger(ids.FIND_CENTER)
    meta, view, note = callbacks.beam_center(1, 1, 2, 6)
    assert "Center found" in note and "6 px beamstop" in note
    assert not loaded.mask.all()                                  # the beamstop masked pixels


def test_click_sets_the_center_or_adds_pixels(cb, loaded):
    callbacks = cb[0]
    click = {"points": [{"x": 11, "y": 9}]}
    with pytest.raises(PreventUpdate):
        callbacks.on_click(click, "none", [], [], 50, 50)
    _meta, _view, _note, pixels = callbacks.on_click(click, "center", [], [], 50, 50)
    assert loaded.get_center("vh") == pytest.approx((9.0, 11.0)) and pixels is no_update
    out = callbacks.on_click(click, "pixel", [[1, 1]], [], 50, 50)
    assert out[3] == [[1, 1], [11, 9]]
    out = callbacks.on_click(click, "pixel", [], ["similar"], 3, 50)
    assert [11, 9] in out[3] and len(out[3]) > 1


# ── the image ─────────────────────────────────────────────────────────────────────────────────────

def test_draw_image_channels(cb, loaded, synthetic_file):
    callbacks = cb[0]
    for channel in ("scattering", "scattering * mask", "mask", "preview", "dqmap_partition", "q", "phi"):
        fig, style, total = callbacks.draw_image(1, channel, "viridis", "log", [0, 100], ["center"], 0, 1, [], "off",
                                                 "exclusive", synthetic_file)
        assert fig.data[0].type == "image", channel
        assert style == {"display": "none"} and total is no_update
    fig, style, total = callbacks.draw_image(1, "rawdata", "jet", "linear", [1, 99], [], 2, 2, [], "rect",
                                             "inclusive", synthetic_file)
    assert style == {"display": "flex"} and fig.layout.dragmode == "drawrect" and total == "of 2"
    assert fig.layout.newshape.line.dash == "dash"
    rows = [{"id": "s1", "kind": "rect", "mode": "exclusive", "x0": 1, "y0": 1, "x1": 5, "y1": 5, "path": ""}]
    fig, _, _ = callbacks.draw_image(1, "unknown-channel", "viridis", "log", [0, 100], [], 0, 1, rows, "off",
                                     "exclusive", synthetic_file)
    assert len(fig.layout.shapes) == 1


def test_draw_image_before_a_load(cb, web_app):
    web_app.model.dset = None
    fig, _, _ = cb[0].draw_image(0, "scattering", "viridis", "log", [0, 100], [], 0, 1, [], "off", "exclusive", None)
    assert fig.layout.annotations[0].text.startswith("Load a file")


def test_readout(cb, loaded):
    assert cb[0].readout({"points": [{"x": 3, "y": 4}]}, "scattering").startswith("x 3, y 4")
    with pytest.raises(PreventUpdate):
        cb[0].readout(None, "scattering")


# ── the mask bar and tabs ─────────────────────────────────────────────────────────────────────────

def _evaluate(mask_callbacks, tab, **kw):
    args = dict(maskfile=None, maskfile_key=None, blemish=None, blemish_key=None, low_on=["on"], low=0,
                high_on=["on"], high=1e8, rows=[], pixels=[], outlier_target="rings", outlier_method="percentile",
                outlier_cutoff=3.0, outlier_num=8, constraints=[])
    args.update(kw)
    return mask_callbacks.mask_evaluate(
        1, tab, args["maskfile"], args["maskfile_key"], args["blemish"], args["blemish_key"], args["low_on"],
        args["low"], args["high_on"], args["high"], args["rows"], args["pixels"], args["outlier_target"],
        args["outlier_method"], args["outlier_cutoff"], args["outlier_num"], args["constraints"])


def test_threshold_evaluate_apply_undo(cb, loaded):
    mask_callbacks = cb[1]
    _view, channel, status, evaluated, figure = _evaluate(mask_callbacks, "threshold", high=50000)
    assert channel == "preview" and evaluated == "threshold" and figure is no_update
    assert "Evaluated" in status
    assert mask_callbacks.apply_state("threshold") == (False, "button small primary", "button small")
    assert mask_callbacks.apply_state(None) == (True, "button small", "button small primary")
    out = mask_callbacks.mask_apply(1, "threshold", "rings", "percentile", 3.0, 8)
    assert out[1] == "scattering * mask" and out[3] is None and "1 px masked" in out[2]
    assert not loaded.mask[3, 5]                       # the hot pixel
    set_trigger(ids.MASK_UNDO)
    out = mask_callbacks.mask_history(1, 0, 0)
    assert out[1] == "mask" and loaded.mask.all()
    set_trigger(ids.MASK_REDO)
    mask_callbacks.mask_history(1, 1, 0)
    assert not loaded.mask[3, 5]
    set_trigger(ids.MASK_RESET)
    mask_callbacks.mask_history(1, 1, 1)
    assert loaded.mask.all()
    assert mask_callbacks.mask_apply(1, None, "rings", "percentile", 3.0, 8)[2] == "Evaluate a mask first."


def test_morphology_edits_the_candidate_only(cb, loaded):
    mask_callbacks = cb[1]
    set_trigger(ids.MORPH_DILATE)
    assert mask_callbacks.morphology(0, 1, 0, 0)[2] == "Evaluate the threshold first."
    _evaluate(mask_callbacks, "threshold", high=50000)
    before = int((~loaded.mask_kernel.workers["mask_threshold"].get_mask()).sum())
    _view, channel, _status, evaluated = mask_callbacks.morphology(0, 1, 0, 0)
    after = int((~loaded.mask_kernel.workers["mask_threshold"].get_mask()).sum())
    assert after > before and channel == "preview" and evaluated == "threshold"
    assert loaded.mask.all()                            # the working mask is untouched until Apply


def test_threshold_presets(cb):
    set_trigger(ids.THRESH_HIGH_PRESET, "value")
    assert cb[1].threshold_presets("none", "uint16") == (no_update, 65535)
    set_trigger(ids.THRESH_LOW_PRESET, "value")
    assert cb[1].threshold_presets("0", "uint16") == (0, no_update)
    with pytest.raises(PreventUpdate):
        cb[1].threshold_presets("none", "uint16")


def test_draw_tab(cb, loaded):
    mask_callbacks = cb[1]
    rect = {"type": "rect", "x0": 2.0, "y0": 2.0, "x1": 8.0, "y1": 9.0}
    set_trigger(ids.IMAGE, "relayoutData")
    rows = mask_callbacks.edit_shapes({"shapes": [rect]}, [], 0, 0, "inclusive")
    assert len(rows) == 1 and rows[0]["group"] == 1
    set_trigger(ids.DRAW_TABLE, "data")
    with pytest.raises(PreventUpdate):
        mask_callbacks.edit_shapes(None, rows, 0, 0, "inclusive")
    edited = [dict(rows[0], mode="exclusive")]
    assert mask_callbacks.edit_shapes(None, edited, 0, 0, "inclusive")[0]["group"] == 0
    _view, _channel, _status, evaluated, _ = _evaluate(mask_callbacks, "draw", rows=rows)
    assert evaluated == "draw" and loaded.get_draw_group_count() == 1
    mask_callbacks.mask_apply(1, "draw", "rings", "percentile", 3.0, 8)
    assert loaded.mask[5, 5] and not loaded.mask[20, 30]          # only the inside of the inclusive shape kept
    patch = mask_callbacks.draw_shapes(rows)
    assert patch is not None
    set_trigger(ids.DRAW_CLEAR)
    assert mask_callbacks.edit_shapes(None, rows, 1, 0, "inclusive") == []
    assert "draw a shape" in _evaluate(mask_callbacks, "draw", rows=[])[2]
    assert mask_callbacks.set_dragmode("ellipse", "inclusive") is not None


def test_manual_tab(cb, loaded):
    mask_callbacks = cb[1]
    set_trigger(ids.PIXEL_ADD)
    pixels, text, status = mask_callbacks.edit_pixels(1, None, 0, None, "(1,2) (3,4)", [], [])
    assert pixels == [[1, 2], [3, 4]] and text == ""
    set_trigger(ids.PIXEL_UPLOAD, "contents")
    content = "data:text/plain;base64," + base64.b64encode(b"5,6\n").decode()
    pixels, _, status = mask_callbacks.edit_pixels(1, content, 0, "bad.csv", "", ["rowcol"], pixels)
    assert pixels[-1] == [6, 5] and "1 pixels read" in status
    assert mask_callbacks.show_pixels(pixels)[0].startswith("3 pixels")
    _view, _channel, status, _evaluated, _ = _evaluate(mask_callbacks, "manual", pixels=pixels)
    out = mask_callbacks.mask_apply(1, "manual", "rings", "percentile", 3.0, 8)
    assert out[4] == [] and not loaded.mask[2, 1] and not loaded.mask[5, 6]
    set_trigger(ids.PIXEL_CLEAR)
    assert mask_callbacks.edit_pixels(0, None, 1, None, "", [], pixels)[0] == []
    assert "empty" in _evaluate(mask_callbacks, "manual", pixels=[])[2]


def test_outlier_tab(cb, loaded):
    mask_callbacks = cb[1]
    set_trigger(ids.OUTLIER_TARGET, "value")
    label, num, info = mask_callbacks.outlier_controls("boxes", "mad")
    assert label == "box size" and num == 32 and "boxes" in info.lower()
    for target in ("rings", "boxes"):
        _view, _channel, _status, evaluated, figure = _evaluate(mask_callbacks, "outlier", outlier_target=target,
                                                             outlier_num=8)
        assert evaluated == "outlier" and len(figure.data) == 3, target
    out = mask_callbacks.mask_apply(1, "outlier", "rings", "percentile", 3.0, 8)
    assert out[1] == "scattering * mask" and len(out[5].data) == 3        # the profiles follow the new mask


def test_parametrize_tab(cb, loaded, tmp_path):
    mask_callbacks = cb[1]
    text, begin, end = mask_callbacks.param_range("q", 1)
    assert "q spans" in text and begin < end
    set_trigger(ids.PARAM_ADD)
    rows, _ = mask_callbacks.edit_constraints(1, None, 0, [], None, "q", end, begin + (end - begin) / 2, "AND")
    assert rows[0]["group"] == 1 and rows[0]["begin"] < rows[0]["end"]      # ends sorted
    rows, _ = mask_callbacks.edit_constraints(2, None, 0, rows, None, "phi", -30, 30, "AND")
    assert [r["group"] for r in rows] == [1, 2]
    set_trigger(ids.PARAM_TABLE, "data")
    assert mask_callbacks.edit_constraints(2, None, 0, rows[1:], None, "phi", -30, 30, "AND")[0][0]["group"] == 1
    _view, _channel, status, evaluated, _ = _evaluate(mask_callbacks, "parametrize", constraints=rows)
    assert evaluated == "parametrize" and loaded.get_parameter_group_count() == 2
    payload = mask_callbacks.save_constraints(1, rows)
    saved = json.loads(payload["content"])
    assert saved[0][0] == "q" and len(saved[0]) == 5
    set_trigger(ids.PARAM_UPLOAD, "contents")
    content = "data:application/json;base64," + base64.b64encode(json.dumps(saved).encode()).decode()
    rows2, status = mask_callbacks.edit_constraints(0, content, 0, [], "c.json", None, None, None, None)
    assert len(rows2) == 2 and "2 constraint rows" in status
    set_trigger(ids.PARAM_CLEAR)
    assert mask_callbacks.edit_constraints(0, None, 1, rows, None, None, None, None, None)[0] == []


def test_files_tab(cb, loaded, tmp_path):
    mask_callbacks = cb[1]
    mask_path = tmp_path / "mask.h5"
    with h5py.File(mask_path, "w") as h:
        h["/qmap/mask"] = np.ones((32, 40), dtype=np.uint8)
        h["/other"] = np.zeros((32, 40), dtype=np.uint8)
        h["/wrong"] = np.zeros((3, 3))
    options, value, disabled, *_ = mask_callbacks.mask_file_keys(str(mask_path), None, 1)
    assert value == "/qmap/mask" and {o["value"] for o in options} == {"/qmap/mask", "/other"} and not disabled
    assert mask_callbacks.mask_file_keys("/nope.tif", None, 1)[2]
    _view, _channel, _status, evaluated, _ = _evaluate(mask_callbacks, "files", maskfile=str(mask_path),
                                                    maskfile_key="/other")
    assert evaluated == "files"
    mask_callbacks.mask_apply(1, "files", "rings", "percentile", 3.0, 8)
    assert not loaded.mask.any()                                  # /other masks everything
    assert "not a file" in _evaluate(mask_callbacks, "files", maskfile="/nope.h5")[2]
    assert "give a mask file" in _evaluate(mask_callbacks, "files")[2]


# ── partition and output ──────────────────────────────────────────────────────────────────────────

def _values(**overrides):
    base = {ids.QPHI_DQ: 2, ids.QPHI_SQ: 5, ids.QPHI_DP: 4, ids.QPHI_SP: 8, ids.QPHI_STYLE: "linear",
            ids.QPHI_OFFSET: 0.0, ids.QPHI_FOLD: 1, ids.XY_DX: 2, ids.XY_SX: 4, ids.XY_DY: 2, ids.XY_SY: 4,
            ids.EQ_DQ: 2, ids.EQ_SQ: 4, ids.EQ_DP: 2, ids.EQ_SP: 4, ids.GEN_MAP0: "x", ids.GEN_MAP1: "y",
            ids.GEN_DN0: 2, ids.GEN_SN0: 4, ids.GEN_DN1: 2, ids.GEN_SN1: 4, ids.GEN_STYLE: "linear"}
    base.update(overrides)
    from pysimplemask.web.partition_callbacks import _VALUE_IDS
    return [base[i] for i in _VALUE_IDS]


def test_compute_partition_and_static_write_back(cb, loaded):
    partition_callbacks = cb[2]
    out = partition_callbacks.compute(1, "q-phi", [], None, *_values())
    _view, channel, status = out[:3]
    assert channel == "dqmap_partition" and "2 dynamic bins" not in status and "computed" in status
    written = [v for v in out[3:] if v is not no_update]
    assert written == [6, 8]                                     # 5 static q raised to a multiple of 2 dynamic
    assert loaded.new_partition is not None
    for tab in ("xy-mesh", "ellipse", "general"):
        assert "computed" in partition_callbacks.compute(1, tab, [], None, *_values())[2], tab
    assert "differ" in partition_callbacks.compute(1, "general", [], None, *_values(**{ids.GEN_MAP1: "x"}))[2]
    assert "not applied" in partition_callbacks.compute(1, "q-phi", [], "threshold", *_values())[2]


def test_groupindex_subpartition(cb, loaded):
    mask_callbacks, partition_callbacks = cb[1], cb[2]
    options, value = partition_callbacks.refresh_groups(1, ["on"])
    assert options[0]["disabled"] and value == []
    _text, begin, end = mask_callbacks.param_range("q", 1)
    mid = begin + (end - begin) / 2
    rows = [{"group": 1, "map": "q", "logic": "AND", "unit": "", "begin": begin, "end": mid},
            {"group": 2, "map": "q", "logic": "OR", "unit": "", "begin": mid + 1e-6, "end": end}]
    _evaluate(mask_callbacks, "parametrize", constraints=rows)
    mask_callbacks.mask_apply(1, "parametrize", "rings", "percentile", 3.0, 8)
    options, value = partition_callbacks.refresh_groups(2, ["on"])
    assert not options[0]["disabled"] and "(2 groups)" in options[0]["label"] and value == ["on"]
    defaults = partition_callbacks.groupindex_defaults(["on"], "q-phi")
    assert defaults[:4] == [1, 9, 1, 9] and defaults[4] is no_update
    with pytest.raises(PreventUpdate):
        partition_callbacks.groupindex_defaults([], "q-phi")
    out = partition_callbacks.compute(1, "q-phi", ["on"], None, *_values(**{ids.QPHI_DQ: 1, ids.QPHI_SQ: 3,
                                                                           ids.QPHI_DP: 1, ids.QPHI_SP: 2}))
    assert "computed" in out[2]
    assert int(loaded.new_partition["dynamic_roi_map"].max()) == 2            # one dynamic bin per group


def test_save_download_and_report(cb, loaded, tmp_path):
    partition_callbacks = cb[2]
    base = str(tmp_path / "out" / "result")
    set_trigger(ids.SAVE_QMAP)
    assert "compute a partition first" in partition_callbacks.save(1, 0, 0, base, "landscape")
    partition_callbacks.compute(1, "q-phi", [], None, *_values())
    assert partition_callbacks.save(1, 0, 0, base, "landscape") == f"Saved the qmap to {base}.hdf"
    with h5py.File(base + ".hdf", "r") as h:
        assert "/qmap/dynamic_roi_map" in h
    set_trigger(ids.SAVE_MASK)
    assert partition_callbacks.save(1, 1, 0, base, "landscape").endswith(".tif")
    set_trigger(ids.SAVE_REPORT)
    assert partition_callbacks.save(1, 1, 1, base, "portrait").endswith(".pdf")
    assert os.path.getsize(base + ".pdf") > 1000
    assert partition_callbacks.save(1, 1, 1, "", "landscape") == "Give an output path."
    set_trigger(ids.DOWNLOAD_QMAP)
    payload, status = partition_callbacks.download(1, 0, 0, base, "landscape")
    assert payload["filename"] == "result.hdf" and payload["base64"] and "Sent" in status
    set_trigger(ids.DOWNLOAD_MASK)
    assert partition_callbacks.download(1, 1, 0, "", "landscape")[0]["filename"] == "pysimplemask.tif"
    img, status = partition_callbacks.preview_report(1, "landscape")
    assert img.src.startswith("data:image/png;base64,") and "rendered" in status
