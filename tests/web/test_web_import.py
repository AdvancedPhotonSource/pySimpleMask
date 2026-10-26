# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The web package: its singletons, its layout, its callbacks register, and it loads no Qt."""

import json
import subprocess
import sys

import pytest

dash = pytest.importorskip("dash")
import flask  # noqa: E402
from dash import html  # noqa: E402

from pysimplemask.core.model import SimpleMaskModel  # noqa: E402
from pysimplemask.web import ids  # noqa: E402

REQUIRED_IDS = {
    ids.ACTIVE, ids.LOADED, ids.VIEW, ids.META, ids.EVALUATED, ids.PIXELS, ids.STATUS,
    ids.FOLDER, ids.FILE_FILTER, ids.FILE_TABLE, ids.FILE_PATH, ids.BEAMLINE, ids.BEGIN_IDX, ids.NUM_FRAMES,
    ids.METADATA_FNAME, ids.LOAD, ids.UPLOAD, ids.META_CARD, ids.UPDATE_PARAMS, ids.FIND_CENTER, ids.BEAMSTOP,
    ids.GOTO_MAX, ids.SWAP_XY,
    ids.CHANNEL, ids.COLORMAP, ids.SCALE, ids.CONTRAST, ids.SHOW_CENTER, ids.PICK, ids.FRAME, ids.FRAME_AVG, ids.IMAGE,
    ids.READOUT,
    ids.MASK_TABS, ids.MASK_EVALUATE, ids.MASK_APPLY, ids.MASK_UNDO, ids.MASK_REDO, ids.MASK_RESET, ids.MASK_STATUS,
    ids.MASKFILE_PATH, ids.MASKFILE_KEY, ids.BLEMISH_PATH, ids.BLEMISH_KEY,
    ids.DRAW_SHAPE, ids.DRAW_MODE, ids.DRAW_TABLE, ids.DRAW_CLEAR,
    ids.THRESH_LOW_ON, ids.THRESH_LOW, ids.THRESH_LOW_PRESET, ids.THRESH_HIGH_ON, ids.THRESH_HIGH,
    ids.THRESH_HIGH_PRESET, ids.MORPH_ERODE, ids.MORPH_DILATE, ids.MORPH_OPEN, ids.MORPH_CLOSE,
    ids.PIXEL_TEXT, ids.PIXEL_ADD, ids.PIXEL_OPTIONS, ids.PIXEL_UPLOAD, ids.PIXEL_SIMILAR, ids.PIXEL_RADIUS,
    ids.PIXEL_VARIATION, ids.PIXEL_LIST, ids.PIXEL_COUNT, ids.PIXEL_CLEAR,
    ids.OUTLIER_TARGET, ids.OUTLIER_METHOD, ids.OUTLIER_CUTOFF, ids.OUTLIER_NUM, ids.OUTLIER_NUM_LABEL,
    ids.OUTLIER_GRAPH,
    ids.PARAM_MAP, ids.PARAM_RANGE, ids.PARAM_BEGIN, ids.PARAM_END, ids.PARAM_LOGIC, ids.PARAM_ADD, ids.PARAM_TABLE,
    ids.PARAM_SAVE, ids.PARAM_DOWNLOAD, ids.PARAM_UPLOAD, ids.PARAM_CLEAR,
    ids.PARTITION_TABS, ids.GROUPINDEX, ids.COMPUTE, ids.PARTITION_STATUS,
    ids.QPHI_DQ, ids.QPHI_SQ, ids.QPHI_DP, ids.QPHI_SP, ids.QPHI_STYLE, ids.QPHI_OFFSET, ids.QPHI_FOLD,
    ids.XY_DX, ids.XY_SX, ids.XY_DY, ids.XY_SY, ids.EQ_DQ, ids.EQ_SQ, ids.EQ_DP, ids.EQ_SP,
    ids.GEN_MAP0, ids.GEN_MAP1, ids.GEN_DN0, ids.GEN_SN0, ids.GEN_DN1, ids.GEN_SN1, ids.GEN_STYLE,
    ids.SAVE_PATH, ids.SAVE_QMAP, ids.SAVE_MASK, ids.SAVE_REPORT, ids.DOWNLOAD_QMAP, ids.DOWNLOAD_MASK,
    ids.DOWNLOAD_REPORT, ids.DOWNLOAD, ids.REPORT_ORIENTATION, ids.REPORT_PREVIEW_BTN, ids.REPORT_PREVIEW,
    ids.SAVE_STATUS,
}


def collect_ids(component, found):
    cid = getattr(component, "id", None)
    if isinstance(cid, str):
        found.add(cid)
    children = getattr(component, "children", None)
    if children is None:
        return
    for child in children if isinstance(children, (list, tuple)) else [children]:
        collect_ids(child, found)


def test_singletons(web_app):
    assert isinstance(web_app.server, flask.Flask)
    assert isinstance(web_app.app, dash.Dash)
    assert isinstance(web_app.model, SimpleMaskModel)
    assert callable(web_app.main_web)


def test_configure_opens_the_folder_or_the_file(web_app, synthetic_file, tmp_path):
    web_app.configure(path=str(tmp_path))
    assert web_app.settings["root"] == str(tmp_path) and web_app.settings["initial_path"] == ""
    web_app.configure(path=synthetic_file)
    assert web_app.settings["root"] == str(tmp_path) and web_app.settings["initial_path"] == synthetic_file


def test_layout_has_every_component(web_app):
    from pysimplemask.web.layout import build_layout

    page = build_layout(web_app.model, web_app.settings)
    assert isinstance(page, html.Div)
    found = set()
    collect_ids(page, found)
    assert not REQUIRED_IDS - found


def test_layout_reflects_a_loaded_file(loaded, web_app, synthetic_file):
    from pysimplemask.web.layout import build_layout

    page = build_layout(web_app.model, web_app.settings)
    found = set()
    collect_ids(page, found)
    assert ids.META_FIELD not in found           # pattern ids are dicts, not strings
    assert page.children[0].data == synthetic_file  # the ACTIVE store
    assert any(isinstance(getattr(c, "id", None), dict) and c.id.get("type") == ids.META_FIELD
               for c in _walk(page))


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    for child in children if isinstance(children, (list, tuple)) else [children]:
        yield from _walk(child)


def test_dash_serves_layout_and_dependencies(web_app):
    client = web_app.app.server.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/_dash-layout").status_code == 200
    deps = json.loads(client.get("/_dash-dependencies").data)
    assert len(deps) >= 30
    assert client.get("/resources/logo.svg").status_code == 200
    assert client.get("/assets/style.css").status_code == 200


def test_trusted_hosts(web_app):
    assert web_app.trusted_hosts("127.0.0.1") == list(web_app.LOOPBACK_HOSTS)
    assert "10.1.2.3" in web_app.trusted_hosts("10.1.2.3")
    assert web_app.trusted_hosts("0.0.0.0") is None
    assert web_app.is_loopback("localhost") and web_app.is_loopback("::1") and not web_app.is_loopback("10.0.0.1")


def test_web_imports_no_qt():
    code = (
        "import sys; from pysimplemask.web import server; server.configure('/tmp'); "
        "import pysimplemask.web.callbacks, pysimplemask.web.mask_callbacks, pysimplemask.web.partition_callbacks; "
        "qt = [m for m in sys.modules if m.startswith(('PySide6', 'PyQt', 'pyqtgraph'))]; "
        "assert not qt, qt"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
