# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The window as an agent drives it (offscreen): the tools, the socket, who acted."""

import base64
import inspect
import json
import os
import shutil
import stat
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QApplication, QDialog

from pysimplemask.agent import runtime
from pysimplemask.agent.tools import TOOLS_HASH, WINDOW_TOOLS
from pysimplemask.gui.control.action import ActionError
from pysimplemask.gui.control.agent_server import AgentServer
from pysimplemask.gui.control.agent_tools import AgentTools, check_arguments
from pysimplemask.gui.control.main_window import SimpleMaskGUI

SHAPE = (120, 140)          # rows, columns
CENTER_XY = (71.6, 55.3)    # x (column), y (row)
STOP = 9                    # radius of the beamstop's shadow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def rundir():
    path = tempfile.mkdtemp(prefix="psm-", dir="/tmp")
    yield runtime.Path(path)
    shutil.rmtree(path, ignore_errors=True)


def _scan(tmp_path, name="scan.h5"):
    """A ring pattern about CENTER_XY with the shadow of a beamstop."""
    yy, xx = np.indices(SHAPE)
    r = np.hypot(yy - CENTER_XY[1], xx - CENTER_XY[0])
    mean = 3000.0 / (1.0 + (r / 8.0) ** 3) + 0.5
    mean[r < STOP] = 0.0
    frames = np.random.default_rng(3).poisson(mean, size=(6, *SHAPE)).astype(np.uint16)
    path = tmp_path / name
    with h5py.File(path, "w") as h:
        h["/entry/data/data"] = frames
    return str(path)


@pytest.fixture
def session(qapp, tmp_path):
    """A window with the scan loaded, its dispatcher, and a way to call a
    tool as the client "tester"."""
    gui = SimpleMaskGUI()
    server = AgentServer(gui)
    gui.load_data(fname=_scan(tmp_path), beamline="APS_8IDI")

    def call(tool, client="c1", **arguments):
        return server.dispatch(tool, arguments, client_id=client, client_name="tester")

    call.gui, call.server, call.tmp = gui, server, tmp_path
    return call


def _in_thread(qapp, fn, timeout=30):
    """Run ``fn`` (a blocking client) while the window's event loop turns."""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except Exception as exc:  # noqa: BLE001  (handed to the test)
            box["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.time() + timeout
    while thread.is_alive() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.002)
    thread.join(1)
    assert not thread.is_alive(), "the client did not finish"
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ── the contract ──────────────────────────────────────────────────────────────

def test_every_tool_of_the_contract_is_carried_out_with_its_arguments():
    for tool in WINDOW_TOOLS:
        method = getattr(AgentTools, f"tool_{tool['name']}", None)
        assert method is not None, tool["name"]
        parameters = inspect.signature(method).parameters
        if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            continue        # passed on to an action, which checks them
        assert set(parameters) - {"self"} == set(tool["inputSchema"]["properties"]), tool["name"]
    carried = {name[5:] for name in dir(AgentTools) if name.startswith("tool_")}
    assert carried == {tool["name"] for tool in WINDOW_TOOLS}


def test_arguments_are_checked_against_the_schema():
    check_arguments("set_center", {"x": 3, "y": 4.5})
    for name, arguments, word in (
        ("set_center", {"x": 3}, "needs y"),
        ("set_center", {"x": "3", "y": 1}, "x must be a number"),
        ("set_center", {"x": True, "y": 1}, "x must be a number"),
        ("set_center", {"x": 1, "y": 1, "z": 1}, "no argument z"),
        ("find_center", {"start": "middle"}, "one of: current, brightest"),
        ("radial_profile", {"max_radius": 2}, "at least 5"),
        ("radial_profile", {"max_radius": 2.5}, "must be a integer"),
        ("mask_shape", {"shape": "circle", "radius": 0}, "more than 0"),
        ("mask_history", {"action": "undo", "confirm": "yes"}, "confirm must be a boolean"),
    ):
        with pytest.raises(ActionError, match=word):
            check_arguments(name, arguments)


# ── listening ─────────────────────────────────────────────────────────────────

def test_a_window_does_not_listen_by_itself(qapp):
    gui = SimpleMaskGUI()
    assert gui._agent_server is None
    assert gui.btn_agent.text() == "Agent off" and gui.btn_agent.property("agent") == "off"
    assert gui.agent_history_lines() == []


def test_start_announces_the_window_and_stop_takes_it_back(qapp, rundir):
    gui = SimpleMaskGUI()
    assert gui.start_agent_server(directory=rundir)
    sock = runtime.socket_path(os.getpid(), rundir)
    assert stat.S_ISSOCK(sock.stat().st_mode)
    assert stat.S_IMODE(sock.stat().st_mode) & 0o077 == 0       # the user alone
    (info,) = runtime.list_instances(rundir)
    assert info["pid"] == os.getpid() and info["tools_hash"] == TOOLS_HASH
    assert info["protocol"] == runtime.PROTOCOL_VERSION and info["cwd"] == os.getcwd()
    assert gui.btn_agent.text() == "Agent ready" and gui.btn_agent.property("agent") == "ready"

    gui.stop_agent_server()
    assert runtime.list_instances(rundir) == [] and not sock.exists()
    assert gui.btn_agent.text() == "Agent off"


def test_closing_the_window_stops_listening(qapp, rundir, monkeypatch):
    gui = SimpleMaskGUI()
    monkeypatch.setattr(gui, "save_load_settings", lambda mode="save": None)
    gui.start_agent_server(directory=rundir)
    gui.close()
    assert runtime.list_instances(rundir) == []


def test_window_without_unix_sockets_starts_and_does_not_listen(qapp, monkeypatch, caplog):
    """As on Windows: no listener, a line in the log, and a window that works."""
    gui = SimpleMaskGUI()
    monkeypatch.setattr(gui, "save_load_settings", lambda mode="save": None)
    monkeypatch.delattr(os, "getuid")
    with caplog.at_level("WARNING"):
        assert gui.start_agent_server() is False
    assert "agent control is off" in caplog.text
    assert gui.btn_agent.text() == "Agent off"
    gui.close()


def test_window_that_cannot_announce_itself_does_not_listen(qapp, rundir, monkeypatch, caplog):
    gui = SimpleMaskGUI()
    monkeypatch.setattr(gui, "save_load_settings", lambda mode="save": None)

    def full_disk(info, directory=None):
        raise OSError("No space left on device")

    monkeypatch.setattr(runtime, "write_instance", full_disk)
    with caplog.at_level("WARNING"):
        assert gui.start_agent_server(directory=rundir) is False
    assert "cannot announce the window" in caplog.text
    assert gui.btn_agent.text() == "Agent off"
    gui.close()


def test_main_gui_can_hide_the_indicator(qapp, monkeypatch):
    """What the packaged app asks for: no listener and nothing about agents."""
    from pysimplemask.gui import app as gui_app

    windows, started = [], []
    monkeypatch.setattr(gui_app, "QApplication", lambda argv: qapp)
    monkeypatch.setattr(qapp, "exec", lambda: 0, raising=False)
    monkeypatch.setattr(gui_app, "apply_theme", lambda app: None)
    real = gui_app.SimpleMaskGUI

    def make(path=None):
        window = real(path)
        windows.append(window)
        return window

    monkeypatch.setattr(gui_app, "SimpleMaskGUI", make)
    monkeypatch.setattr(real, "start_agent_server",
                        lambda self, directory=None: started.append(self) or True)

    gui_app.main_gui(agent=False, agent_indicator=False)
    assert started == [] and windows[0].btn_agent.isHidden()
    gui_app.main_gui(agent=False)
    assert not windows[1].btn_agent.isHidden()
    for window in windows:
        monkeypatch.setattr(window, "save_load_settings", lambda mode="save": None)
        window.close()


def test_main_gui_listens_unless_told_not_to(qapp, monkeypatch):
    from pysimplemask.gui import app as gui_app

    started = []
    monkeypatch.setattr(gui_app, "QApplication", lambda argv: qapp)
    monkeypatch.setattr(qapp, "exec", lambda: 0, raising=False)
    monkeypatch.setattr(gui_app, "apply_theme", lambda app: None)
    monkeypatch.setattr(SimpleMaskGUI, "start_agent_server",
                        lambda self, directory=None: started.append(self) or True)

    gui_app.main_gui()
    assert len(started) == 1
    gui_app.main_gui(agent=False)
    assert len(started) == 1

    def settings_that_say_no(self, mode="save"):
        if mode == "load":
            self.agent_control = False

    monkeypatch.setattr(SimpleMaskGUI, "save_load_settings", settings_that_say_no)
    gui_app.main_gui()                  # the saved settings say not to
    assert len(started) == 1


def test_the_saved_settings_can_turn_agent_control_off(qapp, tmp_path, monkeypatch):
    from pysimplemask.gui.control import main_window

    config = tmp_path / "config.json"
    monkeypatch.setattr(main_window, "CONFIG_FILE", config)
    assert SimpleMaskGUI().agent_control is True        # no file: on

    config.write_text(json.dumps({"agent_control": False}))
    gui = SimpleMaskGUI()
    assert gui.agent_control is False
    gui.save_load_settings(mode="save")                 # and a save keeps the choice
    assert json.loads(config.read_text())["agent_control"] is False


def test_a_command_over_the_socket(qapp, rundir, tmp_path):
    gui = SimpleMaskGUI()
    gui.start_agent_server(directory=rundir)
    scan = _scan(tmp_path)
    states = []
    gui._agent_server.state_changed.connect(lambda state, text: states.append((state, text)))

    def client():
        connection = runtime.Connection(runtime.socket_path(os.getpid(), rundir), timeout=20)
        hello = connection.request("hello", {"client_id": "abc", "client_name": "tester"})
        loaded = connection.request("call", {"tool": "load_data", "arguments": {"path": scan}})
        try:
            connection.request("call", {"tool": "mask_apply", "arguments": {}})
            refused = None
        except runtime.WindowError as exc:
            refused = str(exc)
        try:
            connection.request("nonsense")
            unknown = None
        except runtime.WindowError as exc:
            unknown = str(exc)
        state = connection.request("call", {"tool": "get_state", "arguments": {}})
        connection.close()
        return hello, loaded, refused, unknown, state

    hello, loaded, refused, unknown, state = _in_thread(qapp, client)
    assert hello["pid"] == os.getpid() and hello["tools_hash"] == TOOLS_HASH
    assert hello["dataset"] is None
    assert loaded["image"] == {"width": SHAPE[1], "height": SHAPE[0]}
    assert "nothing" in refused.lower() or "evaluate" in refused.lower()
    assert "unknown method" in unknown
    assert state["dataset"]["file"] == scan
    assert gui.sm.is_ready() and gui._actor == "user"

    assert ("connected", "tester") in states and ("acting", "load_data") in states
    for _ in range(50):                 # the disconnection arrives as an event
        qapp.processEvents()
        if gui.btn_agent.text() == "Agent ready":
            break
        time.sleep(0.01)
    assert gui.btn_agent.text() == "Agent ready"
    gui.stop_agent_server()


def test_info_does_not_make_the_asker_a_client(qapp, rundir):
    gui = SimpleMaskGUI()
    gui.start_agent_server(directory=rundir)

    def client():
        connection = runtime.Connection(runtime.socket_path(os.getpid(), rundir), timeout=20)
        try:
            return connection.request("info")
        finally:
            connection.close()

    info = _in_thread(qapp, client)
    assert info["pid"] == os.getpid() and info["dataset"] is None
    assert gui._agent_server._seen == {}
    gui.stop_agent_server()


# ── looking ───────────────────────────────────────────────────────────────────

def test_get_state_without_data(qapp):
    gui = SimpleMaskGUI()
    state = AgentServer(gui).dispatch("get_state")
    assert state["dataset"] is None and "load_data" in state["hint"]
    assert state["window"]["pid"] == os.getpid() and state["revision"] == 0
    json.dumps(state)


def test_tools_that_need_data_say_so(qapp):
    server = AgentServer(SimpleMaskGUI())
    for tool, arguments in (
        ("find_center", {}), ("set_center", {"x": 1, "y": 1}), ("view_image", {}),
        ("radial_profile", {}), ("mask_shape", {"shape": "circle", "x": 1, "y": 1, "radius": 2}),
        ("mask_apply", {}), ("mask_history", {"action": "undo"}), ("compute_partition", {}),
        ("save_qmap", {"path": "/tmp/never.hdf"}), ("save_mask", {"path": "/tmp/never.tif"}),
        ("set_metadata", {"values": {"energy": 10}}), ("remove_shape", {}),
    ):
        with pytest.raises(ActionError, match="load"):
            server.dispatch(tool, arguments)
    assert not os.path.exists("/tmp/never.hdf") and not os.path.exists("/tmp/never.tif")


def test_get_state_is_plain_json_of_the_whole_session(session):
    state = session("get_state")
    json.dumps(state)
    assert state["dataset"]["image"] == {"width": SHAPE[1], "height": SHAPE[0]}
    assert state["dataset"]["frames"]["num_frames"] == 6
    assert state["dataset"]["metadata"]["energy"]["unit"] == "keV"
    assert state["mask"]["valid_pixels"] == SHAPE[0] * SHAPE[1]
    assert state["mask"]["evaluated_and_not_applied"] is None
    assert state["shapes"] == [] and state["partition"]["computed"] is False
    assert set(state["mask_settings"]) >= {"mask_threshold", "mask_outlier", "mask_parameter"}
    assert state["partition"]["settings"]["kind"] == "q-phi"
    assert state["display"]["channel"]


def test_view_image_is_a_png_of_the_region_asked_for(session):
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    result = session("view_image", around_center=20)
    (image,) = result["_images"]
    assert image["mime"] == "image/png"
    assert base64.b64decode(image["data"]).startswith(b"\x89PNG")
    assert result["region"] == {"x_min": 51, "x_max": 92, "y_min": 35, "y_max": 76}
    assert result["center_in_view"] is True

    whole = session("view_image", channel="mask")
    assert whole["region"] == {"x_min": 0, "x_max": 139, "y_min": 0, "y_max": 119}
    assert session("view_image", channel="q", x_min=100)["region"]["x_min"] == 100


def test_view_image_refuses_what_it_cannot_show(session):
    with pytest.raises(ActionError, match="no channel"):
        session("view_image", channel="nonsense")
    with pytest.raises(ActionError, match="outside the image"):
        session("view_image", x_min=5000)
    with pytest.raises(ActionError, match="not both"):
        session("view_image", around_center=10, x_min=3)


def test_view_image_does_not_change_what_the_window_shows(session):
    before = (session.gui.plot_index.currentText(), session.gui._revision)
    session("view_image", channel="mask")
    session("radial_profile")
    session("get_state")
    assert (session.gui.plot_index.currentText(), session.gui._revision) == before


def test_radial_profile_measures_the_beamstop(session):
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    result = session("radial_profile", max_radius=40)
    assert len(result["mean_intensity"]) == len(result["pixels"]) == 40
    assert STOP - 1 <= result["shadow_edge_radius"] <= STOP + 1
    assert result["suggested_beamstop_radius"] == result["shadow_edge_radius"] + 3
    json.dumps(result)


# ── center and metadata ───────────────────────────────────────────────────────

def test_set_center_takes_x_as_the_column_and_y_as_the_row(session):
    result = session("set_center", x=30, y=80.5)
    assert result["center"] == {"x": 30.0, "y": 80.5}
    row, col = session.gui.sm.get_center(mode="vh")[:2]
    assert (row, col) == (80.5, 30.0)
    assert result["previous_center"] != result["center"]


def test_find_center_from_the_brightest_spot(session):
    # the default center of a file without metadata is off this small image
    result = session("find_center", start="brightest")
    assert abs(result["center"]["x"] - CENTER_XY[0]) < 1.0
    assert abs(result["center"]["y"] - CENTER_XY[1]) < 1.0
    assert session("get_state")["dataset"]["center"] == result["center"]


def test_find_center_says_when_the_beamstop_is_not_masked(session):
    """The search follows the shadow of an unmasked beamstop: a center that
    the mask keeps was found that way, and the result says what to do."""
    result = session("find_center", start="brightest")
    assert "mask the beamstop and its holder" in result["note"]
    assert "find_center again" in result["note"]

    session("mask_shape", shape="circle", x=CENTER_XY[0], y=CENTER_XY[1], radius=STOP + 3)
    session("mask_apply")
    again = session("find_center")
    assert "note" not in again
    assert abs(again["center"]["x"] - CENTER_XY[0]) < 1.0
    assert abs(again["center"]["y"] - CENTER_XY[1]) < 1.0


def test_set_metadata_recomputes_q(session):
    q_before = session.gui.sm.qmap["q"].copy()
    result = session("set_metadata", values={"detector_distance": 2.5})
    assert result["changed"]["detector_distance"]["value"] == 2.5
    assert not np.allclose(session.gui.sm.qmap["q"], q_before)
    assert session("get_state")["dataset"]["metadata"]["detector_distance"]["origin"] == "edited"
    with pytest.raises(ActionError, match="not a metadata value"):
        session("set_metadata", values={"wavelength_of_love": 1})


def test_metadata_edited_and_not_updated_is_updated_first(session):
    gui = session.gui
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    session("mask_shape", shape="circle", x=CENTER_XY[0], y=CENTER_XY[1], radius=10)
    # the user edits a value in the tree and does not press Update Metadata
    gui.sm.dset.update_metadata({"detector_distance": 3.0})
    gui._set_update_parameters_state(True)
    q_stale = gui.sm.qmap["q"].copy()
    result = session("mask_apply")
    assert "metadata_updated" in result
    assert not gui.btn_update_parameters.isEnabled()
    assert not np.allclose(gui.sm.qmap["q"], q_stale)
    assert "metadata_updated" not in session("compute_partition", dq_num=2, sq_num=4)


# ── masks ─────────────────────────────────────────────────────────────────────

def test_mask_shape_previews_and_mask_apply_applies(session):
    gui = session.gui
    total = SHAPE[0] * SHAPE[1]
    result = session("mask_shape", shape="circle", x=CENTER_XY[0], y=CENTER_XY[1], radius=12)
    assert result["target"] == "mask_draw" and "mask_apply" in result["next"]
    assert abs(result["pixels_removed_if_applied"] - np.pi * 12 ** 2) < 40
    assert result["valid_pixels_now"] == total
    assert np.count_nonzero(gui.sm.mask) == total            # a preview: nothing applied
    assert gui.btn_mask_apply.isEnabled()
    assert session("get_state")["mask"]["evaluated_and_not_applied"] == ["mask_draw"]

    # a real shape of the window: on the image and in the table of the Draw tab
    key = result["shape"]["key"]
    assert key in gui.mp1.roi and [row["roi_key"] for row in gui.model_draw._data] == [key]
    assert result["shape"]["center"] == {"x": CENTER_XY[0], "y": CENTER_XY[1]}

    applied = session("mask_apply")
    assert applied["pixels_removed"] == result["pixels_removed_if_applied"]
    assert applied["valid_pixels"] == total - applied["pixels_removed"]
    assert not gui.sm.mask[55, 72] and gui.sm.mask[55, 90]
    assert not gui.btn_mask_apply.isEnabled()
    with pytest.raises(ActionError):
        session("mask_apply")                                # nothing is waiting


def test_rectangle_angle_turns_x_toward_y(session):
    """angle is clockwise on screen (y grows downward): at 90 degrees the long
    side of a rectangle lies along y."""
    gui = session.gui
    session("mask_shape", shape="rectangle", x=70, y=60, width=40, height=4, angle=90)
    session("mask_apply")
    assert not gui.sm.mask[60 + 15, 70] and not gui.sm.mask[60 - 15, 70]
    assert gui.sm.mask[60, 70 + 15] and gui.sm.mask[60, 70 - 15]

    session("mask_history", action="undo")
    session("remove_shape")
    session("mask_shape", shape="rectangle", x=70, y=60, width=40, height=4, angle=30)
    session("mask_apply")
    along = (round(60 + 15 * np.sin(np.radians(30))), round(70 + 15 * np.cos(np.radians(30))))
    mirrored = (round(60 - 15 * np.sin(np.radians(30))), round(70 + 15 * np.cos(np.radians(30))))
    assert not gui.sm.mask[along] and gui.sm.mask[mirrored]


def test_a_line_is_a_thin_rectangle_between_its_ends(session):
    gui = session.gui
    result = session("mask_shape", shape="line", width=4,
                     points=[{"x": 10, "y": 20}, {"x": 60, "y": 70}])
    assert result["shape"]["center"] == {"x": 35.0, "y": 45.0}
    session("mask_apply")
    for x, y in ((12, 22), (35, 45), (58, 68)):
        assert not gui.sm.mask[y, x]
    assert gui.sm.mask[45, 45] and gui.sm.mask[45, 25] and gui.sm.mask[80, 70]


def test_a_polygon_and_an_ellipse(session):
    gui = session.gui
    session("mask_shape", shape="polygon",
            points=[{"x": 10, "y": 10}, {"x": 40, "y": 10}, {"x": 10, "y": 40}])
    session("mask_shape", shape="ellipse", x=100, y=80, width=40, height=10)
    session("mask_apply")
    assert not gui.sm.mask[15, 15] and gui.sm.mask[38, 38]
    assert not gui.sm.mask[80, 85] and gui.sm.mask[70, 100]
    assert len(session("get_state")["shapes"]) == 2


def test_inclusive_keeps_the_inside_only(session):
    gui = session.gui
    session("mask_shape", shape="circle", mode="inclusive", x=70, y=60, radius=20)
    session("mask_apply")
    assert gui.sm.mask[60, 70] and not gui.sm.mask[5, 5]


def test_mask_shape_says_what_a_shape_needs(session):
    for arguments, word in (
        ({"shape": "circle", "x": 1, "y": 1}, "missing: radius"),
        ({"shape": "circle", "x": 1, "y": 1, "radius": 3, "width": 4}, "has no width"),
        ({"shape": "rectangle", "x": 1, "y": 1, "width": 3}, "missing: height"),
        ({"shape": "polygon", "points": [{"x": 1, "y": 1}, {"x": 2, "y": 2}]}, "three corners"),
        ({"shape": "line", "points": [{"x": 1, "y": 1}], "width": 2}, "two ends"),
        ({"shape": "line", "points": [{"x": 1, "y": 1}, {"x": 1, "y": 1}], "width": 2}, "same point"),
        ({"shape": "circle", "x": 1, "y": 1, "radius": 3, "angle": 10}, "has no angle"),
    ):
        with pytest.raises(ActionError, match=word):
            session("mask_shape", **arguments)
    assert session("get_state")["shapes"] == []         # a refused shape is not drawn


def test_remove_shape_previews_the_mask_without_it(session):
    gui = session.gui
    first = session("mask_shape", shape="circle", x=30, y=30, radius=5)["shape"]["key"]
    session("mask_shape", shape="circle", x=90, y=90, radius=5)
    session("mask_apply")
    assert not gui.sm.mask[30, 30] and not gui.sm.mask[90, 90]

    result = session("remove_shape", key=first)
    assert not gui.sm.mask[30, 30]                       # until it is applied
    session("mask_apply")
    assert gui.sm.mask[30, 30] and not gui.sm.mask[90, 90]
    assert first not in gui.mp1.roi and result["target"] == "mask_draw"
    with pytest.raises(ActionError, match="no shape"):
        session("remove_shape", key="roi_nope")


def test_mask_history_undo_redo_and_reset_with_consent(session):
    gui = session.gui
    total = SHAPE[0] * SHAPE[1]
    session("mask_shape", shape="circle", x=70, y=60, radius=10)
    masked = total - session("mask_apply")["valid_pixels"]

    assert session("mask_history", action="undo")["valid_pixels"] == total
    assert session("mask_history", action="redo")["valid_pixels"] == total - masked
    assert "nothing to redo" in session("mask_history", action="redo")["note"]

    with pytest.raises(ActionError, match="confirm=true"):
        session("mask_history", action="reset")
    assert np.count_nonzero(gui.sm.mask) == total - masked
    reset = session("mask_history", action="reset", confirm=True)
    assert reset["valid_pixels"] == total and reset["steps"] == []


# ── partition and output ──────────────────────────────────────────────────────

def test_compute_partition_keeps_what_was_not_stated(session):
    gui = session.gui
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    gui.sb_dpnum.setValue(3)                     # set by hand in the window
    result = session("compute_partition", kind="q-phi", dq_num=5, sq_num=20)
    settings = result["settings"]
    assert (settings["dq_num"], settings["sq_num"], settings["dp_num"]) == (5, 20, 3)
    assert settings["sp_num"] % 3 == 0           # static: a multiple of dynamic
    assert gui.sb_dqnum.value() == 5 and gui.sb_sqnum.value() == 20   # the window shows them
    assert result["computed"] and result["unsaved"]
    assert result["dynamic"]["bins"] <= 15 and result["static"]["bins"] <= 20 * settings["sp_num"]
    assert "default geometry" in result["warning"]
    assert gui.sm.new_partition is not None


def test_compute_partition_and_an_unapplied_mask(session):
    gui = session.gui
    total = SHAPE[0] * SHAPE[1]
    session("mask_shape", shape="circle", x=70, y=60, radius=10)
    with pytest.raises(ActionError, match="unapplied_mask"):
        session("compute_partition", dq_num=3, sq_num=6)
    assert gui.sm.new_partition is None

    session("compute_partition", dq_num=3, sq_num=6, unapplied_mask="ignore")
    assert np.count_nonzero(gui.sm.mask) == total
    session("compute_partition", dq_num=3, sq_num=6, unapplied_mask="apply")
    assert np.count_nonzero(gui.sm.mask) < total


def test_compute_partition_refuses_a_bad_setting(session):
    with pytest.raises(ActionError):
        session("compute_partition", kind="q-phi", style="cubic")
    with pytest.raises(ActionError):
        session("compute_partition", colour="red")


def test_save_makes_the_folder_it_is_sent_to_but_not_before_it_can_save(session):
    """A project has no ``qmaps/`` until the first q-map: the tool makes it,
    says so, and leaves nothing behind when it cannot save anyway."""
    folder = session.tmp / "qmaps" / "run1"
    with pytest.raises(ActionError, match="partition"):
        session("save_qmap", path=str(folder / "a.hdf"))
    assert not (session.tmp / "qmaps").exists()

    session("compute_partition", dq_num=3, sq_num=6)
    saved = session("save_qmap", path=str(folder / "a.hdf"))
    assert saved["created_folder"] == str(folder) and os.path.isfile(saved["path"])
    assert "created_folder" not in session("save_mask", path=str(folder / "m.tif"))

    # the button's action still refuses: a person picked the folder in a dialog
    with pytest.raises(ActionError, match="no such directory"):
        session.gui.save_output(str(session.tmp / "nowhere" / "b.hdf"), kind="Nexus-XPCS")
    assert not (session.tmp / "nowhere").exists()


def test_save_says_when_the_folder_cannot_be_made(session):
    session("compute_partition", dq_num=3, sq_num=6)
    blocker = session.tmp / "file"
    blocker.write_text("not a folder")
    with pytest.raises(ActionError, match="cannot make the folder"):
        session("save_qmap", path=str(blocker / "sub" / "a.hdf"))


def test_save_qmap_and_save_mask(session):
    out = session.tmp / "out"
    out.mkdir()
    with pytest.raises(ActionError, match="partition"):
        session("save_qmap", path=str(out / "qmap.hdf"))
    assert not (out / "qmap.hdf").exists()

    session("mask_shape", shape="circle", x=70, y=60, radius=10)
    session("compute_partition", dq_num=3, sq_num=6, unapplied_mask="apply")
    saved = session("save_qmap", path=str(out / "qmap"))
    assert saved["path"] == str(out / "qmap.hdf") and len(saved["hash"]) == 64
    with h5py.File(saved["path"]) as f:
        assert f["/qmap/mask"].shape == SHAPE
        processing = json.loads(f["/qmap/processing"][()])
    assert session("get_state")["partition"]["unsaved"] is False

    with pytest.raises(ActionError, match="exists"):
        session("save_qmap", path=str(out / "qmap.hdf"))
    assert session("save_qmap", path=str(out / "qmap.hdf"), overwrite=True)["path"]

    mask = session("save_mask", path=str(out / "mask"))
    assert mask["path"] == str(out / "mask.tif")
    assert "created_folder" not in mask
    assert np.array_equal(tifffile.imread(mask["path"]).astype(bool), session.gui.sm.mask)

    # who did what travels with the file
    draw = next(s for s in processing["mask_steps"] if s["target"] == "mask_draw")
    assert draw["actor"] == "agent" and draw["agent_client"] == "tester"
    assert processing["partition"] == {"actor": "agent", "agent_client": "tester"}


def test_steps_of_the_user_carry_no_mark(session):
    gui = session.gui
    gui.add_drawing(shape="Circle", mode="exclusive", geometry={"x": 70, "y": 60, "radius": 8})
    gui.evaluate_mask("mask_draw")
    gui.apply_mask()
    gui.compute_partition(dq_num=3, sq_num=6)
    processing = gui.sm.describe_processing()
    draw = next(s for s in processing["mask_steps"] if s["target"] == "mask_draw")
    assert "actor" not in draw and "agent_client" not in draw
    assert "actor" not in (processing.get("partition") or {})


def test_load_data_asks_before_it_throws_work_away(session):
    gui = session.gui
    other = _scan(session.tmp, "other.h5")
    session("mask_shape", shape="circle", x=70, y=60, radius=10)
    session("mask_apply")
    with pytest.raises(ActionError, match="discard_current=true") as refused:
        session("load_data", path=other)
    assert "1 applied mask step" in str(refused.value) and "1 shape" in str(refused.value)
    assert gui.sm.dset.fname.endswith("scan.h5")

    loaded = session("load_data", path=other, discard_current=True)
    assert loaded["file"] == other and len(loaded["discarded"]) == 2
    assert gui.sm.dset.fname == other and session("get_state")["shapes"] == []
    assert "defaults" in loaded["warning"]
    # nothing is at stake now: no consent is asked for
    assert session("load_data", path=other)["file"] == other


def test_load_data_of_a_file_that_is_not_one(session):
    with pytest.raises(ActionError):
        session("load_data", path=str(session.tmp / "missing.h5"), discard_current=True)
    assert session.gui._actor == "user"


def test_load_data_takes_the_frames_asked_for(session):
    loaded = session("load_data", begin_idx=2, num_frames=3)
    assert loaded["settings"]["frame_range"] == "Custom"
    assert loaded["frames"]["begin_idx"] == 2 and loaded["frames"]["num_frames"] == 3


# ── who acted, and when ───────────────────────────────────────────────────────

def test_the_agent_is_told_what_the_user_did_in_between(session):
    gui = session.gui
    first = session("set_center", x=70, y=60)
    assert "user_changes" not in first              # what came before it is not news
    assert "user_changes" not in session("get_state")

    gui.set_center(60, 50)                          # the user, twice
    gui.set_center(61, 51)
    told = session("get_state")
    assert told["user_changes"] == ["set the beam center"] and "get_state" in told["user_changes_note"]
    assert "user_changes" not in session("get_state")          # told once

    # each client has its own account of what it has seen: one that comes
    # new is not told of the past, and the first is still told
    gui.goto_max()
    assert "user_changes" not in session("get_state", client="c2")
    assert session("get_state")["user_changes"] == ["moved the beam center to the brightest spot"]
    gui.set_center(10, 10)
    assert session("get_state", client="c2")["user_changes"] == ["set the beam center"]


def test_the_revision_counts_changes_not_looks(session):
    before = session("get_state")["revision"]
    assert session("view_image")["revision"] == before
    assert session("set_center", x=70, y=60)["revision"] == before + 1
    with pytest.raises(ActionError):
        session("mask_apply")
    assert session("get_state")["revision"] == before + 1


def test_the_actor_is_the_user_again_after_a_tool_whatever_happened(session, monkeypatch):
    gui = session.gui
    session("set_center", x=70, y=60)
    assert (gui._actor, gui._actor_client) == ("user", None)
    with pytest.raises(ActionError):
        session("set_center", x=70)
    monkeypatch.setattr(session.server.tools, "tool_get_state",
                        lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        session("get_state")
    assert (gui._actor, gui._actor_client) == ("user", None)
    assert session.server._busy is False and session.server.state != "acting"


def test_one_command_at_a_time(session):
    session.server._busy = True
    with pytest.raises(ActionError, match="another command"):
        session("get_state")
    session.server._busy = False
    assert session("get_state")["dataset"]


def test_no_command_while_a_dialog_waits_for_the_user(session, qapp):
    dialog = QDialog(session.gui)
    dialog.setWindowTitle("Unapplied mask")
    dialog.setModal(True)
    dialog.show()
    qapp.processEvents()
    try:
        with pytest.raises(ActionError, match="Unapplied mask"):
            session("set_center", x=1, y=1)
    finally:
        dialog.close()
        qapp.processEvents()
    assert session("set_center", x=1, y=1)["center"] == {"x": 1.0, "y": 1.0}


def test_a_fault_of_the_window_is_answered_and_the_window_goes_on(session, monkeypatch):
    monkeypatch.setattr(session.server.tools, "tool_get_state",
                        lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    line = json.dumps({"id": 7, "method": "call", "params": {"tool": "get_state"}}).encode()
    answer = session.server._answer(None, line)
    assert answer["id"] == 7 and answer["ok"] is False
    assert "RuntimeError: boom" in answer["error"]["message"]
    assert session.server._answer(None, b"not json")["ok"] is False
    monkeypatch.undo()
    assert session("get_state")["dataset"]


def test_the_history_lists_what_was_done_and_what_was_refused(session):
    gui = session.gui
    gui._agent_server = session.server
    session("get_state")                        # a look is not history
    session("set_center", x=70, y=60)
    with pytest.raises(ActionError):
        session("mask_apply")
    lines = gui.agent_history_lines()
    assert len(lines) == 2
    assert "mask_apply()" in lines[0] and "REFUSED" in lines[0]        # newest first
    assert "set_center(x=70, y=60)" in lines[1] and "REFUSED" not in lines[1]
    assert "center at x = 70.00, y = 60.00" in lines[1]
    assert "agent:" in gui.statusbar.currentMessage()


def test_a_click_on_the_indicator_lists_the_commands(session, qapp):
    gui = session.gui
    gui._agent_server = session.server
    session("mask_shape", shape="circle", x=70, y=60, radius=10)
    gui.show()
    gui.btn_agent.click()
    qapp.processEvents()
    popup = gui._agent_history_popup
    entries = popup.findChild(type(gui.mask_list_xylist), "agent_history")
    try:
        assert popup.isVisible() and entries.count() == 1
        assert "mask_shape(" in entries.item(0).text()
        assert "preview: would mask" in entries.item(0).text()
        # not a dialog: the agent goes on while the list is open
        assert QApplication.activeModalWidget() is None
        assert session("mask_apply")["pixels_removed"] > 0
    finally:
        popup.close()
        gui.hide()
        qapp.processEvents()


def test_the_indicator_of_a_window_that_does_not_listen(qapp):
    gui = SimpleMaskGUI()
    gui.show()
    gui.btn_agent.click()
    qapp.processEvents()
    popup = gui._agent_history_popup
    entries = popup.findChild(type(gui.mask_list_xylist), "agent_history")
    assert entries.item(0).text() == "No command of an agent so far."
    popup.close()
    gui.hide()


# ── the other masks, and the other looks ──────────────────────────────────────

def test_mask_threshold_switches_on_the_limit_it_is_given(session):
    gui = session.gui
    gui.checkBox_threshold_low_enable.setChecked(False)
    gui.checkBox_threshold_high_enable.setChecked(False)
    result = session("mask_threshold", high=100)
    assert result["settings"]["high"] == 100 and result["settings"]["high_enable"] is True
    assert result["settings"]["low_enable"] is False and "note" not in result
    expected = int(np.count_nonzero(gui.sm.dset.scat >= 100))
    assert result["pixels_removed_if_applied"] == expected > 0
    assert gui.binary_threshold_high.value() == 100          # the window shows it
    assert session("mask_apply")["pixels_removed"] == expected


def test_mask_threshold_tells_of_the_limit_that_acts_unasked(session):
    gui = session.gui
    gui.checkBox_threshold_high_enable.setChecked(True)
    gui.binary_threshold_high.setValue(50)
    result = session("mask_threshold", low=1)
    assert result["settings"] == {"low": 1.0, "high": 50.0, "low_enable": True, "high_enable": True}
    assert "high = 50" in result["note"] and "high_enable=false" in result["note"]
    only_low = session("mask_threshold", low=1, high_enable=False)
    assert "note" not in only_low
    assert only_low["pixels_removed_if_applied"] == int(np.count_nonzero(gui.sm.dset.scat < 1))
    off = session("mask_threshold", low_enable=False, high_enable=False)
    assert off["pixels_removed_if_applied"] == 0 and "removes nothing" in off["note"]


def test_mask_range_keeps_what_is_inside(session):
    gui = session.gui
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    q = gui.sm.qmap["q"]
    limit = float(np.percentile(q, 30))
    result = session("mask_range", constraints=[{"map": "q", "min": limit}])
    assert result["target"] == "mask_parameter"
    assert result["pixels_removed_if_applied"] == int(np.count_nonzero(q < limit))
    assert len(gui.model._data) == 1                         # the rows of the tab
    session("mask_apply")
    assert np.array_equal(gui.sm.mask, q >= limit)

    # applied again, it replaces what it masked before
    upper = float(np.percentile(q, 80))
    session("mask_range", constraints=[{"map": "q", "max": upper}])
    session("mask_apply")
    assert np.array_equal(gui.sm.mask, q <= upper)


def test_mask_range_refuses_what_cannot_hold(session):
    with pytest.raises(ActionError, match="no map 'qq'"):
        session("mask_range", constraints=[{"map": "qq", "min": 1}])
    with pytest.raises(ActionError, match="needs min, max or both"):
        session("mask_range", constraints=[{"map": "q"}])
    with pytest.raises(ActionError, match="no pixel is within this range of q"):
        session("mask_range", constraints=[{"map": "q", "min": 50}])
    assert not session.gui.btn_mask_apply.isEnabled()


def test_mask_range_warns_before_the_image_is_gone(session):
    q = session.gui.sm.qmap["q"]
    low = float(np.sort(q.ravel())[5])
    result = session("mask_range", constraints=[{"map": "q", "max": low}])
    assert "nearly the whole image" in result["warning"]


def test_mask_outliers_finds_a_hot_pixel(session, tmp_path):
    gui = session.gui
    flat = np.random.default_rng(5).poisson(40.0, size=(6, *SHAPE)).astype(np.uint16)
    flat[:, 33, 77] = 4000
    path = tmp_path / "flat.h5"
    with h5py.File(path, "w") as h:
        h["/entry/data/data"] = flat
    session("load_data", path=str(path))
    result = session("mask_outliers", groups="AdjacentPixels", num=20, method="percentile",
                     cutoff=6)
    assert result["settings"]["groups"] == "AdjacentPixels" and result["settings"]["num"] == 20
    assert 1 <= result["pixels_removed_if_applied"] < 50
    session("mask_apply")
    assert not gui.sm.mask[33, 77]
    with pytest.raises(ActionError, match="method must be one of"):
        session("mask_outliers", method="guess")


def test_mask_pixels_takes_x_and_y(session):
    gui = session.gui
    result = session("mask_pixels", pixels=[{"x": 5, "y": 7}, {"x": 100, "y": 2}])
    assert result["pixels_removed_if_applied"] == 2
    session("mask_apply")
    assert not gui.sm.mask[7, 5] and not gui.sm.mask[2, 100]
    assert gui.sm.mask[5, 7] and np.count_nonzero(~gui.sm.mask) == 2

    # the list of the tab: added to, or replaced
    session("mask_pixels", pixels=[{"x": 1, "y": 1}, {"x": 2, "y": 2}])
    session("mask_pixels", pixels=[{"x": 9, "y": 9}], replace=False)
    assert gui.mask_list_xylist.count() == 3
    session("mask_pixels", pixels=[{"x": 9, "y": 9}])
    assert gui.mask_list_xylist.count() == 1
    with pytest.raises(ActionError, match="outside the image"):
        session("mask_pixels", pixels=[{"x": 140, "y": 0}])


def test_mask_file_from_a_tiff(session):
    gui = session.gui
    keep = np.ones(SHAPE, dtype=np.uint8)
    keep[40:50, 60:80] = 0
    path = session.tmp / "mask.tif"
    tifffile.imwrite(path, keep)
    with pytest.raises(ActionError, match="give a path"):
        session("mask_file")
    with pytest.raises(ActionError, match="not a file"):
        session("mask_file", path=str(session.tmp / "none.tif"))
    result = session("mask_file", path=str(path))
    assert result["pixels_removed_if_applied"] == 200 and "note" not in result
    session("mask_apply")
    assert np.array_equal(gui.sm.mask, keep.astype(bool))


def test_mask_file_tells_when_it_would_take_the_geometry_too(session):
    gui = session.gui
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    session("compute_partition", dq_num=2, sq_num=4)
    qmap = session("save_qmap", path=str(session.tmp / "q.hdf"))["path"]
    session("set_center", x=20, y=20)

    result = session("mask_file", path=qmap)
    assert result["settings"]["key"] == "/qmap/mask"
    assert result["settings"]["load_metadata"] is True
    assert "load_metadata=false" in result["note"]

    kept = session("mask_file", path=qmap, load_metadata=False)
    assert kept["settings"]["load_metadata"] is False and "note" not in kept
    session("mask_apply")
    assert gui._center_xy() == {"x": 20.0, "y": 20.0}

    asked = session("mask_file", path=qmap, load_metadata=True)
    assert "note" not in asked                       # it was asked for
    session("mask_apply")
    assert gui._center_xy() == {"x": CENTER_XY[0], "y": CENTER_XY[1]}


def test_region_stats(session):
    gui = session.gui
    scat = gui.sm.dset.scat
    result = session("region_stats", x_min=10, x_max=29, y_min=5, y_max=14, brightest=3)
    crop = scat[5:15, 10:30]
    assert result["region"] == {"x_min": 10, "x_max": 29, "y_min": 5, "y_max": 14}
    assert result["pixels"] == 200 and result["masked_pixels"] == 0
    assert np.isclose(result["max"], crop.max(), rtol=1e-4)
    assert np.isclose(result["mean"], crop.mean(), rtol=1e-4)
    top = result["brightest"][0]
    assert np.isclose(scat[top["y"], top["x"]], crop.max()) and len(result["brightest"]) == 3
    json.dumps(result)

    session("mask_pixels", pixels=[{"x": top["x"], "y": top["y"]}])
    session("mask_apply")
    masked = session("region_stats", x_min=10, x_max=29, y_min=5, y_max=14)
    assert masked["masked_pixels"] == 1
    assert (masked["brightest"][0]["x"], masked["brightest"][0]["y"]) != (top["x"], top["y"])
    assert session("region_stats", around_center=1e6)["pixels"] == SHAPE[0] * SHAPE[1]


def test_q_profile(session):
    gui = session.gui
    session("set_center", x=CENTER_XY[0], y=CENTER_XY[1])
    result = session("q_profile", num_points=20)
    assert len(result["q"]) == len(result["mean_intensity"]) == len(result["pixels"]) == 20
    assert sum(result["pixels"]) == SHAPE[0] * SHAPE[1]
    q = gui.sm.qmap["q"]
    assert np.isclose(result["q_covered"]["max"], q.max(), rtol=1e-3)
    values = [v for v in result["mean_intensity"] if v is not None]
    assert values[1] > values[-1]                    # the scattering falls with q
    assert "default values" in result["warning"]
    json.dumps(result)
    with pytest.raises(ActionError, match="no unmasked pixel"):
        session("q_profile", q_min=50, q_max=60)
