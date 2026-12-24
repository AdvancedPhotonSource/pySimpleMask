# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The bridge: which window a tool goes to, and what the model is told."""

import json
import os

from pysimplemask.agent import runtime
from pysimplemask.agent.bridge import Bridge
from pysimplemask.agent.tools import TOOLS


def _bridge(rundir, cwd="/work/here", **kwargs):
    return Bridge(cwd=cwd, directory=rundir, timeout=5, **kwargs)


def test_no_window_tells_how_to_start_one(rundir):
    reply = _bridge(rundir).call("get_state")
    assert reply.is_error
    assert "No pySimpleMask window is running" in reply.text and "`pysimplemask`" in reply.text


def test_the_only_window_is_used(rundir, fake_window):
    window = fake_window(cwd="/elsewhere")
    window.answers["get_state"] = {"dataset": None}
    reply = _bridge(rundir).call("get_state")
    assert not reply.is_error
    assert json.loads(reply.text) == {"dataset": None, "window": window.pid}
    assert window.calls() == [("get_state", {})]


def test_hello_tells_the_window_who_asks(rundir, fake_window):
    window = fake_window()
    bridge = _bridge(rundir)
    bridge.client_name = "claude-code"
    bridge.call("get_state")
    bridge.call("get_state")
    hellos = [r["params"] for r in window.requests if r["method"] == "hello"]
    assert len(hellos) == 1                      # one connection, kept
    assert hellos[0]["client_name"] == "claude-code"
    assert hellos[0]["client_id"] == bridge.client_id and len(bridge.client_id) >= 16


def test_of_several_windows_the_one_of_the_same_folder(rundir, fake_window, other_pid, tmp_path):
    here = tmp_path / "project"
    here.mkdir()
    fake_window(cwd="/elsewhere")
    mine = fake_window(pid=other_pid, cwd=str(here))
    link = tmp_path / "link"
    link.symlink_to(here)                        # the same folder by another name
    reply = _bridge(rundir, cwd=str(link)).call("get_state")
    assert not reply.is_error
    assert json.loads(reply.text)["window"] == mine.pid


def test_several_windows_and_no_way_to_tell_asks(rundir, fake_window, other_pid):
    first = fake_window(cwd="/a", dataset="/data/a.h5")
    second = fake_window(pid=other_pid, cwd="/b")
    bridge = _bridge(rundir)
    reply = bridge.call("find_center")
    assert reply.is_error and "2 pySimpleMask windows are open" in reply.text
    assert "use_window" in reply.text and str(second.pid) in reply.text
    assert first.calls() == [] and second.calls() == []     # nothing was done on a guess

    listed = json.loads(bridge.call("list_windows").text)
    assert {w["pid"] for w in listed["windows"]} == {first.pid, second.pid}
    assert {w["dataset"] for w in listed["windows"]} == {"/data/a.h5", None}

    chosen = bridge.call("use_window", {"pid": second.pid})
    assert not chosen.is_error and json.loads(chosen.text)["using"] == second.pid
    assert not bridge.call("find_center").is_error
    assert second.calls() == [("find_center", {})] and first.calls() == []
    assert [w["in_use"] for w in json.loads(bridge.call("list_windows").text)["windows"]
            if w["pid"] == second.pid] == [True]


def test_a_window_once_used_stays_the_one(rundir, fake_window, other_pid):
    first = fake_window(cwd="/a")
    bridge = _bridge(rundir)
    assert not bridge.call("get_state").is_error
    fake_window(pid=other_pid, cwd="/work/here")     # a better match appears later
    assert not bridge.call("find_center").is_error
    assert [tool for tool, _ in first.calls()] == ["get_state", "find_center"]


def test_a_closed_window_is_not_replaced_without_a_word(rundir, fake_window, other_pid):
    first = fake_window(cwd="/a")
    bridge = _bridge(rundir)
    bridge.call("get_state")
    second = fake_window(pid=other_pid, cwd="/b")
    first.close()
    reply = bridge.call("mask_apply")
    assert reply.is_error and f"pid {first.pid}) was closed" in reply.text
    assert str(second.pid) in reply.text
    assert second.calls() == []
    # asked again, the model goes on with the one that is left
    assert not bridge.call("get_state").is_error
    assert second.calls() == [("get_state", {})]


def test_use_window_of_an_unknown_pid(rundir, fake_window):
    fake_window()
    reply = _bridge(rundir).call("use_window", {"pid": 1})
    assert reply.is_error and "list_windows" in reply.text


def test_relative_paths_are_those_of_the_client(rundir, fake_window):
    window = fake_window(cwd="/where/the/window/started")
    bridge = _bridge(rundir, cwd="/work/here")
    bridge.call("load_data", {"path": "data/scan.h5"})
    bridge.call("save_qmap", {"path": "../out/qmap.hdf", "overwrite": True})
    bridge.call("save_mask", {"path": "/abs/mask.tif"})
    bridge.call("save_mask", {"path": "~/mask.tif"})
    assert window.calls() == [
        ("load_data", {"path": "/work/here/data/scan.h5"}),
        ("save_qmap", {"path": "/work/out/qmap.hdf", "overwrite": True}),
        ("save_mask", {"path": "/abs/mask.tif"}),
        ("save_mask", {"path": os.path.expanduser("~/mask.tif")}),
    ]


def test_a_refusal_of_the_window_is_an_error_with_its_reason(rundir, fake_window):
    window = fake_window()
    window.answers["find_center"] = ValueError("no data is loaded: load a file first")
    reply = _bridge(rundir).call("find_center")
    assert reply.is_error and reply.text == "no data is loaded: load a file first"


def test_pictures_come_apart_from_the_text(rundir, fake_window):
    window = fake_window()
    window.answers["view_image"] = {
        "channel": "mask", "_images": [{"mime": "image/png", "data": "aGk="}],
    }
    reply = _bridge(rundir).call("view_image", {"channel": "mask"})
    assert reply.images == [("image/png", "aGk=")]
    assert "_images" not in reply.text and json.loads(reply.text)["channel"] == "mask"


def test_a_window_that_does_not_answer(rundir, fake_window):
    window = fake_window()
    bridge = Bridge(cwd="/x", directory=rundir, timeout=0.3)
    assert not bridge.call("get_state").is_error
    window.silent = True
    reply = bridge.call("load_data", {"path": "/data/a.h5"})
    assert reply.is_error and "did not answer" in reply.text and "get_state" in reply.text
    window.silent = False
    assert not bridge.call("get_state").is_error     # and it connects again


def test_a_window_of_another_version_is_said_once_and_on_failures(rundir, fake_window):
    window = fake_window(version="0.3", tools_hash="older")
    window.answers["find_center"] = ValueError("unknown argument start")
    bridge = _bridge(rundir)
    first = json.loads(bridge.call("get_state").text)
    assert "0.3" in first["version_warning"] and "restart" in first["version_warning"]
    assert "version_warning" not in json.loads(bridge.call("get_state").text)
    failed = bridge.call("find_center", {"start": "brightest"})
    assert failed.is_error and "unknown argument start" in failed.text and "0.3" in failed.text


def test_a_window_of_the_same_tools_has_no_warning(rundir, fake_window):
    fake_window()
    assert "version_warning" not in json.loads(_bridge(rundir).call("get_state").text)


def test_a_window_of_another_protocol_is_refused(rundir, fake_window):
    window = fake_window(protocol=runtime.PROTOCOL_VERSION + 1, version="9.9")
    reply = _bridge(rundir).call("get_state")
    assert reply.is_error and "9.9" in reply.text and "restart" in reply.text
    assert window.calls() == []


def test_an_unknown_tool_and_wrong_arguments_of_a_bridge_tool(rundir, fake_window):
    fake_window()
    bridge = _bridge(rundir)
    assert bridge.call("run_python", {"code": "1"}).is_error
    assert bridge.call("use_window", {}).is_error
    assert bridge.call("list_windows", {"all": True}).is_error


def test_the_bridge_offers_the_tools_of_the_contract(rundir):
    assert _bridge(rundir).tools() is TOOLS
