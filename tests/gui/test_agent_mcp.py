# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The whole way: an MCP client, the bridge it starts (``python -m pysimplemask mcp``),
the socket, and a window (offscreen) in this process."""

import json
import os
import shutil
import sys
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest

pytest.importorskip("mcp")       # the mcp extra

from PySide6.QtWidgets import QApplication

from pysimplemask import __version__
from pysimplemask.agent import runtime
from pysimplemask.agent.tools import TOOLS
from pysimplemask.gui.control.main_window import SimpleMaskGUI


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def rundir():
    path = tempfile.mkdtemp(prefix="psm-", dir="/tmp")
    yield runtime.Path(path)
    shutil.rmtree(path, ignore_errors=True)


def _client(rundir, cwd, steps):
    """Start the bridge as a client does and run ``steps(session)`` in it."""
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def main():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "pysimplemask", "mcp"],
            cwd=str(cwd),
            # a client hands on little of its environment: the directory of
            # the test windows has to be named
            env={**os.environ, runtime.ENV_RUNTIME_DIR: str(rundir)},
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            return await steps(session)

    return anyio.run(main)


def _with_window(qapp, fn, timeout=90):
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001  (handed to the test)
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
    return box["value"]


def _text(result):
    return json.loads(result.content[0].text)


def test_a_client_finds_the_window_and_makes_a_qmap(qapp, rundir, tmp_path):
    yy, xx = np.indices((120, 140))
    r = np.hypot(yy - 55.3, xx - 71.6)
    mean = 3000.0 / (1.0 + (r / 8.0) ** 3) + 0.5
    mean[r < 9] = 0.0
    work = tmp_path / "work"
    work.mkdir()
    with h5py.File(work / "scan.h5", "w") as h:
        h["/entry/data/data"] = np.random.default_rng(3).poisson(
            mean, size=(6, 120, 140)).astype(np.uint16)

    gui = SimpleMaskGUI()
    assert gui.start_agent_server(directory=rundir)

    async def steps(session):
        init = await session.initialize()
        listed = (await session.list_tools()).tools
        out = {"init": init, "tools": listed}
        out["state"] = await session.call_tool("get_state", {})
        out["load"] = await session.call_tool("load_data", {"path": "scan.h5"})
        out["center"] = await session.call_tool("find_center", {"start": "brightest"})
        out["view"] = await session.call_tool("view_image", {"around_center": 25})
        center = _text(out["center"])["center"]
        out["shape"] = await session.call_tool(
            "mask_shape", {"shape": "circle", "x": center["x"], "y": center["y"], "radius": 12})
        out["apply"] = await session.call_tool("mask_apply", {})
        out["partition"] = await session.call_tool(
            "compute_partition", {"kind": "q-phi", "dq_num": 4, "sq_num": 12})
        out["save"] = await session.call_tool("save_qmap", {"path": "out/qmap.hdf"})
        out["refused"] = await session.call_tool("mask_apply", {})
        out["bad"] = await session.call_tool("set_center", {"x": "left", "y": 1})
        return out

    (work / "out").mkdir()
    try:
        out = _with_window(qapp, lambda: _client(rundir, work, steps))
    finally:
        gui.stop_agent_server()

    assert out["init"].server_info.name == "pysimplemask"
    assert out["init"].server_info.version == __version__
    assert "x is the column" in out["init"].instructions
    assert [tool.name for tool in out["tools"]] == [tool["name"] for tool in TOOLS]
    by_name = {tool.name: tool for tool in out["tools"]}
    assert by_name["get_state"].annotations.read_only_hint is True
    assert by_name["mask_apply"].annotations.read_only_hint is False
    assert by_name["mask_shape"].input_schema["required"] == ["shape"]

    assert _text(out["state"])["dataset"] is None
    # the relative path was that of the client's folder, not of the window's
    assert _text(out["load"])["file"] == str(work / "scan.h5")
    center = _text(out["center"])["center"]
    assert abs(center["x"] - 71.6) < 1 and abs(center["y"] - 55.3) < 1
    text, image = out["view"].content
    assert image.type == "image" and image.mime_type == "image/png" and len(image.data) > 1000
    assert "_images" not in text.text
    assert _text(out["apply"])["pixels_removed"] == _text(out["shape"])["pixels_removed_if_applied"]
    assert _text(out["partition"])["computed"] is True
    assert _text(out["save"])["path"] == str(work / "out" / "qmap.hdf")
    assert out["refused"].is_error and out["bad"].is_error
    assert "x must be a number" in out["bad"].content[0].text

    with h5py.File(work / "out" / "qmap.hdf") as f:
        processing = json.loads(f["/qmap/processing"][()])
    draw = next(s for s in processing["mask_steps"] if s["target"] == "mask_draw")
    assert draw["actor"] == "agent" and draw["agent_client"]     # the client's own name
    assert gui.sm.dset.fname == str(work / "scan.h5") and not gui.sm.mask[55, 72]


def test_a_client_without_a_window_is_told_to_start_one(qapp, rundir, tmp_path):
    async def steps(session):
        await session.initialize()
        return (await session.call_tool("get_state", {}),
                await session.call_tool("list_windows", {}))

    state, windows = _client(rundir, tmp_path, steps)
    assert state.is_error and "No pySimpleMask window is running" in state.content[0].text
    assert _text(windows)["windows"] == []
