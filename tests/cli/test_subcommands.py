# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for pysimplemask subcommand dispatcher."""

import argparse
import sys
from unittest.mock import patch, MagicMock

import pytest


def test_run_web_importable():
    from pysimplemask.web.server import run_web  # noqa: F401
    assert callable(run_web)


# ---------------------------------------------------------------------------
# _add_build_args
# ---------------------------------------------------------------------------


def test_add_build_args_produces_same_defaults_as_build_qmap_args():
    """_add_build_args adds identical arguments to any parser."""
    from pysimplemask.cli import _add_build_args, _build_qmap_args
    import h5py
    import numpy as np
    import tempfile
    import pathlib

    # Create a minimal HDF5 so _build_qmap_args doesn't fail on the file check
    with tempfile.TemporaryDirectory() as d:
        p = str(pathlib.Path(d) / "scan.h5")
        with h5py.File(p, "w") as h:
            h["/entry/data/data"] = np.zeros((2, 4, 4), dtype=np.uint16)

        # Reference: old interface
        ref = _build_qmap_args([p])

        # New interface: add args to a fresh parser
        new_parser = argparse.ArgumentParser()
        _add_build_args(new_parser)
        new_args = new_parser.parse_args([p])

    assert new_args.beamline == ref.beamline
    assert new_args.dq_num == ref.dq_num
    assert new_args.mode == ref.mode
    assert new_args.output_qmap == ref.output_qmap


# ---------------------------------------------------------------------------
# main() subcommand dispatch
# ---------------------------------------------------------------------------


def test_main_no_subcommand_launches_gui(monkeypatch):
    """pysimplemask with no subcommand calls main_gui, with no path: the cwd
    it then starts in is not a folder that --path named."""
    pytest.importorskip("PySide6")  # the patched module imports Qt
    monkeypatch.setattr(sys, "argv", ["pysimplemask"])
    mock_gui = MagicMock(return_value=0)
    with patch("pysimplemask.gui.app.main_gui", mock_gui):
        from pysimplemask import cli
        try:
            cli.main()
        except SystemExit:
            pass
    mock_gui.assert_called_once_with(None)


def test_main_gui_subcommand_passes_path(monkeypatch, tmp_path):
    """pysimplemask gui --path /tmp calls main_gui with that path."""
    pytest.importorskip("PySide6")  # the patched module imports Qt
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "gui", "--path", str(tmp_path)])
    mock_gui = MagicMock(return_value=0)
    with patch("pysimplemask.gui.app.main_gui", mock_gui):
        from pysimplemask import cli
        try:
            cli.main()
        except SystemExit:
            pass
    mock_gui.assert_called_once_with(str(tmp_path))


def test_main_web_subcommand_calls_run_web(monkeypatch):
    """pysimplemask web --host 0.0.0.0 --port 9000 calls run_web with those args."""
    monkeypatch.setattr(
        sys, "argv",
        ["pysimplemask", "web", "--host", "0.0.0.0", "--port", "9000"],
    )
    mock_run = MagicMock()
    with patch("pysimplemask.web.server.run_web", mock_run):
        from pysimplemask import cli
        cli.main()
    mock_run.assert_called_once_with(
        host="0.0.0.0", port=9000, path=None, debug=False
    )


def test_main_combine_subcommand_calls_combine(monkeypatch, tmp_path):
    """pysimplemask combine a.h5 b.h5 out.h5 calls combine_qmap_files with a file list."""
    a = str(tmp_path / "a.h5")
    b = str(tmp_path / "b.h5")
    o = str(tmp_path / "out.h5")
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "combine", a, b, o])
    mock_combine = MagicMock()
    with patch("pysimplemask.core.partition.combine_qmap_files", mock_combine):
        from pysimplemask import cli
        cli.main()
    mock_combine.assert_called_once_with([a, b], o)


def test_main_combine_subcommand_supports_more_than_two_files(monkeypatch, tmp_path):
    """pysimplemask combine a.h5 b.h5 c.h5 out.h5 forwards all input files as a list."""
    a, b, c = (str(tmp_path / f"{name}.h5") for name in "abc")
    o = str(tmp_path / "out.h5")
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "combine", a, b, c, o])
    mock_combine = MagicMock()
    with patch("pysimplemask.core.partition.combine_qmap_files", mock_combine):
        from pysimplemask import cli
        cli.main()
    mock_combine.assert_called_once_with([a, b, c], o)


def test_main_combine_subcommand_exits_nonzero_on_value_error(monkeypatch, tmp_path):
    """A ValueError from combine_qmap_files (e.g. too few files) exits 1, not a traceback."""
    a = str(tmp_path / "a.h5")
    o = str(tmp_path / "out.h5")
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "combine", a, o])
    mock_combine = MagicMock(
        side_effect=ValueError("combine_qmap_files requires at least two input files, got 1")
    )
    with patch("pysimplemask.core.partition.combine_qmap_files", mock_combine):
        from pysimplemask import cli
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
    assert exc_info.value.code == 1


def test_main_build_subcommand_calls_run_build(monkeypatch, tmp_path):
    """pysimplemask build FILE --no-find-center calls _run_build_qmap."""
    import h5py
    import numpy as np
    p = str(tmp_path / "scan.h5")
    with h5py.File(p, "w") as h:
        h["/entry/data/data"] = np.zeros((2, 4, 4), dtype=np.uint16)
    monkeypatch.setattr(
        sys, "argv", ["pysimplemask", "build", p, "--no-find-center"]
    )
    mock_run = MagicMock()
    with patch("pysimplemask.cli._run_build_qmap", mock_run):
        from pysimplemask import cli
        cli.main()
    mock_run.assert_called_once()
    call_args = mock_run.call_args[0][0]
    assert call_args.dataset == p
    assert call_args.no_find_center is True


def test_build_qmap_args_still_works_directly():
    """_build_qmap_args([...]) still works — no regression on existing interface."""
    import h5py
    import numpy as np
    import tempfile
    import pathlib
    with tempfile.TemporaryDirectory() as d:
        p = str(pathlib.Path(d) / "scan.h5")
        with h5py.File(p, "w") as h:
            h["/entry/data/data"] = np.zeros((2, 4, 4), dtype=np.uint16)
        from pysimplemask.cli import _build_qmap_args
        args = _build_qmap_args([p])
    assert args.dataset == p
    assert args.mode == "q-phi"


def test_main_toplevel_path_launches_gui(monkeypatch, tmp_path):
    """pysimplemask --path DIR (no subcommand) calls main_gui with DIR."""
    pytest.importorskip("PySide6")  # the patched module imports Qt
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "--path", str(tmp_path)])
    mock_gui = MagicMock(return_value=0)
    with patch("pysimplemask.gui.app.main_gui", mock_gui):
        from pysimplemask import cli
        try:
            cli.main()
        except SystemExit:
            pass
    mock_gui.assert_called_once_with(str(tmp_path))


def test_build_subcommand_metadata_fname_passes_through(monkeypatch, tmp_path):
    """pysimplemask build FILE --metadata-fname META forwards metadata_fname to read_data."""
    import h5py
    import numpy as np
    p = str(tmp_path / "scan.h5")
    meta = str(tmp_path / "custom_meta.hdf")
    with h5py.File(p, "w") as h:
        h["/entry/data/data"] = np.zeros((2, 4, 4), dtype=np.uint16)
    monkeypatch.setattr(
        sys, "argv", ["pysimplemask", "build", p, "--metadata-fname", meta]
    )
    mock_run = MagicMock()
    with patch("pysimplemask.cli._run_build_qmap", mock_run):
        from pysimplemask import cli
        cli.main()
    mock_run.assert_called_once()
    call_args = mock_run.call_args[0][0]
    assert call_args.metadata_fname == meta


def test_main_report_subcommand_calls_generate_report_from_qmap(monkeypatch, tmp_path):
    """pysimplemask report qmap.hdf with options calls generate_report_from_qmap."""
    qmap = str(tmp_path / "qmap.hdf")
    out = str(tmp_path / "report.png")
    data = str(tmp_path / "scan.h5")
    monkeypatch.setattr(
        sys, "argv",
        [
            "pysimplemask", "report", qmap,
            "-o", out,
            "-d", data,
            "--beamline", "APS_8IDI",
            "--crop-half-size", "150",
            "--orientation", "portrait",
        ],
    )
    mock_gen = MagicMock()
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        cli.main()
    mock_gen.assert_called_once_with(
        qmap,
        output_path=out,
        raw_data=data,
        crop_half_size=150,
        beamline="APS_8IDI",
        begin_idx=0,
        num_frames=-1,
        orientation="portrait",
    )


def test_main_report_subcommand_default_args(monkeypatch, tmp_path):
    """pysimplemask report qmap.hdf uses default options."""
    qmap = str(tmp_path / "qmap.hdf")
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "report", qmap])
    mock_gen = MagicMock()
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        cli.main()
    mock_gen.assert_called_once_with(
        qmap,
        output_path=None,
        raw_data=None,
        crop_half_size=100,
        beamline="APS_8IDI",
        begin_idx=0,
        num_frames=-1,
        orientation="landscape",
    )


def test_main_report_subcommand_with_num_frames(monkeypatch, tmp_path):
    """pysimplemask report forwards --num-frames and --begin-idx."""
    qmap = str(tmp_path / "qmap.hdf")
    monkeypatch.setattr(
        sys, "argv",
        ["pysimplemask", "report", qmap, "--begin-idx", "50", "--num-frames", "200"],
    )
    mock_gen = MagicMock()
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        cli.main()
    mock_gen.assert_called_once_with(
        qmap,
        output_path=None,
        raw_data=None,
        crop_half_size=100,
        beamline="APS_8IDI",
        begin_idx=50,
        num_frames=200,
        orientation="landscape",
    )


def test_main_report_subcommand_exits_nonzero_on_error(monkeypatch, tmp_path):
    """pysimplemask report exits 1 when report generation fails."""
    qmap = str(tmp_path / "qmap.hdf")
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "report", qmap])
    mock_gen = MagicMock(side_effect=FileNotFoundError("file not found"))
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
    assert exc_info.value.code == 1


def test_report_cli_standalone(tmp_path):
    """pysimplemask-report standalone CLI calls generate_report_from_qmap."""
    qmap = str(tmp_path / "qmap.hdf")
    out = str(tmp_path / "report.pdf")
    mock_gen = MagicMock()
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        cli.report_cli([qmap, "-o", out, "--begin-idx", "10", "--num-frames", "500"])
    mock_gen.assert_called_once_with(
        qmap,
        output_path=out,
        raw_data=None,
        crop_half_size=100,
        beamline="APS_8IDI",
        begin_idx=10,
        num_frames=500,
        orientation="landscape",
    )


def test_report_cli_standalone_exits_nonzero_on_error(tmp_path):
    """pysimplemask-report exits 1 on exception."""
    qmap = str(tmp_path / "qmap.hdf")
    mock_gen = MagicMock(side_effect=ValueError("bad qmap"))
    with patch("pysimplemask.core.report.generate_report_from_qmap", mock_gen):
        from pysimplemask import cli
        with pytest.raises(SystemExit) as exc_info:
            cli.report_cli([qmap])
    assert exc_info.value.code == 1



# ---------------------------------------------------------------------------
# agent control: gui --no-agent, mcp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["gui", "--no-agent"], ["--no-agent"], ["--no-agent", "gui"]])
def test_no_agent_reaches_main_gui(monkeypatch, argv):
    pytest.importorskip("PySide6")  # the patched module imports Qt
    monkeypatch.setattr(sys, "argv", ["pysimplemask", *argv])
    mock_gui = MagicMock(return_value=0)
    with patch("pysimplemask.gui.app.main_gui", mock_gui):
        from pysimplemask import cli
        try:
            cli.main()
        except SystemExit:
            pass
    mock_gui.assert_called_once_with(None, agent=False)


def test_mcp_config_prints_the_entry_as_json(monkeypatch, capsys):
    import json

    from pysimplemask import cli

    monkeypatch.setattr(sys, "argv", ["pysimplemask", "mcp", "config", "--agent", "pi"])
    cli.main()
    captured = capsys.readouterr()
    entry = json.loads(captured.out)["mcpServers"]["pysimplemask"]    # stdout: JSON alone
    assert entry["command"] == sys.executable and entry["args"] == ["-m", "pysimplemask", "mcp"]
    assert entry["exposure"] == "direct"
    assert ".pi/mcp.json" in captured.err


def test_mcp_runs_the_bridge(monkeypatch):
    from pysimplemask import cli

    served = []
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "mcp"])
    with patch("pysimplemask.agent.stdio.serve", lambda: served.append(True)):
        cli.main()
    assert served == [True]


def test_mcp_without_the_extra_says_what_to_install(monkeypatch, capsys):
    from pysimplemask import cli

    def missing():
        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

    monkeypatch.setattr(sys, "argv", ["pysimplemask", "mcp"])
    with patch("pysimplemask.agent.stdio.serve", missing), pytest.raises(SystemExit):
        cli.main()
    assert "pysimplemask[mcp]" in capsys.readouterr().err


def test_python_m_pysimplemask_is_the_command():
    import subprocess

    out = subprocess.run([sys.executable, "-m", "pysimplemask", "--version"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.startswith("pySimpleMask ")
