# Copyright © UChicago Argonne LLC
# See LICENSE file for details

"""Exercises pysimplemask.spec's per-platform branches without needing a real
PyInstaller install or a macOS/Windows machine.

PyInstaller runs .spec files with exec(), injecting SPECPATH and the
Analysis/PYZ/EXE/BUNDLE/COLLECT builder names into the execution namespace.
We reproduce that here with recording stand-ins so the branch logic (which
builder gets which name/icon/bundle id) has real test coverage instead of
only being checkable by actually building on each target OS.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_SOURCE = (REPO_ROOT / "pysimplemask.spec").read_text()


class _Recorder:
    """Stand-in for a PyInstaller builder class; records every call."""

    def __init__(self):
        self.calls = []
        self.results = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        result = object()
        self.results.append(result)
        return result


class _AnalysisStub:
    """Stand-in for PyInstaller's Analysis result.

    The spec accesses a.pure (for PYZ) and a.scripts/a.binaries/a.datas (for
    EXE/COLLECT) across its three platform branches, so all four must exist.
    """

    def __init__(self, *args, **kwargs):
        self.pure = []
        self.scripts = []
        self.binaries = []
        self.datas = []


def _run_spec(monkeypatch, platform, analysis=_AnalysisStub):
    monkeypatch.setattr(sys, "platform", platform)
    exe_recorder = _Recorder()
    bundle_recorder = _Recorder()
    collect_recorder = _Recorder()
    namespace = {
        "SPECPATH": str(REPO_ROOT),
        "Analysis": analysis,
        "PYZ": lambda *a, **k: object(),
        "EXE": exe_recorder,
        "BUNDLE": bundle_recorder,
        "COLLECT": collect_recorder,
    }
    exec(compile(SPEC_SOURCE, "pysimplemask.spec", "exec"), namespace)
    return exe_recorder, bundle_recorder, collect_recorder


def test_macos_branch_wraps_exe_in_app_bundle(monkeypatch):
    exe_rec, bundle_rec, collect_rec = _run_spec(monkeypatch, "darwin")

    assert len(exe_rec.calls) == 1
    assert len(collect_rec.calls) == 1
    assert len(bundle_rec.calls) == 1

    _, exe_kwargs = exe_rec.calls[0]
    assert exe_kwargs["codesign_identity"] is None
    assert exe_kwargs["exclude_binaries"] is True

    bundle_args, bundle_kwargs = bundle_rec.calls[0]
    assert bundle_args[0] is collect_rec.results[0]
    assert bundle_kwargs["name"] == "pySimpleMask.app"
    assert bundle_kwargs["bundle_identifier"] == "gov.anl.aps.pysimplemask"
    assert bundle_kwargs["icon"].endswith("packaging/macos/icon.icns")


def test_windows_branch_unchanged_no_bundle(monkeypatch):
    exe_rec, bundle_rec, collect_rec = _run_spec(monkeypatch, "win32")

    assert len(exe_rec.calls) == 1
    assert len(bundle_rec.calls) == 0
    _, exe_kwargs = exe_rec.calls[0]
    assert exe_kwargs["icon"].endswith("packaging/icon.ico")


def test_linux_branch_unchanged_uses_collect(monkeypatch):
    exe_rec, bundle_rec, collect_rec = _run_spec(monkeypatch, "linux")

    assert len(exe_rec.calls) == 1
    assert len(collect_rec.calls) == 1
    assert len(bundle_rec.calls) == 0


def test_bundle_leaves_out_the_web_app(monkeypatch):
    captured = {}

    def analysis(*args, **kwargs):
        captured.update(kwargs)
        return _AnalysisStub()

    _run_spec(monkeypatch, "linux", analysis=analysis)

    # cli.py imports pysimplemask.web; the packaged app starts in main_gui
    # and never goes through it, so it must not be forced into the bundle.
    assert "pysimplemask.cli" not in captured["hiddenimports"]
    assert {"pysimplemask.web", "dash", "plotly", "flask"} <= set(captured["excludes"])


def test_bundle_leaves_out_the_mcp_bridge(monkeypatch):
    captured = {}

    def analysis(*args, **kwargs):
        captured.update(kwargs)
        return _AnalysisStub()

    _run_spec(monkeypatch, "linux", analysis=analysis)

    assert {"mcp", "pysimplemask.agent.stdio"} <= set(captured["excludes"])


_TIMEPIX_READER = "pysimplemask.core.reader.formats.timepix4_reader"
_NUMBA_MODULES = {"numba", "llvmlite"}


def _analysis_of_spec(monkeypatch):
    captured = {}

    def analysis(*args, **kwargs):
        captured.update(kwargs)
        return _AnalysisStub()

    _run_spec(monkeypatch, "linux", analysis=analysis)
    return captured


@pytest.mark.parametrize("value", [None, "", "0"])
def test_bundle_reads_timepix_without_numba_by_default(monkeypatch, value):
    """numba is left out also in a build environment that has it."""
    monkeypatch.delenv("PYSIMPLEMASK_NUMBA", raising=False)
    if value is not None:
        monkeypatch.setenv("PYSIMPLEMASK_NUMBA", value)
    captured = _analysis_of_spec(monkeypatch)
    assert _TIMEPIX_READER in captured["hiddenimports"]
    assert _NUMBA_MODULES <= set(captured["excludes"])
    assert not _NUMBA_MODULES & set(captured["hiddenimports"])


def test_bundle_with_numba_when_asked_for(monkeypatch):
    monkeypatch.setenv("PYSIMPLEMASK_NUMBA", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    captured = _analysis_of_spec(monkeypatch)
    assert _NUMBA_MODULES | {_TIMEPIX_READER} <= set(captured["hiddenimports"])
    assert not _NUMBA_MODULES & set(captured["excludes"])


def test_numba_must_be_there_when_asked_for(monkeypatch):
    monkeypatch.setenv("PYSIMPLEMASK_NUMBA", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="numba is not installed"):
        _analysis_of_spec(monkeypatch)


def test_packaged_app_starts_without_agent_control(monkeypatch):
    """The packaged entry point turns the listener and its indicator off: the
    bundle has no bridge, and on Windows there is no socket to listen on."""
    pytest.importorskip("PySide6")
    spec = importlib.util.spec_from_file_location(
        "packaged_entrypoint", REPO_ROOT / "packaging" / "entrypoint.py"
    )
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)

    calls = []
    monkeypatch.setattr(entrypoint, "main_gui", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(sys, "argv", ["pySimpleMask", "--path", "/data"])
    entrypoint.run()
    assert calls == [(("/data",), {"agent": False, "agent_indicator": False})]
