# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The runtime directory, the files that announce a window, the socket."""

import json
import os
import stat

import pytest

from pysimplemask.agent import runtime


def test_runtime_dir_is_made_for_the_user_alone(tmp_path, monkeypatch):
    target = tmp_path / "rt"
    monkeypatch.setenv(runtime.ENV_RUNTIME_DIR, str(target))
    assert runtime.runtime_dir() == target
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_runtime_dir_default_does_not_depend_on_the_session(monkeypatch):
    """A window started from the desktop and a bridge started by a client do
    not have the same XDG_RUNTIME_DIR or TMPDIR: neither may be used."""
    monkeypatch.delenv(runtime.ENV_RUNTIME_DIR, raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/elsewhere")
    monkeypatch.setenv("TMPDIR", "/var/tmp/elsewhere")
    assert str(runtime.runtime_dir(create=False)) == f"/tmp/pysimplemask-{os.getuid()}"


def test_runtime_dir_open_to_others_is_closed(tmp_path, monkeypatch):
    target = tmp_path / "rt"
    target.mkdir(mode=0o755)
    os.chmod(target, 0o755)
    monkeypatch.setenv(runtime.ENV_RUNTIME_DIR, str(target))
    runtime.runtime_dir()
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_runtime_dir_that_is_not_a_directory_is_refused(tmp_path, monkeypatch):
    target = tmp_path / "rt"
    target.write_text("")
    monkeypatch.setenv(runtime.ENV_RUNTIME_DIR, str(target))
    with pytest.raises(runtime.RuntimeDirError):
        runtime.runtime_dir(create=False)


def test_runtime_dir_behind_a_link_is_refused(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv(runtime.ENV_RUNTIME_DIR, str(link))
    with pytest.raises(runtime.RuntimeDirError):
        runtime.runtime_dir(create=False)


def test_socket_path_too_long_says_what_to_do(tmp_path):
    deep = tmp_path / ("d" * 120)
    with pytest.raises(runtime.RuntimeDirError, match=runtime.ENV_RUNTIME_DIR):
        runtime.socket_path(1, deep)


def test_instance_file_is_private_and_listed(rundir):
    sock = runtime.socket_path(os.getpid(), rundir)
    sock.write_text("")         # stands for the socket
    path = runtime.write_instance({"pid": os.getpid(), "socket": str(sock), "started": 5}, rundir)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [info["pid"] for info in runtime.list_instances(rundir)] == [os.getpid()]


def test_list_instances_removes_what_a_dead_window_left(rundir):
    dead = 2 ** 22 + 12345      # above the largest pid of a Linux system
    sock = runtime.socket_path(dead, rundir)
    sock.write_text("")
    runtime.write_instance({"pid": dead, "socket": str(sock)}, rundir)
    assert runtime.list_instances(rundir) == []
    assert not runtime.instance_file(dead, rundir).exists() and not sock.exists()


def test_list_instances_skips_a_window_without_its_socket(rundir):
    runtime.write_instance({"pid": os.getpid(), "socket": str(rundir / "gone.sock")}, rundir)
    assert runtime.list_instances(rundir) == []


def test_list_instances_skips_what_is_not_an_instance(rundir):
    (rundir / "junk.json").write_text("{not json")
    (rundir / "other.json").write_text(json.dumps({"no": "pid"}))
    assert runtime.list_instances(rundir) == []


def test_list_instances_of_no_directory_is_empty(tmp_path):
    assert runtime.list_instances(tmp_path / "nothing") == []


def test_connection_sends_a_request_and_returns_the_result(fake_window):
    window = fake_window()
    window.answers["get_state"] = {"dataset": None}
    connection = runtime.Connection(window.path, timeout=5)
    assert connection.request("call", {"tool": "get_state", "arguments": {}}) == {"dataset": None}
    assert connection.request("hello")["protocol"] == runtime.PROTOCOL_VERSION
    connection.close()
    assert [r["id"] for r in window.requests] == [1, 2]


def test_connection_raises_what_the_window_refused(fake_window):
    window = fake_window()
    window.answers["find_center"] = ValueError("no data is loaded")
    connection = runtime.Connection(window.path, timeout=5)
    with pytest.raises(runtime.WindowError, match="no data is loaded"):
        connection.request("call", {"tool": "find_center", "arguments": {}})
    # the connection is still good: a refusal is an answer
    assert connection.request("hello")["pid"] == window.pid
    connection.close()


def test_connection_gives_up_on_a_window_that_does_not_answer(fake_window):
    window = fake_window()
    window.silent = True
    connection = runtime.Connection(window.path, timeout=0.3)
    with pytest.raises(runtime.WindowGone, match="did not answer"):
        connection.request("call", {"tool": "load_data", "arguments": {}})


def test_connection_to_nothing_is_a_window_gone(rundir):
    with pytest.raises(runtime.WindowGone):
        runtime.Connection(rundir / "none.sock").request("hello")


def test_connection_notices_a_window_that_closed(fake_window):
    window = fake_window()
    connection = runtime.Connection(window.path, timeout=5)
    connection.request("hello")
    window.close()
    with pytest.raises(runtime.WindowGone):
        connection.request("hello")


def test_no_runtime_dir_without_a_user_id(monkeypatch, tmp_path):
    """Windows has no ``os.getuid``: a reason, not an AttributeError."""
    monkeypatch.setenv(runtime.ENV_RUNTIME_DIR, str(tmp_path / "rt"))
    monkeypatch.delattr(os, "getuid")
    with pytest.raises(runtime.RuntimeDirError, match="not available on this system"):
        runtime.runtime_dir()
    assert not (tmp_path / "rt").exists()
