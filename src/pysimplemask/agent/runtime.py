# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Where the windows announce themselves, and how a bridge talks to one.

A window that takes commands writes ``<pid>.json`` in the runtime directory
and listens on ``<pid>.sock`` beside it. The directory belongs to the user
and nobody else can enter it (mode 700): that is the whole of the access
control, so it is checked before anything is read from or written to it.

On the socket each message is one line of JSON. A request is
``{"id": n, "method": "hello" | "call", "params": {...}}``; the answer is
``{"id": n, "ok": true, "result": {...}}`` or
``{"id": n, "ok": false, "error": {"message": "..."}}``.
"""

from __future__ import annotations

import json
import os
import socket
import stat
from pathlib import Path
from typing import Any

# Raised when the messages on the socket change in a way an older peer cannot
# read. The tools themselves are compared by ``tools.TOOLS_HASH``.
PROTOCOL_VERSION = 1

ENV_RUNTIME_DIR = "PYSIMPLEMASK_RUNTIME_DIR"
# A load of a large file is one command: longer than this and the bridge
# gives up waiting (the window still finishes it).
DEFAULT_TIMEOUT = 600.0
CONNECT_TIMEOUT = 3.0
# The path of a unix socket has to fit in 108 bytes (104 on macOS).
MAX_SOCKET_PATH = 100


class RuntimeDirError(RuntimeError):
    """The runtime directory cannot be used: not ours, or open to others."""


class WindowError(RuntimeError):
    """The window refused a command or could not do it; the message is for
    the model, which can act on it."""


class WindowGone(RuntimeError):
    """The window did not answer: closed, crashed, or the wait ran out."""


def runtime_dir(create: bool = True) -> Path:
    """The directory of this user's windows on this host.

    ``$PYSIMPLEMASK_RUNTIME_DIR`` if set, else ``/tmp/pysimplemask-<uid>``.
    Neither ``$XDG_RUNTIME_DIR`` nor ``$TMPDIR`` is used: a window started
    from a desktop session and a bridge started by an LLM client often do not
    have the same ones, and would then never find each other.
    """
    if not hasattr(os, "getuid"):
        # Windows: no user id to keep the directory to, and no Unix socket in it
        raise RuntimeDirError("agent control is not available on this system (it needs Unix sockets)")
    override = os.environ.get(ENV_RUNTIME_DIR)
    path = Path(override) if override else Path("/tmp") / f"pysimplemask-{os.getuid()}"
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        return path
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeDirError(f"{path} is not a directory of this user")
    if info.st_mode & 0o077:
        # ours, but open: an old umask, or made by hand
        os.chmod(path, 0o700)
    return path


def instance_file(pid: int, directory: Path | None = None) -> Path:
    return (directory or runtime_dir()) / f"{pid}.json"


def socket_path(pid: int, directory: Path | None = None) -> Path:
    path = (directory or runtime_dir()) / f"{pid}.sock"
    if len(os.fsencode(path)) > MAX_SOCKET_PATH:
        raise RuntimeDirError(
            f"{path} is too long for a socket; set ${ENV_RUNTIME_DIR} to a shorter directory"
        )
    return path


def write_instance(info: dict[str, Any], directory: Path | None = None) -> Path:
    """Announce a window: ``info`` needs ``pid`` and ``socket``."""
    path = instance_file(info["pid"], directory)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(info, f)
    os.replace(tmp, path)
    return path


def remove_instance(pid: int, directory: Path | None = None) -> None:
    directory = directory or runtime_dir(create=False)
    for path in (directory / f"{pid}.json", directory / f"{pid}.sock"):
        try:
            path.unlink()
        except OSError:
            pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:      # a process of somebody else: not one of ours
        return False
    return True


def list_instances(directory: Path | None = None) -> list[dict[str, Any]]:
    """The windows that are running, oldest first. What a window that died
    without cleaning up left behind is removed."""
    directory = directory or runtime_dir(create=False)
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.json")):
        try:
            info = json.loads(path.read_text())
            pid = int(info["pid"])
            sock = info["socket"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not _alive(pid) or not os.path.exists(sock):
            remove_instance(pid, directory)
            continue
        found.append(info)
    found.sort(key=lambda info: info.get("started", 0))
    return found


class Connection:
    """A bridge's connection to one window: one request at a time."""

    def __init__(self, path: str | os.PathLike, timeout: float = DEFAULT_TIMEOUT):
        self.path = str(path)
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._next_id = 0

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(CONNECT_TIMEOUT)
        try:
            sock.connect(self.path)
        except OSError as exc:
            sock.close()
            raise WindowGone(f"cannot reach the window at {self.path}: {exc}") from exc
        self._sock = sock
        self._buffer = b""

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one request and wait for its answer.

        Raises ``WindowError`` when the window answers with an error and
        ``WindowGone`` when it does not answer; the connection is closed then,
        since what arrives later would be taken for the answer to the next
        request.
        """
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        self._next_id += 1
        request_id = self._next_id
        line = json.dumps({"id": request_id, "method": method, "params": params or {}})
        try:
            self._sock.settimeout(self.timeout)
            self._sock.sendall(line.encode() + b"\n")
            while True:
                answer = self._read_line()
                if answer.get("id") == request_id:
                    break
        except TimeoutError as exc:
            self.close()
            raise WindowGone(
                f"the window did not answer within {self.timeout:.0f} s; it may still be working"
            ) from exc
        except (OSError, ValueError) as exc:
            self.close()
            raise WindowGone(f"lost the window: {exc}") from exc
        if answer.get("ok"):
            return answer.get("result") or {}
        error = answer.get("error") or {}
        raise WindowError(error.get("message") or "the window gave no reason")

    def _read_line(self) -> dict[str, Any]:
        assert self._sock is not None
        while b"\n" not in self._buffer:
            chunk = self._sock.recv(1 << 16)
            if not chunk:
                raise OSError("the window closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return json.loads(line)
