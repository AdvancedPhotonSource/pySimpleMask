# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Between an LLM client and a window: which window, and what to tell the model.

The client starts one bridge (``pysimplemask mcp``) and speaks MCP to it; the
bridge finds the window and passes each tool on over the window's socket.
This module is the bridge without MCP: ``Bridge.call(tool, arguments)`` gives
a ``Reply`` (text, pictures, error or not). ``stdio.py`` wraps it for the
client, and the tests call it as it is.

Which window: the only one, if there is one. Of several, the one that was
started in the folder the client works in, if that settles it; else the model
is told to ask (``list_windows``, ``use_window``). A window that was used
stays the one, and nothing is ever sent to another in its place without a
word: when it is gone the tool fails, saying so.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pysimplemask import __version__
from pysimplemask.agent import runtime
from pysimplemask.agent.tools import (
    BRIDGE_TOOL_NAMES,
    PATH_ARGUMENTS,
    TOOLS,
    TOOLS_HASH,
    WINDOW_TOOL_NAMES,
)

LAUNCH_HINT = (
    "Ask the user to start one (`pysimplemask`, or `pysimplemask --path <file>` to load a "
    "file at once), on this host and as this user, then try again. These tools cannot start it."
)


@dataclass
class Reply:
    """What a tool gave: ``text`` (JSON, or the reason of an error) and
    ``images`` as (mime type, base64 data)."""

    text: str
    images: list[tuple[str, str]] = field(default_factory=list)
    is_error: bool = False


class BridgeError(RuntimeError):
    """A tool cannot be passed on; the message is for the model."""


def _same_folder(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return os.path.realpath(a) == os.path.realpath(b)


class Bridge:
    """One client's way to the windows of this user on this host."""

    def __init__(self, cwd: str | None = None, directory: str | os.PathLike | None = None,
                 timeout: float = runtime.DEFAULT_TIMEOUT):
        self.cwd = os.path.abspath(cwd or os.getcwd())
        self.directory = Path(directory) if directory is not None else None
        self.timeout = timeout
        self.client_name = ""
        # The window tells a client what its user did since the client's last
        # command: it knows the client by this, across reconnections.
        self.client_id = uuid.uuid4().hex
        self._pid: int | None = None            # the window in use
        self._connection: runtime.Connection | None = None
        self._hello: dict[str, Any] = {}
        self._warned = False
        # a client may send two tools at once; the window takes one at a time
        self._lock = threading.Lock()

    # ── the tools ─────────────────────────────────────────────────────────────

    @staticmethod
    def tools() -> list[dict[str, Any]]:
        return TOOLS

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Reply:
        """Carry out tool ``name``. Never raises: what went wrong is the text
        of a reply that is an error, which the model reads."""
        arguments = dict(arguments or {})
        with self._lock:
            try:
                if name in BRIDGE_TOOL_NAMES:
                    result = getattr(self, f"_tool_{name}")(**arguments)
                elif name in WINDOW_TOOL_NAMES:
                    result = self._forward(name, arguments)
                else:
                    raise BridgeError(f"there is no tool {name!r}")
            except (BridgeError, runtime.WindowError, runtime.RuntimeDirError) as exc:
                return Reply(self._with_warning(str(exc), failed=True), is_error=True)
            except runtime.WindowGone as exc:
                self._drop()
                return Reply(
                    f"{exc}. Call get_state to see whether the window is still there "
                    "and what state it is in.",
                    is_error=True,
                )
            except TypeError as exc:        # wrong arguments of a tool of the bridge
                return Reply(f"{name}: {exc}", is_error=True)
        images = [(image["mime"], image["data"]) for image in result.pop("_images", [])]
        warning = self._with_warning("", failed=False)
        if warning:
            result["version_warning"] = warning
        return Reply(json.dumps(result), images=images)

    def _tool_list_windows(self) -> dict[str, Any]:
        windows = []
        for info in self._instances():
            entry = {
                "pid": info["pid"],
                "started_in": info.get("cwd"),
                "started": time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime(info.get("started", 0))
                ),
                "version": info.get("version"),
                "in_use": info["pid"] == self._pid,
                "same_folder_as_you": _same_folder(info.get("cwd"), self.cwd),
            }
            connection = runtime.Connection(info["socket"], timeout=runtime.CONNECT_TIMEOUT)
            try:
                entry["dataset"] = connection.request("info").get("dataset")
            except (runtime.WindowGone, runtime.WindowError):
                entry["dataset"] = None
                entry["note"] = "does not answer: it may be busy, or waiting in a dialog"
            finally:
                connection.close()
            windows.append(entry)
        result: dict[str, Any] = {"windows": windows, "your_folder": self.cwd}
        if not windows:
            result["note"] = "No pySimpleMask window is running. " + LAUNCH_HINT
        return result

    def _tool_use_window(self, pid: int) -> dict[str, Any]:
        for info in self._instances():
            if info["pid"] == pid:
                self._connect(info)
                return {
                    "using": pid,
                    "started_in": info.get("cwd"),
                    "dataset": self._hello.get("dataset"),
                }
        raise BridgeError(f"no window with pid {pid} is running: see list_windows")

    # ── which window ──────────────────────────────────────────────────────────

    def _instances(self) -> list[dict[str, Any]]:
        directory = self.directory or runtime.runtime_dir(create=False)
        return runtime.list_instances(directory)

    def _describe(self, instances: list[dict[str, Any]]) -> str:
        return "; ".join(
            f"pid {info['pid']} (started in {info.get('cwd')})" for info in instances
        )

    def _choose(self) -> dict[str, Any]:
        """The instance to send a tool to, when none is in use."""
        instances = self._instances()
        if not instances:
            raise BridgeError("No pySimpleMask window is running. " + LAUNCH_HINT)
        if len(instances) == 1:
            return instances[0]
        here = [info for info in instances if _same_folder(info.get("cwd"), self.cwd)]
        if len(here) == 1:
            return here[0]
        raise BridgeError(
            f"{len(instances)} pySimpleMask windows are open and it is not clear which one "
            f"is meant: {self._describe(instances)}. Call list_windows to see what each has "
            "loaded, ask the user if that does not settle it, then use_window(pid)."
        )

    def _connect(self, info: dict[str, Any]) -> None:
        self._drop()
        connection = runtime.Connection(info["socket"], timeout=self.timeout)
        hello = connection.request(
            "hello",
            {
                "client_id": self.client_id,
                "client_name": self.client_name,
                "protocol": runtime.PROTOCOL_VERSION,
                "version": __version__,
                "tools_hash": TOOLS_HASH,
            },
        )
        if hello.get("protocol") != runtime.PROTOCOL_VERSION:
            connection.close()
            raise BridgeError(
                f"the window (pid {info['pid']}) runs pysimplemask {hello.get('version')}, "
                f"which this bridge ({__version__}) cannot talk to. Ask the user to restart "
                "the window, or the client, so that both run the same version."
            )
        self._connection, self._hello, self._pid = connection, hello, int(info["pid"])
        self._warned = False

    def _drop(self) -> None:
        if self._connection is not None:
            self._connection.close()
        self._connection = None

    def _window(self) -> runtime.Connection:
        """The connection to the window in use, choosing one if there is none."""
        if self._pid is not None:
            still = [info for info in self._instances() if info["pid"] == self._pid]
            if not still:
                gone, self._pid = self._pid, None
                self._drop()
                others = self._instances()
                rest = (
                    f"Other windows are open: {self._describe(others)}. Call the tool again "
                    "to go on with one of them (use_window chooses among several)."
                    if others
                    else LAUNCH_HINT
                )
                raise BridgeError(
                    f"The window you were working with (pid {gone}) was closed, and what "
                    f"it had not saved is lost. {rest}"
                )
            if self._connection is None:
                self._connect(still[0])
        else:
            self._connect(self._choose())
        assert self._connection is not None
        return self._connection

    # ── passing a tool on ─────────────────────────────────────────────────────

    def _resolve_paths(self, name: str, arguments: dict[str, Any]) -> None:
        """A relative path is one of the client's folder, not of the folder
        the window happened to be started in."""
        for key in PATH_ARGUMENTS.get(name, ()):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                value = os.path.expanduser(value)
                arguments[key] = os.path.normpath(os.path.join(self.cwd, value))

    def _forward(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._resolve_paths(name, arguments)
        connection = self._window()
        result = connection.request("call", {"tool": name, "arguments": arguments})
        result.setdefault("window", self._pid)
        return result

    def _with_warning(self, text: str, failed: bool) -> str:
        """``text`` with a word about a window of another version, when there
        is one: on the first reply of a connection, and on every failure
        (which the difference may explain)."""
        theirs = self._hello.get("tools_hash")
        if self._connection is None or theirs in (None, TOOLS_HASH):
            return text
        if self._warned and not failed:
            return text
        self._warned = True
        warning = (
            f"the window runs pysimplemask {self._hello.get('version')} and this bridge "
            f"{__version__}: some tools or arguments differ between them. If a tool fails "
            "for no clear reason, ask the user to restart the window (or the client) so "
            "that both run the same version."
        )
        return f"{text} (Note: {warning})" if text else warning
