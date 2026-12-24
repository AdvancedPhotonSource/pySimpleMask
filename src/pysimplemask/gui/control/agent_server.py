# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The window's end of agent control: a local socket, and who may act when.

``AgentServer`` listens on a socket that only this user can open (see
``pysimplemask.agent.runtime``) and carries out the commands a bridge sends,
one at a time, on the thread of the window: a command runs as a click would,
between two events of the event loop. Nothing here knows about MCP.

``dispatch`` is the whole of it without the socket (the tests call it): it
makes the agent the actor for the time of one tool, and tells the agent what
the person at the window changed since its last command.
"""

from __future__ import annotations

import json
import logging
import os
import socket as _socket
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtNetwork, QtWidgets

from pysimplemask import __version__
from pysimplemask.agent import runtime
from pysimplemask.agent.tools import READ_ONLY_TOOLS, TOOLS_HASH
from pysimplemask.gui.control.action import ActionError
from pysimplemask.gui.control.agent_tools import AgentTools

logger = logging.getLogger(__name__)

HISTORY_LENGTH = 100
# how many changes of the person at the window one result lists at most
MAX_USER_CHANGES = 12


def to_plain(value):
    """``json.dumps(default=...)`` for what the model and numpy hand out."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _summary(tool: str, arguments: dict) -> str:
    """One command as a line of the history."""
    parts = []
    for key, value in arguments.items():
        text = json.dumps(value, default=to_plain)
        parts.append(f"{key}={text if len(text) <= 40 else text[:37] + '...'}")
    return f"{tool}({', '.join(parts)})"


def _outcome(result: dict) -> str:
    """What a command came to, in a few words, for the history."""
    parts = []
    if "path" in result:
        parts.append(f"wrote {result['path']}")
    elif "file" in result:
        parts.append(f"loaded {os.path.basename(str(result['file']))}")
    if "previous_center" in result and "center" in result:
        center = result["center"]
        parts.append(f"center at x = {center['x']:.2f}, y = {center['y']:.2f}")
    if "changed" in result and isinstance(result["changed"], dict):
        parts.append("set " + ", ".join(result["changed"]))
    if "pixels_removed_if_applied" in result:
        parts.append(f"preview: would mask {result['pixels_removed_if_applied']} more pixels")
    if "pixels_removed" in result:
        parts.append(f"masked {result['pixels_removed']} more pixels")
    if "dynamic" in result and "static" in result:
        parts.append(
            f"partition of {result['dynamic']['bins']} dynamic and "
            f"{result['static']['bins']} static bins"
        )
    if "valid_fraction" in result:
        parts.append(f"{result['valid_fraction']:.1%} of the image is kept")
    for key in ("note", "warning"):
        if key in result:
            parts.append(str(result[key]))
    return "; ".join(parts) or "done"


class AgentServer(QtCore.QObject):
    """Takes the commands of agents for one main window."""

    # "off", "ready" (listening, nobody connected), "connected", "acting";
    # and the text to show with it
    state_changed = QtCore.Signal(str, str)
    # a command was carried out, or refused: an entry of ``history``
    command_done = QtCore.Signal(dict)

    def __init__(self, window, directory=None, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.tools = AgentTools(window)
        self.directory = Path(directory) if directory is not None else None
        self.history = deque(maxlen=HISTORY_LENGTH)
        self._server = None
        self._buffers = {}          # connection -> bytes not yet a whole line
        self._clients = {}          # connection -> {"id", "name"}
        self._seen = {}             # client id -> revision of the window it last saw
        self._busy = False
        self._state = "off"

    # ── listening ─────────────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        return self._state

    def is_listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    def start(self) -> bool:
        """Listen, and announce the window. False (with the reason in the
        log) when that cannot be done; the window then works as without."""
        if self.is_listening():
            return True
        try:
            directory = self.directory or runtime.runtime_dir()
            path = runtime.socket_path(os.getpid(), directory)
        except (OSError, runtime.RuntimeDirError) as exc:
            logger.warning("agent control is off: %s", exc)
            return False
        if path.exists():
            path.unlink()       # of a process that had this pid before
        server = QtNetwork.QLocalServer(self)
        server.setSocketOptions(QtNetwork.QLocalServer.SocketOption.UserAccessOption)
        if not server.listen(str(path)):
            logger.warning("agent control is off: cannot listen on %s: %s", path, server.errorString())
            return False
        try:
            runtime.write_instance(
                {
                    "pid": os.getpid(),
                    "socket": str(path),
                    "host": _socket.gethostname(),
                    "cwd": os.getcwd(),
                    "started": time.time(),
                    "version": __version__,
                    "protocol": runtime.PROTOCOL_VERSION,
                    "tools_hash": TOOLS_HASH,
                },
                directory,
            )
        except OSError as exc:
            # a window nobody can find: do not listen, and say why
            server.close()
            logger.warning("agent control is off: cannot announce the window: %s", exc)
            return False
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        self.directory = directory
        logger.info("agent control: listening on %s", path)
        self._set_state("ready")
        return True

    def stop(self) -> None:
        if self._server is None:
            return
        for connection in list(self._buffers):
            connection.disconnectFromServer()
        self._server.close()
        self._server = None
        runtime.remove_instance(os.getpid(), self.directory)
        self._buffers.clear()
        self._clients.clear()
        self._set_state("off")

    def _set_state(self, state: str, text: str = "") -> None:
        self._state = state
        self.state_changed.emit(state, text)

    def _idle_state(self) -> None:
        names = sorted({c.get("name") or "agent" for c in self._clients.values()})
        if self._buffers:
            self._set_state("connected", ", ".join(names))
        else:
            self._set_state("ready" if self.is_listening() else "off")

    # ── the socket ────────────────────────────────────────────────────────────

    def _on_new_connection(self) -> None:
        while self._server is not None and self._server.hasPendingConnections():
            connection = self._server.nextPendingConnection()
            self._buffers[connection] = b""
            connection.readyRead.connect(lambda c=connection: self._on_ready_read(c))
            connection.disconnected.connect(lambda c=connection: self._on_disconnected(c))
        self._idle_state()

    def _on_disconnected(self, connection) -> None:
        self._buffers.pop(connection, None)
        self._clients.pop(connection, None)
        connection.deleteLater()
        if not self._busy:
            self._idle_state()

    def _on_ready_read(self, connection) -> None:
        if connection not in self._buffers:
            return
        self._buffers[connection] += bytes(connection.readAll())
        while connection in self._buffers and b"\n" in self._buffers[connection]:
            line, rest = self._buffers[connection].split(b"\n", 1)
            self._buffers[connection] = rest
            if not line.strip():
                continue
            answer = self._answer(connection, line)
            connection.write(json.dumps(answer, default=to_plain).encode() + b"\n")
            connection.flush()

    def _answer(self, connection, line: bytes) -> dict:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params") or {}
            if method == "hello":
                result = self._hello(connection, params)
            elif method == "info":
                result = self._info()
            elif method == "call":
                client = self._clients.get(connection, {})
                result = self.dispatch(
                    params.get("tool"),
                    params.get("arguments") or {},
                    client_id=client.get("id", ""),
                    client_name=client.get("name", ""),
                )
            else:
                raise ActionError(f"unknown method {method!r}")
        except ActionError as exc:
            return {"id": request_id, "ok": False, "error": {"message": str(exc)}}
        except Exception as exc:  # noqa: BLE001  (a fault of ours: the window goes on)
            logger.error("agent command failed:\n%s", traceback.format_exc())
            message = f"the window failed to do this ({type(exc).__name__}: {exc})"
            return {"id": request_id, "ok": False, "error": {"message": message}}
        return {"id": request_id, "ok": True, "result": result}

    def _hello(self, connection, params: dict) -> dict:
        client_id = str(params.get("client_id") or id(connection))
        self._clients[connection] = {"id": client_id, "name": str(params.get("client_name") or "")}
        # what was done before the agent came is not news to it
        self._seen.setdefault(client_id, self.window._revision)
        self._idle_state()
        return self._info()

    def _info(self) -> dict:
        window = self.window
        dataset = None
        if window.sm.is_ready():
            dataset = os.path.realpath(window.sm.dset.fname)
        return {
            "protocol": runtime.PROTOCOL_VERSION,
            "version": __version__,
            "tools_hash": TOOLS_HASH,
            "pid": os.getpid(),
            "cwd": os.getcwd(),
            "dataset": dataset,
        }

    # ── one command ───────────────────────────────────────────────────────────

    def dispatch(self, tool: str, arguments: dict | None = None, client_id: str = "",
                 client_name: str = "") -> dict:
        """Carry out one tool for an agent and return its result, with the
        ``revision`` of the session and, if the person at the window changed
        something since this client's last command, ``user_changes``.

        Raises ``ActionError`` when the tool cannot be done as asked, when
        another command is under way, or when the window waits for an answer
        of its user (a dialog is open)."""
        window = self.window
        arguments = dict(arguments or {})
        if self._busy:
            raise ActionError("the window is carrying out another command: try again when it is done")
        dialog = QtWidgets.QApplication.activeModalWidget()
        if dialog is not None:
            raise ActionError(
                f"a dialog is open in the window ({dialog.windowTitle() or 'no title'}): "
                "the user has to close it first"
            )

        seen = self._seen.setdefault(client_id, window._revision)
        user_changes = []
        for revision, actor, what in window._changes:
            if revision > seen and actor == "user" and (not user_changes or user_changes[-1] != what):
                user_changes.append(what)

        entry = {"time": time.time(), "tool": tool, "client": client_name,
                 "command": _summary(str(tool), arguments), "ok": False, "outcome": ""}
        self._busy = True
        window._actor, window._actor_client = "agent", client_name or None
        self._set_state("acting", str(tool))
        window.statusbar.showMessage(f"agent: {entry['command']}", 8000)
        try:
            result = self.tools.call(tool, arguments)
            entry["ok"] = True
            entry["outcome"] = _outcome(result)
        except ActionError as exc:
            entry["outcome"] = str(exc)
            raise
        except Exception as exc:
            entry["outcome"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            window._actor, window._actor_client = "user", None
            self._busy = False
            self._seen[client_id] = window._revision
            if tool not in READ_ONLY_TOOLS or not entry["ok"]:
                self.history.append(entry)
                self.command_done.emit(entry)
                if not entry["ok"]:
                    window.statusbar.showMessage(f"agent: {tool} refused: {entry['outcome']}", 8000)
            self._idle_state()

        result["revision"] = window._revision
        if user_changes:
            result["user_changes"] = user_changes[-MAX_USER_CHANGES:]
            result["user_changes_note"] = (
                "the user did this in the window since your last call; "
                "call get_state before relying on what you knew"
            )
        return result
