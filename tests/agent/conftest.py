# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Windows that are not windows: a thread behind a socket that answers as one."""

import json
import os
import shutil
import socket
import tempfile
import threading
import time

import pytest

from pysimplemask.agent import runtime
from pysimplemask.agent.tools import TOOLS_HASH


@pytest.fixture
def rundir():
    """A runtime directory with a short path: that of a socket has to fit in
    about a hundred bytes, which pytest's tmp_path can exceed."""
    path = tempfile.mkdtemp(prefix="psm-", dir="/tmp")
    os.chmod(path, 0o700)
    yield runtime.Path(path)
    shutil.rmtree(path, ignore_errors=True)


class FakeWindow:
    """Answers on a socket as a window does, and remembers what it was asked.

    ``pid`` is that of this process (an instance has to be alive to be
    listed), so several fake windows share it unless given another live one.
    """

    def __init__(self, directory, pid=None, cwd="/somewhere", version="1.0",
                 tools_hash=TOOLS_HASH, protocol=runtime.PROTOCOL_VERSION,
                 dataset=None, started=None):
        self.directory = directory
        self.pid = pid or os.getpid()
        self.version, self.tools_hash, self.protocol = version, tools_hash, protocol
        self.dataset = dataset
        self.requests = []
        self.answers = {}           # tool -> result dict, or an Exception to refuse with
        self.silent = False         # take a request and never answer it
        self.path = runtime.socket_path(self.pid, directory)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.path))
        self._server.listen(4)
        self._server.settimeout(0.1)
        self._stop = threading.Event()
        self._threads = []
        runtime.write_instance(
            {"pid": self.pid, "socket": str(self.path), "cwd": cwd,
             "started": started if started is not None else time.time(),
             "version": version, "protocol": protocol, "tools_hash": tools_hash},
            directory,
        )
        self._accepting = threading.Thread(target=self._accept, daemon=True)
        self._accepting.start()

    def _accept(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def _info(self):
        return {"protocol": self.protocol, "version": self.version,
                "tools_hash": self.tools_hash, "pid": self.pid, "dataset": self.dataset}

    def _serve(self, conn):
        buffer = b""
        conn.settimeout(0.1)
        with conn:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    request = json.loads(line)
                    self.requests.append(request)
                    if self.silent:
                        continue
                    answer = {"id": request["id"], "ok": True}
                    if request["method"] in ("hello", "info"):
                        answer["result"] = self._info()
                    else:
                        tool = request["params"]["tool"]
                        given = self.answers.get(tool, {"done": tool})
                        if isinstance(given, Exception):
                            answer = {"id": request["id"], "ok": False,
                                      "error": {"message": str(given)}}
                        else:
                            answer["result"] = dict(given)
                    conn.sendall(json.dumps(answer).encode() + b"\n")

    def calls(self):
        """The (tool, arguments) the window was asked to carry out."""
        return [(r["params"]["tool"], r["params"]["arguments"])
                for r in self.requests if r["method"] == "call"]

    def close(self, clean=True):
        self._stop.set()
        self._server.close()
        self._accepting.join(timeout=2)
        for thread in self._threads:
            thread.join(timeout=2)
        if clean:
            runtime.remove_instance(self.pid, self.directory)


@pytest.fixture
def fake_window(rundir):
    """A factory of fake windows in ``rundir``; all are closed afterwards."""
    made = []

    def make(**kwargs):
        window = FakeWindow(rundir, **kwargs)
        made.append(window)
        return window

    yield make
    for window in made:
        window.close()


@pytest.fixture
def other_pid():
    """The pid of another live process of this user, for a second window."""
    import subprocess
    import sys

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    yield process.pid
    process.kill()
    process.wait()
