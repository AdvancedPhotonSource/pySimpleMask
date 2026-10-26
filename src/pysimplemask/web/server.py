# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Flask + Dash application, the module-level model singleton, and the console entry point.

The app serves one :class:`~pysimplemask.core.model.SimpleMaskModel` to one user (a
local tool, like the Qt GUI): every callback works on ``model``. The layout is built again
for every page load, so a reload shows the file already loaded on the server.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
from functools import partial

import dash
import flask

from pysimplemask import __version__
from pysimplemask.core.model import SimpleMaskModel

LOOPBACK_HOSTS = ("localhost", ".localhost", "127.0.0.1", "::1", "[::1]")

# Module-level singletons — single-user, single-process.
server = flask.Flask(__name__)
app = dash.Dash(__name__, server=server, title="pySimpleMask", update_title=None)
model = SimpleMaskModel()

# The folder the file table opens on and the file pre-filled in the path box (``--path``).
settings = {"root": os.getcwd(), "initial_path": ""}


@server.route("/resources/logo.svg")
def _logo():
    """The package logo for the top bar (Dash serves only its ``assets`` folder)."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources", "logo.svg")
    return flask.send_file(path, mimetype="image/svg+xml")


def is_loopback(host: str) -> bool:
    """True for a name or address of this machine's loopback interface."""
    name = str(host).strip().strip("[]").lower()
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def trusted_hosts(host: str = "127.0.0.1") -> list[str] | None:
    """The host names the server answers to when it listens on ``host``: the loopback names
    and ``host`` itself, so a web page that rebinds its own name to this machine is refused.
    None (any host) when it listens on every interface (0.0.0.0, ::)."""
    if host in ("0.0.0.0", "::", ""):
        return None
    hosts = list(LOOPBACK_HOSTS)
    if not is_loopback(host):
        hosts += [host, f"[{host}]"] if ":" in host else [host]
    return hosts


def restrict_hosts(flask_server: flask.Flask, hosts) -> None:
    """Refuse (400) requests whose Host header is not one of ``hosts`` (None: any)."""
    if hosts is None:
        return
    if "TRUSTED_HOSTS" in flask_server.config:            # Flask 3.1 or later
        flask_server.config["TRUSTED_HOSTS"] = list(hosts)
        return
    from flask import abort, request
    from werkzeug.sansio.utils import host_is_trusted

    @flask_server.before_request
    def _check_host():
        if not host_is_trusted(request.headers.get("Host", ""), list(hosts)):
            abort(400, "untrusted host")


def configure(path: str | None = None, host: str = "127.0.0.1") -> dash.Dash:
    """Register the layout and callbacks on ``app``: ``path`` is the folder the file table
    opens on, or a data file to pre-fill (its folder is opened)."""
    from pysimplemask.web import (  # noqa: F401  (importing registers the callbacks)
        callbacks,
        layout,
        mask_callbacks,
        partition_callbacks,
    )

    root, initial = os.getcwd(), ""
    if path:
        path = os.path.abspath(os.path.expanduser(path))
        if os.path.isdir(path):
            root = path
        else:
            initial = path
            root = os.path.dirname(path) or os.getcwd()
    settings.update(root=root, initial_path=initial)
    restrict_hosts(server, trusted_hosts(host))
    app.layout = partial(layout.build_layout, model, settings)      # built again for every page load
    return app


def server_url(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def run_web(host: str = "127.0.0.1", port: int = 8050, path: str | None = None, debug: bool = False) -> None:
    """Start the Dash web server (``pysimplemask web`` and ``pysimplemask-web``)."""
    configure(path=path, host=host)
    print(f"pySimpleMask {__version__} web interface at {server_url(host, port)}")
    app.run(host=host, port=port, debug=debug and is_loopback(host))


def main_web() -> None:
    """Console-script entry point: ``pysimplemask-web``."""
    parser = argparse.ArgumentParser(prog="pysimplemask-web", description="Launch the pySimpleMask web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port number (default: 8050)")
    parser.add_argument("--path", default=None,
                        help="Folder the file browser opens on, or a data file to pre-fill (default: cwd)")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug/hot-reload mode (loopback only)")
    args = parser.parse_args()
    run_web(host=args.host, port=args.port, path=args.path, debug=args.debug)
