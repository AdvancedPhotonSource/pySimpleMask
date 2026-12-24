# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The entry that makes an LLM client start the bridge (``pysimplemask mcp config``).

Both clients read a JSON file of the project with a ``mcpServers`` object;
they differ in its place and in one key.
"""

from __future__ import annotations

import json
import sys

from pysimplemask.agent.tools import SERVER_NAME

AGENTS = ("claude", "pi")
# the file of a project that each client reads its MCP servers from
CONFIG_FILES = {"claude": ".mcp.json", "pi": ".pi/mcp.json"}


def server_entry(agent: str = "claude", python: str | None = None) -> dict:
    """How ``agent`` starts the bridge: this interpreter, by its full path, so
    the bridge is of the same installation as the window started beside it."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}: one of {', '.join(AGENTS)}")
    entry = {
        "type": "stdio",
        "command": python or sys.executable,
        "args": ["-m", "pysimplemask", "mcp"],
    }
    if agent == "pi":
        # the tools by their own names, not behind Pi's one proxy tool
        entry["exposure"] = "direct"
    return entry


def render(agent: str = "claude", python: str | None = None) -> str:
    """The JSON to merge into the client's file of MCP servers."""
    return json.dumps({"mcpServers": {SERVER_NAME: server_entry(agent, python)}}, indent=2)


def explain(agent: str = "claude", python: str | None = None) -> str:
    """Where the entry goes, for a person."""
    entry = server_entry(agent, python)
    lines = [f"Merge this into {CONFIG_FILES[agent]} of the folder you start the agent in."]
    if agent == "claude":
        command = " ".join([entry["command"], *entry["args"]])
        lines += [
            f"Or let Claude Code write it: claude mcp add {SERVER_NAME} -- {command}",
            (
                f'To allow its tools without a prompt each time, add "mcp__{SERVER_NAME}" to '
                "permissions.allow in .claude/settings.json."
            ),
        ]
    lines.append("Then start the window (pysimplemask) and the agent, in any order.")
    return "\n".join(lines)
