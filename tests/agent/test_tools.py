# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The tools as an LLM client is told of them."""

import subprocess
import sys

from pysimplemask.agent import config, tools


def test_every_tool_has_a_name_a_description_and_an_object_schema():
    names = [tool["name"] for tool in tools.TOOLS]
    assert len(names) == len(set(names))
    for tool in tools.TOOLS:
        assert tool["name"].isidentifier()
        assert len(tool["description"]) > 40, tool["name"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        for key in schema.get("required", []):
            assert key in schema["properties"], (tool["name"], key)
        for key, spec in schema["properties"].items():
            assert "type" in spec, (tool["name"], key)


def test_positions_are_named_x_and_y_never_a_pair():
    """A bare pair invites (row, column) and (x, y) to be mixed up."""
    for tool in tools.TOOLS:
        for key, spec in tool["inputSchema"]["properties"].items():
            if spec["type"] == "array":
                assert spec["items"]["type"] == "object", (tool["name"], key)
            assert key not in ("center", "position", "point", "xy", "vh"), (tool["name"], key)


def test_the_tables_name_tools_that_exist():
    names = {tool["name"] for tool in tools.TOOLS}
    assert set(tools.PATH_ARGUMENTS) <= tools.WINDOW_TOOL_NAMES
    for name, keys in tools.PATH_ARGUMENTS.items():
        properties = next(t for t in tools.TOOLS if t["name"] == name)["inputSchema"]["properties"]
        assert set(keys) <= set(properties)
    assert tools.READ_ONLY_TOOLS <= names
    assert tools.BRIDGE_TOOL_NAMES.isdisjoint(tools.WINDOW_TOOL_NAMES)


def test_nothing_that_changes_the_session_is_marked_read_only():
    for name in tools.READ_ONLY_TOOLS:
        assert not name.startswith(("mask_", "set_", "save_", "load_", "compute_", "remove_"))
    assert "find_center" not in tools.READ_ONLY_TOOLS


def test_no_tool_runs_code_or_reaches_a_widget():
    """The tools are those of the domain: nothing takes code, a widget name
    or a command."""
    for tool in tools.TOOLS:
        assert not any(word in tool["name"] for word in ("python", "exec", "eval", "widget", "click"))
        assert not {"code", "script", "command", "widget"} & set(tool["inputSchema"]["properties"])


def test_the_hash_tells_a_changed_tool():
    changed = [dict(tool) for tool in tools.WINDOW_TOOLS]
    changed[0]["description"] += " "
    assert tools._digest(changed) != tools.TOOLS_HASH
    assert tools._digest(tools.WINDOW_TOOLS) == tools.TOOLS_HASH


def test_the_instructions_state_the_conventions():
    text = tools.INSTRUCTIONS
    for word in ("x is the column", "y is the row", "mask_apply", "user_changes", "save_qmap"):
        assert word in text


def test_the_beamstop_is_masked_before_the_center_is_searched():
    """The search follows the shadow of an unmasked beamstop (several pixels off
    the beam in simulations), so the usual order masks it first, and both the
    instructions and the tool say to search again if it was not."""
    usual = tools.INSTRUCTIONS.split("A usual order of work:")[1]
    assert usual.index("mask the beamstop") < usual.index("find_center")
    assert "search again" in usual
    find_center = next(t for t in tools.WINDOW_TOOLS if t["name"] == "find_center")
    assert "shadow of the beamstop" in find_center["description"]
    assert "search again" in find_center["description"]
    mask_shape = next(t for t in tools.WINDOW_TOOLS if t["name"] == "mask_shape")
    assert "at the beam center" not in mask_shape["description"]


def test_the_bridge_imports_neither_qt_nor_the_gui():
    """The bridge is started by a client, often where no display is: it must
    not need the gui extra."""
    code = (
        "import sys\n"
        "import pysimplemask.agent.bridge, pysimplemask.agent.config, pysimplemask.agent.render\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'pyqtgraph', 'mcp')"
        " or m.startswith('pysimplemask.gui')]\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_config_entry_starts_this_interpreter():
    entry = config.server_entry("claude")
    assert entry == {"type": "stdio", "command": sys.executable, "args": ["-m", "pysimplemask", "mcp"]}
    assert config.server_entry("pi", python="/x/python")["exposure"] == "direct"
    assert config.server_entry("pi", python="/x/python")["command"] == "/x/python"


def test_config_render_is_the_json_a_client_reads():
    import json

    rendered = json.loads(config.render("claude", python="/x/python"))
    assert list(rendered["mcpServers"]) == ["pysimplemask"]
    assert ".mcp.json" in config.explain("claude") and ".pi/mcp.json" in config.explain("pi")
    assert "mcp__pysimplemask" in config.explain("claude")


def test_config_refuses_an_unknown_agent():
    import pytest

    with pytest.raises(ValueError):
        config.server_entry("emacs")
