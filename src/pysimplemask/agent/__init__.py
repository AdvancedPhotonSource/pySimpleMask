# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Driving a running pySimpleMask window from an LLM client, over MCP.

An LLM client (Claude Code, Pi) starts ``pysimplemask mcp``, the *bridge*: a
small MCP server on stdio. The bridge finds the windows of this user on this
host and forwards each tool call to one of them over a local socket that only
this user can open; the window does it on its own thread, as a click would,
and answers with what changed::

    client <-- MCP, stdio --> bridge <-- json lines, local socket --> window

* ``runtime`` — where the windows announce themselves, and the socket client.
* ``tools`` — the tools: names, descriptions and argument schemas, the text
  that tells a model how to use them.
* ``render`` — the pictures of the image a tool returns.
* ``bridge`` — which window a call goes to, and what goes back to the client.
* ``stdio`` — the MCP server itself; the only module that needs the ``mcp``
  package (the ``mcp`` extra).
* ``config`` — the entry that makes a client start the bridge.

None of them imports Qt. The half inside the window is
``gui/control/agent_server.py`` (the socket) and ``agent_tools.py`` (what each
tool does there).
"""
