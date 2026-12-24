# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""``pysimplemask mcp``: the bridge as an MCP server on stdin and stdout.

The only module that needs the ``mcp`` package (the ``mcp`` extra), and all
that knows its API: the tools are those of ``tools.py`` and the work is done
by ``bridge.Bridge``. An LLM client (Claude Code, Pi) starts this process and
ends it; it holds nothing that outlives it.
"""

from __future__ import annotations

from pysimplemask import __version__
from pysimplemask.agent.bridge import Bridge
from pysimplemask.agent.tools import INSTRUCTIONS, READ_ONLY_TOOLS, SERVER_NAME


def build_server(bridge: Bridge):
    """The MCP server that offers the tools of ``bridge``."""
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server

    async def list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool["name"],
                    description=tool["description"],
                    input_schema=tool["inputSchema"],
                    annotations=types.ToolAnnotations(
                        read_only_hint=tool["name"] in READ_ONLY_TOOLS,
                        open_world_hint=False,
                    ),
                )
                for tool in bridge.tools()
            ]
        )

    async def call_tool(ctx, params):
        if not bridge.client_name:
            # who is asking: the window shows it, and marks its steps with it
            client = getattr(ctx.session, "client_params", None)
            info = getattr(client, "client_info", None)
            bridge.client_name = getattr(info, "name", "") or ""
        # the window answers when the work is done: wait for it off the loop
        reply = await anyio.to_thread.run_sync(bridge.call, params.name, params.arguments or {})
        content = [types.TextContent(type="text", text=reply.text)]
        content += [
            types.ImageContent(type="image", data=data, mime_type=mime)
            for mime, data in reply.images
        ]
        return types.CallToolResult(content=content, is_error=reply.is_error)

    return Server(
        SERVER_NAME,
        version=__version__,
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def serve(cwd: str | None = None) -> None:
    """Serve one client on stdio until it closes the connection."""
    import anyio
    from mcp.server.stdio import stdio_server

    server = build_server(Bridge(cwd=cwd))

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)
