from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient


async def load_mcp_client_and_tools() -> tuple[Any, dict[str, Any]]:
    """Connect to the local MCP server and load available tools."""

    root_dir = Path(__file__).resolve().parents[2]
    server_path = str(root_dir / "app" / "mcp_tools" / "text_tools_server.py")

    client = MultiServerMCPClient(
        {
            "text_tools": {
                "command": sys.executable,
                "args": [server_path],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()
    return client, {tool.name: tool for tool in tools}


def call_mcp_text_stats(text: str, tools_by_name: dict[str, Any]) -> str:
    """Call the external MCP text_stats tool."""

    tool = tools_by_name.get("text_stats")

    if tool is None:
        return "MCP tool text_stats was not available."

    try:
        result = asyncio.run(
            tool.ainvoke(
                {
                    "text": text[:5000],
                }
            )
        )
        return str(result)

    except Exception as error:
        return f"MCP tool call failed: {error}"
