from __future__ import annotations

import re
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Text Tools MCP Server")


@mcp.tool()
def text_stats(text: str) -> dict:
    """
    Return simple text statistics.

    This is our external MCP tool.
    The Analyst Agent uses this tool.
    """

    words = re.findall(r"\w+", text)
    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    return {
        "word_count": len(words),
        "character_count": len(text),
        "number_count": len(numbers),
        "numbers_found": numbers[:20],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
