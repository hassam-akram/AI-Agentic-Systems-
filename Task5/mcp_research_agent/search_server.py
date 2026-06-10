from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


# Load .env values
load_dotenv()


mcp = FastMCP("Mock Web Search Server")


def load_search_data() -> list[dict]:
    """Load mock search results from a JSON file."""

    file_name = os.getenv("SEARCH_RESULTS_FILE", "search_results.json")
    file_path = Path(file_name)

    if not file_path.exists():
        return []

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def score_result(query: str, text: str) -> int:
    """Very simple keyword matching score."""

    query_words = set(re.findall(r"\w+", query.lower()))
    text_words = set(re.findall(r"\w+", text.lower()))

    return len(query_words.intersection(text_words))


@mcp.tool()
def search_web(query: str) -> str:
    """
    Search the mock web results database.

    Args:
        query: The research search query.

    Returns:
        Matching mock search results as text.
    """

    results = load_search_data()

    if not results:
        return "No mock search results found. Check search_results.json."

    scored_results = []

    for item in results:
        combined_text = f"{item.get('title', '')} {item.get('snippet', '')}"
        score = score_result(query, combined_text)
        scored_results.append((score, item))

    scored_results.sort(key=lambda x: x[0], reverse=True)

    # Keep best 3 results. If nothing matches, still return first 3.
    top_results = [item for score, item in scored_results[:3] if score > 0]

    if not top_results:
        top_results = [item for _, item in scored_results[:3]]

    output_lines = []

    for index, item in enumerate(top_results, start=1):
        output_lines.append(
            f"""
Result {index}
Title: {item.get("title", "No title")}
URL: {item.get("url", "No URL")}
Snippet: {item.get("snippet", "No snippet")}
""".strip()
        )

    return "\n\n".join(output_lines)


if __name__ == "__main__":
    # stdio means this server runs as a local subprocess.
    mcp.run(transport="stdio")