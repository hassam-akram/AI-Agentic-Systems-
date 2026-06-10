from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


# Load .env values
load_dotenv()


mcp = FastMCP("Safe File Reader Server")


def get_allowed_dir() -> Path:
    """Get allowed directory from .env and resolve it safely."""

    allowed_dir = os.getenv("ALLOWED_DIR", "allowed_files")
    return Path(allowed_dir).resolve()


@mcp.tool()
def read_file(path: str) -> str:
    """
    Read a file from the allowed directory only.

    Args:
        path: File name or relative path inside the allowed directory.

    Returns:
        File content as text.
    """

    allowed_dir = get_allowed_dir()

    requested_path = Path(path)

    # If user passes "ai_notes.txt", read allowed_files/ai_notes.txt.
    # If user passes "allowed_files/ai_notes.txt", still handle safely.
    if not requested_path.is_absolute():
        requested_path = allowed_dir / requested_path

    requested_path = requested_path.resolve()

    # Security check: file must stay inside allowed directory.
    if not str(requested_path).startswith(str(allowed_dir)):
        return "Access denied. You can only read files inside the allowed directory."

    if not requested_path.exists():
        available_files = [file.name for file in allowed_dir.glob("*.txt")]
        return (
            f"File not found: {path}\n"
            f"Allowed directory: {allowed_dir}\n"
            f"Available files: {available_files}"
        )

    if not requested_path.is_file():
        return "The requested path is not a file."

    try:
        return requested_path.read_text(encoding="utf-8")
    except Exception as error:
        return f"Could not read file. Error: {error}"


if __name__ == "__main__":
    # stdio means this server runs as a local subprocess.
    mcp.run(transport="stdio")