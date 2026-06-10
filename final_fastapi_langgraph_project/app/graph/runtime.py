from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma


# These values are initialized on FastAPI startup.
VECTORSTORE: Chroma | None = None
MCP_CLIENT: Any = None
MCP_TOOLS_BY_NAME: dict[str, Any] = {}

# In-memory session events before writing local reports.
SESSION_EVENTS: dict[str, list[dict[str, Any]]] = {}
