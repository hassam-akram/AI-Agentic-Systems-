from __future__ import annotations

from datetime import datetime


def now() -> str:
    """Return readable timestamp."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def message_to_text(message: dict[str, str]) -> str:
    """Convert a chat message dictionary to readable text."""

    return f"{message.get('role', 'unknown')}: {message.get('content', '')}"
