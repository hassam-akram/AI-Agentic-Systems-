from __future__ import annotations

from app.core.config import settings
from app.core.llm import call_llm
from app.core.utils import message_to_text


def trim_and_summarize_messages(
    messages: list[dict[str, str]],
    old_summary: str,
) -> tuple[list[dict[str, str]], str]:
    """Keep only last 10 active messages and summarize older ones."""

    if len(messages) <= settings.MAX_RECENT_MESSAGES:
        return messages, old_summary

    older = messages[: -settings.MAX_RECENT_MESSAGES]
    recent = messages[-settings.MAX_RECENT_MESSAGES :]

    older_text = "\n".join(message_to_text(msg) for msg in older)

    prompt = f"""
Update the running conversation summary.

Old summary:
{old_summary}

Older messages:
{older_text}

Keep important facts, preferences, decisions, and task context.
Keep it concise.
"""

    summary = call_llm(
        system_prompt="You summarize conversation memory.",
        user_prompt=prompt,
    )

    return recent, summary
