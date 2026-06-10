from __future__ import annotations

import json
import uuid

from langgraph.store.memory import InMemoryStore

from app.core.config import settings
from app.core.llm import call_llm, extract_json
from app.core.utils import now


STORE = InMemoryStore()


def memory_namespace(user_id: str) -> tuple[str, str]:
    """Create memory namespace for one user."""

    return (user_id, "long_term_memories")


def load_memories_from_disk() -> None:
    """Load long-term memories from JSON backup into InMemoryStore."""

    if not settings.LONG_MEMORY_FILE.exists():
        settings.LONG_MEMORY_FILE.write_text("[]", encoding="utf-8")
        return

    try:
        records = json.loads(settings.LONG_MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        records = []

    for record in records:
        STORE.put(
            tuple(record["namespace"]),
            record["key"],
            record["value"],
        )


def save_memory_to_disk(
    namespace: tuple[str, str],
    key: str,
    value: dict,
) -> None:
    """Append one memory to JSON backup file."""

    if settings.LONG_MEMORY_FILE.exists():
        try:
            records = json.loads(settings.LONG_MEMORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            records = []
    else:
        records = []

    records.append(
        {
            "namespace": list(namespace),
            "key": key,
            "value": value,
        }
    )

    settings.LONG_MEMORY_FILE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def store_memory(user_id: str, memory_text: str, category: str) -> None:
    """Save memory with store.put()."""

    namespace = memory_namespace(user_id)
    key = f"memory_{uuid.uuid4().hex[:10]}"

    value = {
        "memory": memory_text,
        "category": category,
        "created_at": now(),
    }

    STORE.put(namespace, key, value)
    save_memory_to_disk(namespace, key, value)


def load_user_memories(user_id: str) -> str:
    """Retrieve all user memories using store.search()."""

    memories = STORE.search(
        memory_namespace(user_id),
        limit=100,
    )

    if not memories:
        return "No long-term memories stored yet."

    lines = []

    for item in memories:
        value = getattr(item, "value", {})
        if isinstance(value, dict):
            lines.append(
                f"- [{value.get('category', 'other')}] {value.get('memory', '')}"
            )

    return "\n".join(lines) if lines else "No long-term memories stored yet."


def is_memory_statement(text: str) -> bool:
    """Detect whether user is stating a memory/preference."""

    lowered = text.lower()

    triggers = [
        "i prefer",
        "my deadline",
        "my project",
        "i am learning",
        "i'm learning",
        "remember that",
        "from now on",
    ]

    return any(trigger in lowered for trigger in triggers)


def extract_and_save_memory(user_id: str, user_text: str) -> str:
    """Extract useful personal fact and save it."""

    if not is_memory_statement(user_text):
        return ""

    prompt = f"""
Extract one useful long-term memory from the user message.

User message:
{user_text}

Return ONLY JSON:
{{
  "has_memory": true,
  "memory": "short memory sentence",
  "category": "preference/deadline/project/learning_style/other"
}}

If no memory:
{{
  "has_memory": false,
  "memory": "",
  "category": ""
}}
"""

    response = call_llm(
        system_prompt="You return only valid JSON.",
        user_prompt=prompt,
    )

    parsed = extract_json(response)

    if not parsed.get("has_memory"):
        return ""

    memory_text = str(parsed.get("memory", "")).strip()
    category = str(parsed.get("category", "other")).strip() or "other"

    if memory_text:
        store_memory(user_id, memory_text, category)
        return memory_text

    return ""
