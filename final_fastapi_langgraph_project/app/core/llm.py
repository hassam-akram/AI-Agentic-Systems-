from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.core.config import settings


def get_llm() -> ChatGroq:
    """Create the Groq chat model."""

    return ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=0.2,
        max_retries=2,
    )


LLM = get_llm()


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call the LLM and return plain text."""

    response = LLM.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    return str(response.content).strip()


def stream_llm_to_buffer(system_prompt: str, user_prompt: str) -> str:
    """
    Stream LLM tokens into a local buffer.

    We do not immediately show tokens to the UI because the Safety Agent
    must check the answer before it is displayed.
    The UI performs a typewriter effect after safety passes.
    """

    parts: list[str] = []

    for chunk in LLM.stream(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    ):
        token = getattr(chunk, "content", "")
        if token:
            parts.append(token)

    return "".join(parts).strip()


def extract_json(text: str) -> dict:
    """Safely extract JSON from model output."""

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {}
