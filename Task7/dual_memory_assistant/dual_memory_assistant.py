from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict


# Load credentials from .env
load_dotenv()


DB_FILE = "assistant_memory.db"
MAX_ACTIVE_MESSAGES = 10


# InMemoryStore is our long-term memory store.
# Note: this memory is lost when the program closes.
store = InMemoryStore()


class AssistantState(TypedDict, total=False):
    user_input: str

    # Active short-term messages.
    # We keep only the last 10 messages here.
    messages: list[dict[str, str]]

    # Summary of older messages.
    summary: str

    # Long-term memories loaded from InMemoryStore.
    long_term_context: str

    # Latest assistant response.
    assistant_response: str

    # Memory extraction result.
    extracted_memory: str
    memory_saved: bool


def now() -> str:
    """Return current readable time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_llm() -> ChatGroq:
    """Create Groq LLM from .env."""

    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    return ChatGroq(
        model=model_name,
        temperature=0.3,
        max_retries=2,
    )


llm = get_llm()


def message_to_text(message: dict[str, str]) -> str:
    """Convert internal message dict to readable text."""

    role = message.get("role", "unknown")
    content = message.get("content", "")

    if role == "user":
        return f"User: {content}"

    if role == "assistant":
        return f"Assistant: {content}"

    return f"{role}: {content}"


def convert_to_langchain_messages(messages: list[dict[str, str]]):
    """Convert simple dict messages to LangChain messages."""

    converted = []

    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")

        if role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            converted.append(AIMessage(content=content))

    return converted


def extract_json(text: str) -> dict[str, Any]:
    """Safely parse JSON from LLM response."""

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

    return {
        "has_memory": False,
        "memory": "",
        "category": "",
    }


def get_user_id(config: RunnableConfig) -> str:
    """Read user_id from LangGraph config."""

    configurable = config.get("configurable", {})
    return configurable.get("user_id", "default_user")


def memory_namespace(user_id: str) -> tuple[str, str]:
    """Create namespace for user memories."""

    return (user_id, "long_term_memories")


def add_user_message_node(state: AssistantState) -> AssistantState:
    """
    Add the latest user input into short-term memory.
    """

    user_input = state.get("user_input", "").strip()
    messages = state.get("messages", [])

    if not user_input:
        return {}

    updated_messages = messages + [
        {
            "role": "user",
            "content": user_input,
        }
    ]

    return {
        "messages": updated_messages,
    }


def summarize_old_messages_node(state: AssistantState) -> AssistantState:
    """
    Keep only the last 10 messages active.
    Summarize older messages into a single running summary.
    """

    messages = state.get("messages", [])
    old_summary = state.get("summary", "")

    if len(messages) <= MAX_ACTIVE_MESSAGES:
        return {}

    older_messages = messages[:-MAX_ACTIVE_MESSAGES]
    recent_messages = messages[-MAX_ACTIVE_MESSAGES:]

    older_text = "\n".join(message_to_text(message) for message in older_messages)

    prompt = f"""
You are updating a running conversation summary.

Existing summary:
{old_summary}

Older messages to add:
{older_text}

Create an updated summary that preserves important facts, decisions,
user preferences, deadlines, tasks, and useful context.

Keep it concise.
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are a helpful summarization assistant."),
            HumanMessage(content=prompt),
        ]
    )

    updated_summary = str(response.content).strip()

    return {
        "summary": updated_summary,
        "messages": recent_messages,
    }


def extract_and_store_memory_node(
    state: AssistantState,
    config: RunnableConfig,
) -> AssistantState:
    """
    Detect personal facts in the latest user message.
    If a useful fact exists, save it in InMemoryStore using store.put().
    """

    user_input = state.get("user_input", "").strip()

    if not user_input:
        return {}

    user_id = get_user_id(config)
    namespace = memory_namespace(user_id)

    prompt = f"""
You are a memory extraction assistant.

Read the user message and decide if it contains a useful personal fact
that should be remembered for future sessions.

Examples of useful memories:
- "I prefer Python"
- "My deadline is Friday"
- "I am learning LangGraph"
- "Use simple examples for me"
- "My project is about RAG"

Do NOT save random temporary messages like:
- "hi"
- "thanks"
- "what is AI?"
- "tell me more"

User message:
{user_input}

Return ONLY valid JSON:

{{
  "has_memory": true,
  "memory": "short useful memory fact",
  "category": "preference/deadline/project/learning_style/other"
}}

If there is no useful memory:

{{
  "has_memory": false,
  "memory": "",
  "category": ""
}}
"""

    response = llm.invoke(
        [
            SystemMessage(content="You only return valid JSON."),
            HumanMessage(content=prompt),
        ]
    )

    parsed = extract_json(str(response.content))

    has_memory = bool(parsed.get("has_memory", False))
    memory_text = str(parsed.get("memory", "")).strip()
    category = str(parsed.get("category", "other")).strip() or "other"

    if not has_memory or not memory_text:
        return {
            "extracted_memory": "",
            "memory_saved": False,
        }

    memory_id = f"memory_{uuid.uuid4().hex[:8]}"

    store.put(
        namespace,
        memory_id,
        {
            "memory": memory_text,
            "category": category,
            "created_at": now(),
            "source": user_input,
        },
    )

    return {
        "extracted_memory": memory_text,
        "memory_saved": True,
    }


def load_long_term_memories_node(
    state: AssistantState,
    config: RunnableConfig,
) -> AssistantState:
    """
    Load all long-term memories for this user using store.search().
    These memories will be injected into the system prompt.
    """

    user_id = get_user_id(config)
    namespace = memory_namespace(user_id)

    memories = store.search(
        namespace,
        limit=100,
    )

    if not memories:
        return {
            "long_term_context": "No long-term memories stored yet.",
        }

    memory_lines = []

    for item in memories:
        value = getattr(item, "value", {})

        if isinstance(value, dict):
            memory = value.get("memory", "")
            category = value.get("category", "other")
            created_at = value.get("created_at", "")

            memory_lines.append(
                f"- [{category}] {memory} ({created_at})"
            )
        else:
            memory_lines.append(f"- {value}")

    return {
        "long_term_context": "\n".join(memory_lines),
    }


def assistant_node(state: AssistantState) -> AssistantState:
    """
    Generate the assistant response using:
    - long-term memories
    - short-term summary
    - last 10 active messages
    """

    messages = state.get("messages", [])
    summary = state.get("summary", "")
    long_term_context = state.get("long_term_context", "")

    system_prompt = f"""
You are a helpful personal assistant.

Use both memory types:

LONG-TERM MEMORIES:
{long_term_context}

SHORT-TERM SUMMARY OF OLDER CHAT:
{summary if summary else "No summary yet."}

ACTIVE RECENT CHAT:
The recent chat messages are provided after this system message.

Rules:
- Be helpful and natural.
- Use long-term memories only when relevant.
- Do not mention memory unless the user asks.
- If user shares a preference, deadline, project detail, or personal fact,
  naturally acknowledge it.
"""

    lc_messages = [SystemMessage(content=system_prompt)]
    lc_messages.extend(convert_to_langchain_messages(messages))

    response = llm.invoke(lc_messages)
    assistant_response = str(response.content).strip()

    updated_messages = messages + [
        {
            "role": "assistant",
            "content": assistant_response,
        }
    ]

    return {
        "assistant_response": assistant_response,
        "messages": updated_messages,
    }


def build_graph(checkpointer: SqliteSaver):
    """Build and compile the dual-memory LangGraph assistant."""

    builder = StateGraph(AssistantState)

    builder.add_node("add_user_message", add_user_message_node)
    builder.add_node("summarize_before_reply", summarize_old_messages_node)
    builder.add_node("extract_and_store_memory", extract_and_store_memory_node)
    builder.add_node("load_long_term_memories", load_long_term_memories_node)
    builder.add_node("assistant", assistant_node)
    builder.add_node("summarize_after_reply", summarize_old_messages_node)

    builder.add_edge(START, "add_user_message")

    # First manage the active short-term memory.
    builder.add_edge("add_user_message", "summarize_before_reply")

    # Then extract any long-term fact from the latest user message.
    builder.add_edge("summarize_before_reply", "extract_and_store_memory")

    # Then load all long-term memories and inject them into the prompt.
    builder.add_edge("extract_and_store_memory", "load_long_term_memories")

    # Generate assistant response.
    builder.add_edge("load_long_term_memories", "assistant")

    # After assistant response, trim again so active state stays at last 10 messages.
    builder.add_edge("assistant", "summarize_after_reply")

    builder.add_edge("summarize_after_reply", END)

    graph = builder.compile(checkpointer=checkpointer)

    return graph


def print_messages(messages: list[dict[str, str]], summary: str) -> None:
    """Print current short-term memory."""

    if summary:
        print("\nShort-term summary of older chat:")
        print("-" * 70)
        print(summary)
        print("-" * 70)

    if not messages:
        print("\nNo active short-term messages yet.")
        return

    print("\nActive short-term messages:")
    print("-" * 70)

    for message in messages:
        print(message_to_text(message))

    print("-" * 70)


def print_memories(user_id: str) -> None:
    """Print all long-term memories for the current user."""

    namespace = memory_namespace(user_id)

    memories = store.search(
        namespace,
        limit=100,
    )

    if not memories:
        print("\nNo long-term memories stored yet.")
        return

    print("\nLong-term memories:")
    print("-" * 70)

    for item in memories:
        key = getattr(item, "key", "")
        value = getattr(item, "value", {})

        if isinstance(value, dict):
            print(f"ID: {key}")
            print(f"Category: {value.get('category', 'other')}")
            print(f"Memory: {value.get('memory', '')}")
            print(f"Created At: {value.get('created_at', '')}")
            print()
        else:
            print(f"{key}: {value}")

    print("-" * 70)


def list_thread_ids() -> list[str]:
    """Optional helper: list saved thread IDs from SQLite."""

    db_path = Path(DB_FILE)

    if not db_path.exists():
        return []

    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
        )

        rows = cursor.fetchall()
        conn.close()

        return [row[0] for row in rows]

    except sqlite3.Error:
        return []


def print_threads() -> None:
    """Print saved short-term thread IDs."""

    thread_ids = list_thread_ids()

    if not thread_ids:
        print("\nNo saved threads found yet.")
        return

    print("\nSaved thread IDs:")
    print("-" * 70)

    for thread_id in thread_ids:
        print(thread_id)

    print("-" * 70)


def get_current_state(graph, config) -> AssistantState:
    """Get latest saved graph state for this thread."""

    try:
        snapshot = graph.get_state(config)
        return snapshot.values
    except Exception:
        return {}


def print_startup_memory(graph, config, user_id: str) -> None:
    """Print short-term and long-term memory when session starts."""

    print("\nLoading session memory...")

    state = get_current_state(graph, config)

    messages = state.get("messages", [])
    summary = state.get("summary", "")

    print_messages(messages, summary)
    print_memories(user_id)


def main() -> None:
    print("=" * 70)
    print("Dual-Memory Personal Assistant")
    print("=" * 70)

    print("\nShort-term memory uses thread_id.")
    print("Long-term memory uses user_id.")

    user_id = input("\nEnter user_id, for example user1: ").strip()
    if not user_id:
        print("user_id cannot be empty.")
        return

    thread_id = input("Enter thread_id, for example chat1: ").strip()
    if not thread_id:
        print("thread_id cannot be empty.")
        return

    config = {
        "configurable": {
            "user_id": user_id,
            "thread_id": thread_id,
        }
    }

    with SqliteSaver.from_conn_string(DB_FILE) as checkpointer:
        graph = build_graph(checkpointer)

        print(f"\nCurrent user_id: {user_id}")
        print(f"Current thread_id: {thread_id}")

        # On session start, retrieve and print stored memories.
        print_startup_memory(graph, config, user_id)

        print("\nCommands:")
        print("/history   - show short-term memory")
        print("/memories  - show long-term memories")
        print("/threads   - show saved SQLite thread IDs")
        print("/exit      - quit")

        while True:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/exit":
                print("Goodbye!")
                break

            if user_input.lower() == "/history":
                state = get_current_state(graph, config)
                print_messages(
                    state.get("messages", []),
                    state.get("summary", ""),
                )
                continue

            if user_input.lower() == "/memories":
                print_memories(user_id)
                continue

            if user_input.lower() == "/threads":
                print_threads()
                continue

            result = graph.invoke(
                {
                    "user_input": user_input,
                },
                config=config,
            )

            assistant_response = result.get("assistant_response", "")

            if assistant_response:
                print(f"\nAssistant: {assistant_response}")
            else:
                print("\nAssistant: I could not generate a response.")


if __name__ == "__main__":
    main()