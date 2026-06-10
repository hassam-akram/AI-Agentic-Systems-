from __future__ import annotations

import asyncio
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


# Load GROQ_API_KEY and GROQ_MODEL from .env
load_dotenv()


DB_FILE = "chat_history.db"
DOCS_DIR = Path("docs")


class RAGState(TypedDict, total=False):
    # This keeps full chat history.
    messages: Annotated[list[BaseMessage], add_messages]

    # Retrieved text from local documents.
    context: str

    # Source file names used in retrieval.
    sources: list[str]


def get_llm() -> ChatGroq:
    """Create Groq chat model."""

    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    return ChatGroq(
        model=model,
        temperature=0.4,
        max_retries=2,
    )


llm = get_llm()


def clean_text(text: str) -> str:
    """Make text easier to search."""

    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 800) -> list[str]:
    """Split text into small chunks."""

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))

    return chunks


def load_document_chunks() -> list[dict]:
    """
    Load all .txt documents from docs folder.
    This is a simple local RAG retriever.
    """

    DOCS_DIR.mkdir(exist_ok=True)

    chunks = []

    for file_path in DOCS_DIR.glob("*.txt"):
        text = clean_text(file_path.read_text(encoding="utf-8"))

        for index, chunk in enumerate(chunk_text(text)):
            chunks.append(
                {
                    "source": file_path.name,
                    "chunk_id": index,
                    "text": chunk,
                }
            )

    return chunks


def score_chunk(query: str, chunk: str) -> int:
    """
    Simple keyword scoring.
    This keeps the project easy for learning.
    """

    query_words = set(re.findall(r"\w+", query.lower()))
    chunk_words = set(re.findall(r"\w+", chunk.lower()))

    return len(query_words.intersection(chunk_words))


def retrieve_node(state: RAGState) -> RAGState:
    """
    Retrieve useful document chunks based on the latest user message.
    """

    messages = state.get("messages", [])
    latest_user_message = ""

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            latest_user_message = message.content
            break

    all_chunks = load_document_chunks()

    if not all_chunks:
        return {
            "context": "No documents found. Add .txt files inside the docs folder.",
            "sources": [],
        }

    scored_chunks = []

    for item in all_chunks:
        score = score_chunk(latest_user_message, item["text"])
        scored_chunks.append((score, item))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    # Pick top 3 chunks.
    top_chunks = [item for score, item in scored_chunks[:3] if score > 0]

    # If no keyword match, still use first chunk as fallback.
    if not top_chunks:
        top_chunks = [all_chunks[0]]

    context_parts = []
    sources = []

    for item in top_chunks:
        sources.append(item["source"])
        context_parts.append(
            f"Source: {item['source']}\nContent: {item['text']}"
        )

    return {
        "context": "\n\n".join(context_parts),
        "sources": sorted(set(sources)),
    }


async def generate_node(state: RAGState) -> RAGState:
    """
    Generate answer using full chat history and retrieved context.
    This is async because we want token-level streaming.
    """

    context = state.get("context", "")
    messages = state.get("messages", [])

    system_message = SystemMessage(
        content=f"""
You are a helpful RAG chatbot.

Use the retrieved context when it is relevant.
Also use the full conversation history.

If the answer is not available in the context, say that clearly.

Retrieved context:
{context}
""".strip()
    )

    response = await llm.ainvoke([system_message] + messages)

    return {
        "messages": [response]
    }


def build_graph(checkpointer):
    """Build LangGraph with retrieval and generation nodes."""

    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile(checkpointer=checkpointer)


def get_message_role(message: BaseMessage) -> str:
    """Convert message object to simple role name."""

    if isinstance(message, HumanMessage):
        return "User"

    if isinstance(message, AIMessage):
        return "Bot"

    if isinstance(message, SystemMessage):
        return "System"

    return "Message"


def print_history(messages: list[BaseMessage]) -> None:
    """Print saved messages for current thread."""

    if not messages:
        print("\nNo previous history found for this thread.")
        return

    print("\nConversation history:")
    print("-" * 70)

    for message in messages:
        print(f"{get_message_role(message)}: {message.content}")

    print("-" * 70)


async def get_current_messages(graph, config) -> list[BaseMessage]:
    """
    Read latest saved messages from LangGraph checkpoint.
    This must be async because we are using AsyncSqliteSaver.
    """

    try:
        snapshot = await graph.aget_state(config)
        return snapshot.values.get("messages", [])
    except Exception:
        return []


def list_thread_ids() -> list[str]:
    """Read saved thread IDs from SQLite database."""

    db_path = Path(DB_FILE)

    if not db_path.exists():
        return []

    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        cursor.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id")

        rows = cursor.fetchall()
        conn.close()

        return [row[0] for row in rows]

    except sqlite3.Error:
        return []


def print_threads() -> None:
    """Print all saved thread IDs."""

    thread_ids = list_thread_ids()

    if not thread_ids:
        print("\nNo saved threads found yet.")
        return

    print("\nSaved thread IDs:")
    print("-" * 70)

    for thread_id in thread_ids:
        print(thread_id)

    print("-" * 70)


def make_session_log_file(thread_id: str) -> Path:
    """Create timestamped session log file."""

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    safe_thread_id = re.sub(r"[^a-zA-Z0-9_-]", "_", thread_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return logs_dir / f"rag_session_{safe_thread_id}_{timestamp}.txt"


def append_to_log(
    log_file: Path,
    user_message: str,
    final_response: str,
    sources: list[str],
) -> None:
    """
    Save only the complete final response.
    We do not save token-by-token chunks.
    """

    log_text = f"""
[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]

USER:
{user_message}

SOURCES:
{", ".join(sources) if sources else "No sources"}

ASSISTANT:
{final_response}

{"=" * 80}

"""

    with log_file.open("a", encoding="utf-8") as file:
        file.write(log_text)


async def run_one_turn(graph, config, user_message: str, log_file: Path) -> None:
    """
    Run one graph turn with streaming.

    Token streaming:
    - We use astream_events()
    - We listen for on_chat_model_stream
    - We print each token immediately

    Node progress:
    - We print progress when retrieve/generate nodes start.
    """

    input_state = {
        "messages": [HumanMessage(content=user_message)]
    }

    final_response = ""
    latest_sources: list[str] = []
    printed_nodes = set()
    bot_started = False

    try:
        async for event in graph.astream_events(
            input_state,
            config=config,
            version="v2",
        ):
            event_type = event.get("event", "")
            event_name = event.get("name", "")
            metadata = event.get("metadata", {}) or {}

            # LangGraph usually puts the node name here.
            node_name = metadata.get("langgraph_node") or event_name

            # Node-level progress for retrieve node.
            if event_type == "on_chain_start" and node_name == "retrieve":
                if "retrieve" not in printed_nodes:
                    print("\n[Retrieving...]")
                    printed_nodes.add("retrieve")

            # Node-level progress for generate node.
            if event_type == "on_chain_start" and node_name == "generate":
                if "generate" not in printed_nodes:
                    print("[Generating...]")
                    print("Bot: ", end="", flush=True)
                    bot_started = True
                    printed_nodes.add("generate")

            # Capture sources from retrieve node output.
            if event_type == "on_chain_end" and node_name == "retrieve":
                data = event.get("data", {}) or {}
                output = data.get("output", {}) or {}

                if isinstance(output, dict):
                    latest_sources = output.get("sources", []) or []

            # Token-level streaming from the LLM.
            if event_type == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")

                if chunk is None:
                    continue

                token = getattr(chunk, "content", "")

                if not token:
                    continue

                if not bot_started:
                    print("[Generating...]")
                    print("Bot: ", end="", flush=True)
                    bot_started = True

                # Print character by character.
                for character in token:
                    print(character, end="", flush=True)

                # Save complete response for log.
                final_response += token

        print()

        append_to_log(
            log_file=log_file,
            user_message=user_message,
            final_response=final_response,
            sources=latest_sources,
        )

    except KeyboardInterrupt:
        print("\n\nStreaming stopped by user.")

    except Exception as error:
        print("\n\nStreaming error:")
        print(error)


async def main() -> None:
    print("=" * 70)
    print("Live Streaming RAG Terminal")
    print("=" * 70)

    print("\nReturning user: enter your old thread_id.")
    print("New user: enter any new thread_id, for example user-1.")

    thread_id = input("\nEnter thread_id: ").strip()

    if not thread_id:
        print("thread_id cannot be empty.")
        return

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    log_file = make_session_log_file(thread_id)

    # Important:
    # We use AsyncSqliteSaver because graph.astream_events() is async.
    async with AsyncSqliteSaver.from_conn_string(DB_FILE) as checkpointer:
        # Create SQLite tables if needed.
        await checkpointer.setup()

        graph = build_graph(checkpointer)

        print(f"\nCurrent thread_id: {thread_id}")
        print(f"Session log file: {log_file}")

        old_messages = await get_current_messages(graph, config)
        print_history(old_messages)

        print("\nCommands:")
        print("/history  - show current thread history")
        print("/threads  - show saved thread IDs")
        print("/exit     - quit")
        print("\nAdd .txt files inside the docs folder for RAG context.")

        while True:
            try:
                user_input = input("\nYou: ").strip()
            except EOFError:
                print("\nInput closed. Goodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() == "/exit":
                print("Goodbye!")
                break

            if user_input.lower() == "/history":
                messages = await get_current_messages(graph, config)
                print_history(messages)
                continue

            if user_input.lower() == "/threads":
                print_threads()
                continue

            await run_one_turn(
                graph=graph,
                config=config,
                user_message=user_input,
                log_file=log_file,
            )


if __name__ == "__main__":
    asyncio.run(main())