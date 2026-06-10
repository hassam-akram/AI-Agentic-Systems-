from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


# Load credentials from .env
load_dotenv()


DB_FILE = "chat_history.db"


# This is the graph state.
# messages will keep full conversation history.
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def get_llm() -> ChatGroq:
    """Create Groq LLM from .env values."""

    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    return ChatGroq(
        model=model,
        temperature=0.7,
        max_retries=2,
    )


llm = get_llm()


def chatbot_node(state: ChatState) -> ChatState:
    """
    This node receives full conversation history.
    Then it sends full history to the LLM.
    """

    system_message = SystemMessage(
        content=(
            "You are a helpful, friendly chatbot. "
            "Use the full conversation history to answer naturally."
        )
    )

    messages = state["messages"]

    response = llm.invoke([system_message] + messages)

    return {
        "messages": [response]
    }


def build_graph(checkpointer: SqliteSaver):
    """Build and compile LangGraph with SQLite persistence."""

    builder = StateGraph(ChatState)

    builder.add_node("chatbot", chatbot_node)

    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)

    # Compile with SqliteSaver so state is saved in chat_history.db
    graph = builder.compile(checkpointer=checkpointer)

    return graph


def message_role(message: BaseMessage) -> str:
    """Convert message class to simple role name."""

    if isinstance(message, HumanMessage):
        return "User"

    if isinstance(message, AIMessage):
        return "Bot"

    if isinstance(message, SystemMessage):
        return "System"

    return "Message"


def print_messages(messages: list[BaseMessage]) -> None:
    """Print conversation messages nicely."""

    if not messages:
        print("\nNo previous messages found for this thread.")
        return

    print("\nConversation history:")
    print("-" * 60)

    for message in messages:
        role = message_role(message)
        print(f"{role}: {message.content}")

    print("-" * 60)


def get_current_messages(graph, config) -> list[BaseMessage]:
    """
    Get latest saved messages for current thread_id.
    If thread is new, return empty list.
    """

    try:
        snapshot = graph.get_state(config)
        return snapshot.values.get("messages", [])
    except Exception:
        return []


def list_thread_ids() -> list[str]:
    """
    Read all stored thread IDs from SQLite database.
    LangGraph stores checkpoints in the checkpoints table.
    """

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


def print_thread_ids() -> None:
    """Print all saved thread IDs."""

    thread_ids = list_thread_ids()

    if not thread_ids:
        print("\nNo saved threads found yet.")
        return

    print("\nSaved thread IDs:")
    print("-" * 60)

    for thread_id in thread_ids:
        print(thread_id)

    print("-" * 60)


def main() -> None:
    print("=" * 60)
    print("Persistent Multi-Turn Chatbot")
    print("=" * 60)

    print("\nIf you are a returning user, enter your old thread_id.")
    print("If you are a new user, enter any new ID, for example: user-1")

    thread_id = input("\nEnter thread_id: ").strip()

    if not thread_id:
        print("thread_id cannot be empty.")
        return

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Open SQLite checkpointer.
    # This will save graph state inside chat_history.db.
    with SqliteSaver.from_conn_string(DB_FILE) as checkpointer:
        graph = build_graph(checkpointer)

        print(f"\nCurrent thread_id: {thread_id}")

        # Print old history when session starts
        old_messages = get_current_messages(graph, config)
        print_messages(old_messages)

        print("\nCommands:")
        print("/history  - show current thread conversation")
        print("/threads  - show all saved thread IDs")
        print("/exit     - quit chatbot")

        while True:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/exit":
                print("Goodbye!")
                break

            if user_input.lower() == "/history":
                messages = get_current_messages(graph, config)
                print_messages(messages)
                continue

            if user_input.lower() == "/threads":
                print_thread_ids()
                continue

            # Send new user message.
            # Because we use same thread_id, LangGraph loads old state,
            # appends this message, calls the LLM, and saves new state again.
            result = graph.invoke(
                {
                    "messages": [HumanMessage(content=user_input)]
                },
                config=config,
            )

            bot_reply = result["messages"][-1].content

            print(f"\nBot: {bot_reply}")


if __name__ == "__main__":
    main()