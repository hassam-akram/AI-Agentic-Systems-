from __future__ import annotations

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    analyst_agent,
    finalize,
    high_stakes_executor,
    keyword_retriever,
    retrieval_merge,
    retriever_agent,
    safety_agent,
    supervisor_agent,
    vector_retriever,
    writer_agent,
)
from app.graph.state import AgentState


def build_graph(checkpointer: SqliteSaver):
    """Build the full supervisor-pattern multi-agent LangGraph."""

    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("safety_agent", safety_agent)

    builder.add_node("retriever_agent", retriever_agent)
    builder.add_node("vector_retriever", vector_retriever)
    builder.add_node("keyword_retriever", keyword_retriever)
    builder.add_node("retrieval_merge", retrieval_merge)

    builder.add_node("analyst_agent", analyst_agent)
    builder.add_node("writer_agent", writer_agent)
    builder.add_node("high_stakes_executor", high_stakes_executor)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "supervisor")

    # Parallel workflow:
    # Retriever Agent fans out into vector and keyword retrieval.
    builder.add_edge("retriever_agent", "vector_retriever")
    builder.add_edge("retriever_agent", "keyword_retriever")

    # Fan-in merge step.
    builder.add_edge("vector_retriever", "retrieval_merge")
    builder.add_edge("keyword_retriever", "retrieval_merge")

    builder.add_edge("finalize", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["high_stakes_executor"],
    )
