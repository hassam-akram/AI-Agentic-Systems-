from __future__ import annotations

import operator
from typing import Annotated, Any

from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared graph state for the multi-agent system."""

    # Current user/session
    user_id: str
    thread_id: str
    question: str

    # Short-term memory
    messages: list[dict[str, str]]
    summary: str

    # Long-term memory
    long_term_context: str

    # Input safety
    input_checked: bool
    input_safe: bool
    input_reason: str
    memory_only: bool
    blocked: bool

    # Retrieval
    retrieval_done: bool
    vector_results: list[dict[str, Any]]
    keyword_results: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    sources: list[str]

    # Analysis
    analysis_done: bool
    analysis_output: str

    # Writing
    writer_done: bool
    draft_answer: str
    final_answer: str

    # Output safety
    output_checked: bool
    output_decision: str
    output_reason: str
    rewrite_count: int

    # Human approval
    needs_approval: bool
    high_stakes_action: str
    approval_status: str
    approval_edit: str
    execution_result: str

    # Delegation trace
    trace: Annotated[list[str], operator.add]
