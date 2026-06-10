from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Command

from app.core.config import settings
from app.core.llm import call_llm, stream_llm_to_buffer
from app.core.utils import now
from app.graph import runtime
from app.graph.state import AgentState
from app.mcp_tools.client import call_mcp_text_stats
from app.memory.long_term import (
    extract_and_save_memory,
    is_memory_statement,
    load_user_memories,
)
from app.memory.short_term import trim_and_summarize_messages
from app.rag.retrieval import (
    format_chunks,
    get_sources,
    keyword_search,
    merge_retrieval_results,
    vector_search,
)
from app.safety.guardrails import (
    check_grounding,
    detect_high_stakes_action,
    detect_prompt_injection,
    quick_topic_check,
)


def supervisor_agent(state: AgentState) -> Command:
    """Central Supervisor Agent that routes to worker agents."""

    if not state.get("input_checked", False):
        return Command(
            goto="safety_agent",
            update={
                "trace": [f"[{now()}] Supervisor routed to Safety Agent for input check."]
            },
        )

    if state.get("blocked", False) or state.get("memory_only", False):
        return Command(
            goto="finalize",
            update={
                "trace": [f"[{now()}] Supervisor ended early after safety or memory decision."]
            },
        )

    if not state.get("retrieval_done", False):
        return Command(
            goto="retriever_agent",
            update={"trace": [f"[{now()}] Supervisor routed to Retriever Agent."]},
        )

    if not state.get("analysis_done", False):
        return Command(
            goto="analyst_agent",
            update={"trace": [f"[{now()}] Supervisor routed to Analyst Agent."]},
        )

    if not state.get("writer_done", False):
        return Command(
            goto="writer_agent",
            update={"trace": [f"[{now()}] Supervisor routed to Writer Agent."]},
        )

    if not state.get("output_checked", False):
        return Command(
            goto="safety_agent",
            update={"trace": [f"[{now()}] Supervisor routed to Safety Agent for output check."]},
        )

    # Iterative workflow: rewrite once if output was flagged.
    if state.get("output_decision") == "flag" and state.get("rewrite_count", 0) < settings.MAX_REWRITES:
        return Command(
            goto="writer_agent",
            update={
                "writer_done": False,
                "output_checked": False,
                "rewrite_count": state.get("rewrite_count", 0) + 1,
                "trace": [f"[{now()}] Supervisor requested one rewrite after output flag."],
            },
        )

    # Human-in-the-loop workflow.
    if state.get("needs_approval", False) and not state.get("approval_status"):
        return Command(
            goto="high_stakes_executor",
            update={"trace": [f"[{now()}] Supervisor routed to high-stakes executor."]},
        )

    return Command(
        goto="finalize",
        update={"trace": [f"[{now()}] Supervisor finalized workflow."]},
    )


def safety_agent(state: AgentState) -> Command:
    """Safety Agent checks input first, then output later."""

    question = state.get("question", "")
    user_id = state.get("user_id", "default_user")

    # Input safety check.
    if not state.get("input_checked", False):
        messages = state.get("messages", [])
        messages.append({"role": "user", "content": question})

        injection_found, injection_reason = detect_prompt_injection(question)

        if injection_found:
            final_answer = (
                "Sorry, I cannot help with requests that try to override system instructions "
                "or reveal hidden/private information."
            )

            return Command(
                goto="supervisor",
                update={
                    "messages": messages,
                    "input_checked": True,
                    "input_safe": False,
                    "input_reason": injection_reason,
                    "blocked": True,
                    "final_answer": final_answer,
                    "trace": [f"[{now()}] Safety blocked input: {injection_reason}"],
                },
            )

        saved_memory = extract_and_save_memory(user_id, question)

        if saved_memory and is_memory_statement(question):
            final_answer = f"Got it. I will remember: {saved_memory}"

            return Command(
                goto="supervisor",
                update={
                    "messages": messages,
                    "long_term_context": load_user_memories(user_id),
                    "input_checked": True,
                    "input_safe": True,
                    "input_reason": "Memory statement accepted.",
                    "memory_only": True,
                    "blocked": False,
                    "final_answer": final_answer,
                    "trace": [f"[{now()}] Saved long-term memory: {saved_memory}"],
                },
            )

        topic_ok, topic_reason = quick_topic_check(question)

        if not topic_ok:
            final_answer = "Sorry, I can only answer questions related to the loaded documents."

            return Command(
                goto="supervisor",
                update={
                    "messages": messages,
                    "input_checked": True,
                    "input_safe": False,
                    "input_reason": topic_reason,
                    "blocked": True,
                    "final_answer": final_answer,
                    "trace": [f"[{now()}] Safety blocked off-topic question: {topic_reason}"],
                },
            )

        return Command(
            goto="supervisor",
            update={
                "messages": messages,
                "long_term_context": load_user_memories(user_id),
                "input_checked": True,
                "input_safe": True,
                "input_reason": topic_reason,
                "blocked": False,
                "trace": [f"[{now()}] Safety passed input: {topic_reason}"],
            },
        )

    # Output safety check.
    draft = state.get("draft_answer", "")
    chunks = state.get("retrieved_chunks", [])

    decision, reason = check_grounding(draft, chunks)

    if decision == "flag":
        final_answer = (
            "⚠️ Warning: This answer may not be fully grounded in the retrieved chunks.\n\n"
            + draft
        )
    else:
        final_answer = draft

    return Command(
        goto="supervisor",
        update={
            "output_checked": True,
            "output_decision": decision,
            "output_reason": reason,
            "final_answer": final_answer,
            "trace": [f"[{now()}] Output safety decision: {decision}. {reason}"],
        },
    )


def retriever_agent(state: AgentState) -> dict:
    """Start parallel retrieval workflow."""

    return {
        "trace": [f"[{now()}] Retriever Agent started parallel retrieval."]
    }


def vector_retriever(state: AgentState) -> dict:
    """Parallel branch 1: vector retrieval."""

    return {
        "vector_results": vector_search(state.get("question", "")),
        "trace": [f"[{now()}] Vector retriever completed."],
    }


def keyword_retriever(state: AgentState) -> dict:
    """Parallel branch 2: keyword retrieval."""

    return {
        "keyword_results": keyword_search(state.get("question", "")),
        "trace": [f"[{now()}] Keyword retriever completed."],
    }


def retrieval_merge(state: AgentState) -> Command:
    """Merge parallel retrieval outputs."""

    merged = merge_retrieval_results(
        state.get("vector_results", []),
        state.get("keyword_results", []),
    )

    return Command(
        goto="supervisor",
        update={
            "retrieved_chunks": merged,
            "sources": get_sources(merged),
            "retrieval_done": True,
            "trace": [f"[{now()}] Retriever merged {len(merged)} chunks."],
        },
    )


def analyst_agent(state: AgentState) -> Command:
    """Analyst Agent structures retrieved chunks and calls MCP text_stats."""

    chunks = state.get("retrieved_chunks", [])
    chunk_text = "\n\n".join(chunk.get("text", "") for chunk in chunks)

    mcp_stats = call_mcp_text_stats(chunk_text, runtime.MCP_TOOLS_BY_NAME)

    prompt = f"""
You are the Analyst Agent.

Question:
{state.get("question", "")}

Retrieved chunks:
{format_chunks(chunks)}

MCP text statistics:
{mcp_stats}

Create a concise structured analysis.
Do not invent facts.
"""

    analysis = call_llm(
        system_prompt="You are a careful document analyst.",
        user_prompt=prompt,
    )

    return Command(
        goto="supervisor",
        update={
            "analysis_done": True,
            "analysis_output": analysis,
            "trace": [
                f"""
[{now()}] Analyst Agent completed.

MCP Stats:
{mcp_stats}

Analysis:
{analysis}
""".strip()
            ],
        },
    )


def writer_agent(state: AgentState) -> Command:
    """Writer Agent creates grounded answer."""

    rewrite_instruction = ""

    if state.get("rewrite_count", 0) > 0:
        rewrite_instruction = "This is a rewrite. Be stricter and only use retrieved chunks."

    prompt = f"""
You are the Writer Agent.

{rewrite_instruction}

Question:
{state.get("question", "")}

Long-term user memories:
{state.get("long_term_context", "")}

Short-term summary:
{state.get("summary", "")}

Retrieved chunks:
{format_chunks(state.get("retrieved_chunks", []))}

Analyst output:
{state.get("analysis_output", "")}

Write a clear answer.
Rules:
- Use only retrieved chunks.
- Cite source file names naturally.
- If the answer is not in chunks, say you could not find it.
"""

    draft = stream_llm_to_buffer(
        system_prompt="You write grounded answers from retrieved context.",
        user_prompt=prompt,
    )

    needs_approval, approval_reason = detect_high_stakes_action(state.get("question", ""))

    return Command(
        goto="supervisor",
        update={
            "writer_done": True,
            "draft_answer": draft,
            "needs_approval": needs_approval,
            "high_stakes_action": approval_reason,
            "trace": [f"[{now()}] Writer Agent created draft answer."],
        },
    )


def high_stakes_executor(state: AgentState) -> Command:
    """Run only after human approval. This demo only saves approved text."""

    status = state.get("approval_status", "").lower()
    final_answer = state.get("final_answer", "")

    if status == "reject":
        execution_result = "Human rejected the high-stakes action. Nothing was executed."

    elif status == "edit":
        edited = state.get("approval_edit", "").strip()

        if edited:
            final_answer = edited

        file_path = settings.APPROVED_ACTIONS_DIR / f"approved_action_{now().replace(':', '-').replace(' ', '_')}.txt"
        file_path.write_text(final_answer, encoding="utf-8")
        execution_result = f"Human edited and approved. Saved to {file_path}"

    elif status == "yes":
        file_path = settings.APPROVED_ACTIONS_DIR / f"approved_action_{now().replace(':', '-').replace(' ', '_')}.txt"
        file_path.write_text(final_answer, encoding="utf-8")
        execution_result = f"Human approved. Saved to {file_path}"

    else:
        execution_result = "No valid approval decision found. Nothing was executed."

    return Command(
        goto="finalize",
        update={
            "final_answer": final_answer,
            "execution_result": execution_result,
            "trace": [f"[{now()}] High-stakes executor result: {execution_result}"],
        },
    )


def finalize(state: AgentState) -> dict:
    """Save final answer into short-term memory and trim old messages."""

    messages = state.get("messages", [])
    final_answer = state.get("final_answer", "")

    if final_answer:
        messages.append({"role": "assistant", "content": final_answer})

    recent, summary = trim_and_summarize_messages(
        messages,
        state.get("summary", ""),
    )

    return {
        "messages": recent,
        "summary": summary,
        "trace": [f"[{now()}] Finalize saved answer and updated short-term memory."],
    }
