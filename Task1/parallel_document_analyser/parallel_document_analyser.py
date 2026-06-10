from __future__ import annotations

import argparse
import json
import operator
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


# Load credentials from .env
load_dotenv()


# This is the shared state of the graph.
# Every node can read from this state and return updates.
class DocumentState(TypedDict, total=False):
    file_path: str
    raw_text: str
    prepared_text: str

    summary: str
    key_topics: str
    sentiment: str

    final_report: str

    # operator.add means every node can append trace logs safely.
    trace: Annotated[list[str], operator.add]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def trace_line(node_name: str, message: str) -> list[str]:
    return [f"{now()} | {node_name} | {message}"]


def get_llm() -> ChatGroq:
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    return ChatGroq(
        model=model,
        temperature=0,
        max_retries=2,
    )


llm = get_llm()


def ask_llm(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )

    return response.content


# Node 1: Load and prepare text
def load_and_prepare_text(state: DocumentState) -> DocumentState:
    file_path = Path(state["file_path"])

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".txt":
        raise ValueError("Only .txt files are allowed.")

    raw_text = file_path.read_text(encoding="utf-8")

    # Simple cleaning
    prepared_text = re.sub(r"\s+", " ", raw_text).strip()

    if not prepared_text:
        raise ValueError("The document is empty.")

    # Keep text size controlled
    max_chars = int(os.getenv("MAX_CHARS", "12000"))

    if len(prepared_text) > max_chars:
        prepared_text = prepared_text[:max_chars]
        prepared_text += "\n\n[Note: Text was shortened because it was too long.]"

    return {
        "raw_text": raw_text,
        "prepared_text": prepared_text,
        "trace": trace_line(
            "load_and_prepare_text",
            f"Loaded and prepared document. Characters used: {len(prepared_text)}",
        ),
    }


# Parallel Node 1: Summary
def generate_summary(state: DocumentState) -> DocumentState:
    text = state["prepared_text"]

    summary = ask_llm(
        system_prompt="You are a helpful assistant. Write clear and simple English.",
        user_prompt=f"""
Summarize the following document in 5 to 7 bullet points.

Document:
{text}
""",
    )

    return {
        "summary": summary,
        "trace": trace_line("generate_summary", "Summary generated."),
    }


# Parallel Node 2: Key topics
def extract_key_topics(state: DocumentState) -> DocumentState:
    text = state["prepared_text"]

    key_topics = ask_llm(
        system_prompt="You extract important topics from documents.",
        user_prompt=f"""
Extract the key topics from this document.

Return:
- Main topics
- Important keywords
- One-line explanation for each topic

Document:
{text}
""",
    )

    return {
        "key_topics": key_topics,
        "trace": trace_line("extract_key_topics", "Key topics extracted."),
    }


# Parallel Node 3: Sentiment analysis
def analyse_sentiment(state: DocumentState) -> DocumentState:
    text = state["prepared_text"]

    sentiment = ask_llm(
        system_prompt="You analyze sentiment in a simple and practical way.",
        user_prompt=f"""
Analyze the sentiment of this document.

Return:
- Overall sentiment: Positive, Negative, Neutral, or Mixed
- Confidence: Low, Medium, or High
- Short reason
- Any emotional tone you notice

Document:
{text}
""",
    )

    return {
        "sentiment": sentiment,
        "trace": trace_line("analyse_sentiment", "Sentiment analysis completed."),
    }


# Final Node: Merge all outputs
def merge_report(state: DocumentState) -> DocumentState:
    report = f"""

PARALLEL DOCUMENT ANALYSIS REPORT


Generated At:
{now()}

Input File:
{state["file_path"]}

1. SUMMARY
{state["summary"]}


2. KEY TOPICS
{state["key_topics"]}


3. SENTIMENT ANALYSIS

{state["sentiment"]}


4. GRAPH EXECUTION TRACE

{chr(10).join(state.get("trace", []))}
{now()} | merge_report | Final report merged and printed.

END OF REPORT

""".strip()

    print(report)

    return {
        "final_report": report,
        "trace": trace_line("merge_report", "Final report merged and printed."),
    }


def build_graph():
    builder = StateGraph(DocumentState)

    # Add nodes
    builder.add_node("load_and_prepare_text", load_and_prepare_text)
    builder.add_node("generate_summary", generate_summary)
    builder.add_node("extract_key_topics", extract_key_topics)
    builder.add_node("analyse_sentiment", analyse_sentiment)
    builder.add_node("merge_report", merge_report)

    # Start with loading text
    builder.add_edge(START, "load_and_prepare_text")

    # Fan-out: these three nodes run in parallel
    builder.add_edge("load_and_prepare_text", "generate_summary")
    builder.add_edge("load_and_prepare_text", "extract_key_topics")
    builder.add_edge("load_and_prepare_text", "analyse_sentiment")

    # Fan-in: merge after all three are done
    builder.add_edge("generate_summary", "merge_report")
    builder.add_edge("extract_key_topics", "merge_report")
    builder.add_edge("analyse_sentiment", "merge_report")

    # End graph
    builder.add_edge("merge_report", END)

    return builder.compile()


def make_log_file_path() -> Path:
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"document_analysis_{timestamp}.txt"


def safe_json(data) -> str:
    return json.dumps(data, indent=2, default=str, ensure_ascii=False)


def run(file_path: str) -> None:
    graph = build_graph()
    log_file = make_log_file_path()

    stream_trace = []
    final_report = ""

    initial_state: DocumentState = {
        "file_path": file_path,
        "trace": [],
    }

    # stream() helps us capture step-by-step graph updates
    for step in graph.stream(initial_state, stream_mode="updates"):
        stream_trace.append(safe_json(step))

        if "merge_report" in step:
            final_report = step["merge_report"].get("final_report", "")

    log_text = f"""
FULL GRAPH STREAM TRACE


{chr(10).join(stream_trace)}

FINAL MERGED REPORT


{final_report}
""".strip()

    log_file.write_text(log_text, encoding="utf-8")

    print("\n\nLog saved to:")
    print(log_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parallel Document Analyser using LangGraph and Groq."
    )

    parser.add_argument(
        "file_path",
        help="Path to the input .txt file.",
    )

    args = parser.parse_args()
    run(args.file_path)