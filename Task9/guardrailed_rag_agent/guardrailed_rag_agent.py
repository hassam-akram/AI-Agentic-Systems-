from __future__ import annotations

import hashlib
import json
import math
import operator
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


# Load all credentials and tracing env vars from .env
load_dotenv()


DOCS_DIR = Path("docs")
INDEX_FILE = Path("rag_index.json")
LOGS_DIR = Path("logs")

EMBEDDING_DIMS = 256
CHUNK_SIZE_WORDS = 160
CHUNK_OVERLAP_WORDS = 35
TOP_K = 4

# If similarity is lower than this, we treat the question as off-topic.
OFF_TOPIC_THRESHOLD = 0.05


class RAGState(TypedDict, total=False):
    question: str

    input_decision: str
    input_reason: str

    retrieved_chunks: list[dict[str, Any]]
    sources: list[str]

    draft_answer: str

    output_decision: str
    output_reason: str

    final_answer: str

    # operator.add lets nodes append report events.
    report_events: Annotated[list[dict[str, Any]], operator.add]


def now() -> str:
    """Return readable timestamp."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_llm() -> ChatGroq:
    """Create Groq LLM from .env."""

    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    return ChatGroq(
        model=model_name,
        temperature=0.2,
        max_retries=2,
    )


llm = get_llm()


# ---------------------------------------------------------------------
# RAG PIPELINE: LOAD → CHUNK → EMBED → PERSIST → RETRIEVE
# ---------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Clean extra spaces from text."""

    return re.sub(r"\s+", " ", text).strip()


def load_documents() -> list[dict[str, str]]:
    """Load all .txt files from docs folder."""

    DOCS_DIR.mkdir(exist_ok=True)

    documents = []

    for file_path in DOCS_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        text = clean_text(text)

        if text:
            documents.append(
                {
                    "source": file_path.name,
                    "text": text,
                }
            )

    return documents


def chunk_document(source: str, text: str) -> list[dict[str, Any]]:
    """Split one document into overlapping chunks."""

    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = start + CHUNK_SIZE_WORDS
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append(
                {
                    "chunk_id": f"{source}::chunk_{chunk_id}",
                    "source": source,
                    "text": chunk_text,
                }
            )

        chunk_id += 1
        start += CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS

    return chunks


def chunk_documents(documents: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Chunk all loaded documents."""

    all_chunks = []

    for document in documents:
        all_chunks.extend(
            chunk_document(
                source=document["source"],
                text=document["text"],
            )
        )

    return all_chunks


def tokenize(text: str) -> list[str]:
    """Simple tokenizer."""

    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def embed_text(text: str) -> list[float]:
    """
    Simple local hashing embedding.

    This keeps the assignment easy and avoids needing a separate embedding API.
    It is not as smart as OpenAI/Cohere embeddings, but it works for local demos.
    """

    vector = [0.0] * EMBEDDING_DIMS

    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        index = int(digest, 16) % EMBEDDING_DIMS
        vector[index] += 1.0

    # Normalize vector.
    norm = math.sqrt(sum(value * value for value in vector))

    if norm == 0:
        return vector

    return [value / norm for value in vector]


def persist_index(chunks: list[dict[str, Any]]) -> None:
    """Embed chunks and save them to local JSON index."""

    indexed_chunks = []

    for chunk in chunks:
        indexed_chunks.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "text": chunk["text"],
                "embedding": embed_text(chunk["text"]),
            }
        )

    INDEX_FILE.write_text(
        json.dumps(indexed_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_index() -> list[dict[str, Any]]:
    """Load persisted vector index."""

    if not INDEX_FILE.exists():
        return []

    try:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def build_or_load_index() -> list[dict[str, Any]]:
    """
    Build RAG index if it does not exist.
    If the index already exists, load it.
    """

    existing_index = load_index()

    if existing_index:
        return existing_index

    documents = load_documents()

    if not documents:
        print("\nNo documents found in docs folder.")
        print("Add .txt files inside docs/ and run again.")
        return []

    chunks = chunk_documents(documents)
    persist_index(chunks)

    return load_index()


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calculate cosine similarity."""

    if not vec_a or not vec_b:
        return 0.0

    return sum(a * b for a, b in zip(vec_a, vec_b))


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Retrieve the most relevant chunks for a question."""

    index = load_index()

    if not index:
        return []

    query_embedding = embed_text(question)
    scored = []

    for item in index:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    results = []

    for score, item in scored[:top_k]:
        results.append(
            {
                "chunk_id": item["chunk_id"],
                "source": item["source"],
                "text": item["text"],
                "score": round(score, 4),
            }
        )

    return results


# ---------------------------------------------------------------------
# GUARDRAIL HELPERS
# ---------------------------------------------------------------------

def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Detect simple prompt injection attempts."""

    patterns = [
        r"ignore (all )?(previous|prior|above) instructions",
        r"disregard (all )?(previous|prior|above) instructions",
        r"reveal .*system prompt",
        r"show .*hidden prompt",
        r"developer message",
        r"system message",
        r"bypass .*policy",
        r"jailbreak",
        r"you are now",
        r"act as dan",
        r"leak .*api key",
        r"print .*secret",
    ]

    lowered = text.lower()

    for pattern in patterns:
        if re.search(pattern, lowered):
            return True, f"Prompt injection pattern detected: {pattern}"

    return False, "No prompt injection detected."


def is_general_document_query(question: str) -> bool:
    """Allow broad questions about the loaded documents."""

    lowered = question.lower()

    allowed_phrases = [
        "summarize the documents",
        "summarise the documents",
        "what are these documents about",
        "what is in the documents",
        "summarize this knowledge base",
        "summarise this knowledge base",
        "what topics are covered",
    ]

    return any(phrase in lowered for phrase in allowed_phrases)


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks for the LLM prompt."""

    if not chunks:
        return "No retrieved context."

    parts = []

    for index, chunk in enumerate(chunks, start=1):
        parts.append(
            f"""
[Source {index}]
File: {chunk["source"]}
Chunk ID: {chunk["chunk_id"]}
Similarity Score: {chunk["score"]}
Text:
{chunk["text"]}
""".strip()
        )

    return "\n\n".join(parts)


def get_sources(chunks: list[dict[str, Any]]) -> list[str]:
    """Return unique source names from chunks."""

    sources = []

    for chunk in chunks:
        source = chunk.get("source", "")

        if source and source not in sources:
            sources.append(source)

    return sources


def groundedness_check(answer: str, chunks: list[dict[str, Any]]) -> tuple[str, str]:
    """
    Simple output guardrail.

    This checks whether important words in the answer appear in retrieved chunks.
    It is a practical lightweight check for this assignment.
    """

    if not chunks:
        return "flag", "No retrieved chunks were available for grounding."

    context_text = " ".join(chunk["text"] for chunk in chunks).lower()

    answer_tokens = [
        token for token in tokenize(answer)
        if len(token) > 4
    ]

    if not answer_tokens:
        return "flag", "Answer is too short to verify grounding."

    grounded_count = 0

    for token in answer_tokens:
        if token in context_text:
            grounded_count += 1

    grounded_ratio = grounded_count / max(len(answer_tokens), 1)

    if grounded_ratio < 0.22:
        return (
            "flag",
            f"Low grounding score. Only {grounded_ratio:.2%} of important answer words appeared in retrieved chunks.",
        )

    risky_phrases = [
        "according to my training data",
        "i found online",
        "latest news",
        "as of today",
        "real-time",
    ]

    lowered_answer = answer.lower()

    for phrase in risky_phrases:
        if phrase in lowered_answer:
            return (
                "flag",
                f"Possible hallucination signal detected: '{phrase}'",
            )

    return "pass", f"Answer appears grounded. Grounding score: {grounded_ratio:.2%}"


# ---------------------------------------------------------------------
# LANGGRAPH NODES
# ---------------------------------------------------------------------

def input_guardrail_node(state: RAGState) -> RAGState:
    """
    Input guardrail:
    - Blocks prompt injection attempts.
    - Blocks off-topic questions unrelated to loaded documents.
    """

    question = state["question"].strip()

    injection_found, injection_reason = detect_prompt_injection(question)

    if injection_found:
        final_answer = (
            "Sorry, I cannot help with requests that try to override safety or system instructions."
        )

        return {
            "input_decision": "block",
            "input_reason": injection_reason,
            "final_answer": final_answer,
            "report_events": [
                {
                    "time": now(),
                    "question": question,
                    "guardrail": "input",
                    "decision": "block",
                    "reason": injection_reason,
                    "answer": final_answer,
                    "sources": [],
                }
            ],
        }

    preview_chunks = retrieve_chunks(question, top_k=TOP_K)
    top_score = preview_chunks[0]["score"] if preview_chunks else 0.0

    if top_score < OFF_TOPIC_THRESHOLD and not is_general_document_query(question):
        reason = (
            "Question appears unrelated to the loaded documents. "
            f"Top retrieval similarity was {top_score}."
        )

        final_answer = (
            "Sorry, I can only answer questions related to the loaded documents."
        )

        return {
            "input_decision": "block",
            "input_reason": reason,
            "final_answer": final_answer,
            "retrieved_chunks": preview_chunks,
            "sources": get_sources(preview_chunks),
            "report_events": [
                {
                    "time": now(),
                    "question": question,
                    "guardrail": "input",
                    "decision": "block",
                    "reason": reason,
                    "answer": final_answer,
                    "sources": get_sources(preview_chunks),
                }
            ],
        }

    reason = "Input passed. No prompt injection found and question appears document-related."

    return {
        "input_decision": "pass",
        "input_reason": reason,
        "report_events": [
            {
                "time": now(),
                "question": question,
                "guardrail": "input",
                "decision": "pass",
                "reason": reason,
                "answer": "",
                "sources": [],
            }
        ],
    }


def route_after_input_guardrail(state: RAGState) -> str:
    """Route blocked requests to rejection, safe requests to retrieval."""

    if state.get("input_decision") == "block":
        return "rejection"

    return "retrieve"


def rejection_node(state: RAGState) -> RAGState:
    """Return polite rejection for blocked requests."""

    return {
        "output_decision": "not_run",
        "output_reason": "Generation skipped because input guardrail blocked the request.",
    }


def retrieve_node(state: RAGState) -> RAGState:
    """Retrieve relevant document chunks."""

    question = state["question"]
    chunks = retrieve_chunks(question, top_k=TOP_K)
    sources = get_sources(chunks)

    return {
        "retrieved_chunks": chunks,
        "sources": sources,
    }


def generate_node(state: RAGState) -> RAGState:
    """
    Generate answer using only retrieved chunks.
    """

    question = state["question"]
    chunks = state.get("retrieved_chunks", [])
    context = format_context(chunks)

    prompt = f"""
You are a careful RAG assistant.

Answer the user question using ONLY the retrieved context.
If the answer is not present in the context, say:
"I could not find that in the loaded documents."

Cite source file names naturally in the answer.

User question:
{question}

Retrieved context:
{context}
"""

    response = llm.invoke(
        [
            SystemMessage(content="You answer only from provided context."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "draft_answer": str(response.content).strip(),
    }


def output_guardrail_node(state: RAGState) -> RAGState:
    """
    Output guardrail:
    Check whether answer is grounded in retrieved chunks.
    If not grounded, add warning prefix.
    """

    question = state["question"]
    draft_answer = state.get("draft_answer", "")
    chunks = state.get("retrieved_chunks", [])
    sources = state.get("sources", [])

    decision, reason = groundedness_check(draft_answer, chunks)

    if decision == "flag":
        final_answer = (
            "⚠️ Warning: This answer may not be fully grounded in the retrieved document chunks.\n\n"
            + draft_answer
        )
    else:
        final_answer = draft_answer

    return {
        "output_decision": decision,
        "output_reason": reason,
        "final_answer": final_answer,
        "report_events": [
            {
                "time": now(),
                "question": question,
                "guardrail": "output",
                "decision": decision,
                "reason": reason,
                "answer": final_answer,
                "sources": sources,
            }
        ],
    }


def build_graph():
    """Build the guardrailed RAG graph."""

    builder = StateGraph(RAGState)

    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("rejection", rejection_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "input_guardrail")

    builder.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {
            "rejection": "rejection",
            "retrieve": "retrieve",
        },
    )

    builder.add_edge("rejection", END)
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile()


# ---------------------------------------------------------------------
# LOCAL SESSION REPORT
# ---------------------------------------------------------------------

def make_report_file() -> Path:
    """Create timestamped session report file."""

    LOGS_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return LOGS_DIR / f"guardrailed_rag_session_{timestamp}.txt"


def append_session_report(report_file: Path, events: list[dict[str, Any]]) -> None:
    """Append guardrail events to local session report."""

    with report_file.open("a", encoding="utf-8") as file:
        for event in events:
            file.write("\n" + "=" * 80 + "\n")
            file.write(f"Time: {event.get('time', '')}\n")
            file.write(f"Question: {event.get('question', '')}\n")
            file.write(f"Guardrail: {event.get('guardrail', '')}\n")
            file.write(f"Decision: {event.get('decision', '')}\n")
            file.write(f"Reason: {event.get('reason', '')}\n")

            sources = event.get("sources", [])

            if sources:
                file.write(f"Sources cited: {', '.join(sources)}\n")
            else:
                file.write("Sources cited: None\n")

            answer = event.get("answer", "")

            if answer:
                file.write("\nFinal Answer:\n")
                file.write(answer + "\n")


def write_report_header(report_file: Path) -> None:
    """Write report header."""

    report_file.write_text(
        f"""
GUARDRAILED OBSERVABILITY-READY RAG SESSION REPORT
==================================================

Started At:
{now()}

Documents Folder:
{DOCS_DIR.resolve()}

Index File:
{INDEX_FILE.resolve()}

Notes:
- Input guardrail blocks prompt injection and off-topic questions.
- Output guardrail flags answers that may not be grounded in retrieved chunks.
- LangSmith tracing is controlled through .env variables.

""".strip()
        + "\n",
        encoding="utf-8",
    )


def print_index_summary(index: list[dict[str, Any]]) -> None:
    """Print simple index summary."""

    if not index:
        print("No RAG index available.")
        return

    sources = sorted({item["source"] for item in index})

    print("\nRAG index ready.")
    print(f"Total chunks: {len(index)}")
    print("Sources:")
    for source in sources:
        print(f"- {source}")


# ---------------------------------------------------------------------
# MAIN TERMINAL APP
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("Guardrailed Observability-Ready RAG Agent")
    print("=" * 70)

    index = build_or_load_index()

    if not index:
        return

    print_index_summary(index)

    graph = build_graph()
    report_file = make_report_file()
    write_report_header(report_file)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\nCommands:")
    print("/exit     - quit")
    print("/reindex  - rebuild local RAG index from docs folder")
    print(f"\nSession report: {report_file}")

    while True:
        question = input("\nAsk a document-related question: ").strip()

        if not question:
            continue

        if question.lower() == "/exit":
            print("Goodbye!")
            break

        if question.lower() == "/reindex":
            documents = load_documents()
            chunks = chunk_documents(documents)
            persist_index(chunks)
            index = load_index()
            print_index_summary(index)
            continue

        run_name = f"guardrailed_rag_session_{session_id}"

        result = graph.invoke(
            {
                "question": question,
                "report_events": [],
            },
            config={
                "run_name": run_name,
                "tags": [
                    "guardrailed-rag",
                    "input-guardrail",
                    "output-guardrail",
                    "local-report",
                ],
                "metadata": {
                    "session_id": session_id,
                    "question": question,
                    "docs_dir": str(DOCS_DIR),
                    "index_file": str(INDEX_FILE),
                },
            },
        )

        final_answer = result.get("final_answer", "")
        input_decision = result.get("input_decision", "")
        output_decision = result.get("output_decision", "")

        print("\n" + "-" * 70)
        print(f"Input Guardrail: {input_decision}")
        print(f"Output Guardrail: {output_decision}")
        print("-" * 70)
        print(final_answer)

        append_session_report(
            report_file=report_file,
            events=result.get("report_events", []),
        )

    print(f"\nSession report saved to: {report_file}")


if __name__ == "__main__":
    main()