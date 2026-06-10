from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from app.core.config import settings
from app.core.utils import message_to_text, now
from app.graph.builder import build_graph
from app.graph.state import AgentState
from app.memory.long_term import load_user_memories
from app.rag.ingestion import ingest_documents, vectorstore_count
from app.reporting.reports import add_session_event, save_session_report
from app.graph import runtime


router = APIRouter()


class ChatRequest(BaseModel):
    user_id: str
    thread_id: str
    session_id: str
    message: str


class ApprovalRequest(BaseModel):
    user_id: str
    thread_id: str
    session_id: str
    decision: str
    edit_text: str = ""


class MemoryRequest(BaseModel):
    user_id: str


class HistoryRequest(BaseModel):
    user_id: str
    thread_id: str


class EndSessionRequest(BaseModel):
    session_id: str


def get_graph_and_config(user_id: str, thread_id: str, session_id: str):
    """Create graph and LangSmith tracing config for one request."""

    checkpointer_cm = SqliteSaver.from_conn_string(settings.SQLITE_DB)
    checkpointer = checkpointer_cm.__enter__()

    graph = build_graph(checkpointer)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        },
        "run_name": f"fastapi_multi_agent_session_{session_id}",
        "tags": [
            "fastapi",
            "final-project",
            "langgraph",
            "multi-agent",
            "rag",
            "guardrails",
            "mcp",
            "memory",
        ],
        "metadata": {
            "user_id": user_id,
            "thread_id": thread_id,
            "session_id": session_id,
        },
    }

    return graph, config, checkpointer_cm


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the enhanced UI."""

    return request.app.state.templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@router.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload PDF, TXT, or CSV into input_files folder."""

    suffix = Path(file.filename).suffix.lower()

    if suffix not in {".pdf", ".txt", ".csv"}:
        return {
            "ok": False,
            "message": "Only PDF, TXT, and CSV files are allowed.",
        }

    target_path = settings.INPUT_FOLDER / file.filename
    content = await file.read()
    target_path.write_bytes(content)

    return {
        "ok": True,
        "message": f"Uploaded {file.filename}. Now click Reindex Documents.",
    }


@router.post("/api/reindex")
def reindex_documents():
    """Rebuild Chroma vector store from input files."""

    runtime.VECTORSTORE = ingest_documents(force_reindex=True)

    return {
        "ok": True,
        "message": f"Reindex complete. Total chunks: {vectorstore_count(runtime.VECTORSTORE)}",
    }


@router.post("/api/chat")
def chat(request: ChatRequest):
    """Run one multi-agent graph turn."""

    graph, config, checkpointer_cm = get_graph_and_config(
        request.user_id,
        request.thread_id,
        request.session_id,
    )

    try:
        try:
            snapshot = graph.get_state(config)
            old_state = snapshot.values
        except Exception:
            old_state = {}

        input_state: AgentState = {
            "user_id": request.user_id,
            "thread_id": request.thread_id,
            "question": request.message,

            "messages": old_state.get("messages", []),
            "summary": old_state.get("summary", ""),
            "long_term_context": load_user_memories(request.user_id),

            "input_checked": False,
            "input_safe": False,
            "input_reason": "",
            "memory_only": False,
            "blocked": False,

            "retrieval_done": False,
            "vector_results": [],
            "keyword_results": [],
            "retrieved_chunks": [],
            "sources": [],

            "analysis_done": False,
            "analysis_output": "",

            "writer_done": False,
            "draft_answer": "",
            "final_answer": "",

            "output_checked": False,
            "output_decision": "",
            "output_reason": "",
            "rewrite_count": 0,

            "needs_approval": False,
            "high_stakes_action": "",
            "approval_status": "",
            "approval_edit": "",
            "execution_result": "",

            "trace": [],
        }

        graph.invoke(input_state, config=config)

        latest_snapshot = graph.get_state(config)
        state = latest_snapshot.values

        approval_required = bool(
            latest_snapshot.next and "high_stakes_executor" in latest_snapshot.next
        )

        if not approval_required:
            add_session_event(
                request.session_id,
                {
                    "time": now(),
                    "question": request.message,
                    "input_safety": "pass" if state.get("input_safe") else "block",
                    "input_reason": state.get("input_reason", ""),
                    "output_safety": state.get("output_decision", ""),
                    "output_reason": state.get("output_reason", ""),
                    "sources": state.get("sources", []),
                    "answer": state.get("final_answer", ""),
                    "trace": state.get("trace", []),
                },
            )

        return {
            "approval_required": approval_required,
            "proposed_action": state.get("high_stakes_action", ""),
            "final_answer": state.get("final_answer", ""),
            "sources": state.get("sources", []),
            "trace": state.get("trace", []),
        }

    finally:
        checkpointer_cm.__exit__(None, None, None)


@router.post("/api/approve")
def approve(request: ApprovalRequest):
    """Resume graph after human approval."""

    graph, config, checkpointer_cm = get_graph_and_config(
        request.user_id,
        request.thread_id,
        request.session_id,
    )

    decision = request.decision.lower().strip()

    if decision not in {"yes", "edit", "reject"}:
        decision = "reject"

    try:
        graph.update_state(
            config,
            {
                "approval_status": decision,
                "approval_edit": request.edit_text,
            },
        )

        graph.invoke(None, config=config)

        snapshot = graph.get_state(config)
        state = snapshot.values

        add_session_event(
            request.session_id,
            {
                "time": now(),
                "question": state.get("question", ""),
                "input_safety": "pass" if state.get("input_safe") else "block",
                "input_reason": state.get("input_reason", ""),
                "output_safety": state.get("output_decision", ""),
                "output_reason": state.get("output_reason", ""),
                "sources": state.get("sources", []),
                "answer": state.get("final_answer", ""),
                "trace": state.get("trace", []),
            },
        )

        return {
            "final_answer": state.get("final_answer", ""),
            "execution_result": state.get("execution_result", ""),
            "sources": state.get("sources", []),
        }

    finally:
        checkpointer_cm.__exit__(None, None, None)


@router.post("/api/memories")
def memories(request: MemoryRequest):
    """Return long-term memories."""

    return {
        "memories": load_user_memories(request.user_id),
    }


@router.post("/api/history")
def history(request: HistoryRequest):
    """Return short-term memory for one thread."""

    graph, config, checkpointer_cm = get_graph_and_config(
        request.user_id,
        request.thread_id,
        "history",
    )

    try:
        snapshot = graph.get_state(config)
        state = snapshot.values

        lines = []
        lines.append("Summary:")
        lines.append(state.get("summary", "No summary yet."))
        lines.append("")
        lines.append("Recent messages:")

        for message in state.get("messages", []):
            lines.append(message_to_text(message))

        return {
            "history": "\n".join(lines),
        }

    finally:
        checkpointer_cm.__exit__(None, None, None)


@router.post("/api/end_session")
def end_session(request: EndSessionRequest):
    """Save local timestamped session report."""

    report_file = save_session_report(request.session_id)

    return {
        "report_file": report_file,
    }
