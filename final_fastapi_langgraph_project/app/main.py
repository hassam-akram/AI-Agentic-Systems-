from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router
from app.core.config import ensure_folders
from app.graph import runtime
from app.mcp_tools.client import load_mcp_client_and_tools
from app.memory.long_term import load_memories_from_disk
from app.rag.ingestion import ingest_documents, vectorstore_count


app = FastAPI(
    title="LangGraph Multi-Agent Intelligence FastAPI",
    description="Final project with RAG, multi-agent LangGraph, memory, MCP, safety, HITL, and LangSmith.",
    version="2.0.0",
)

# Static files and templates.
app.mount("/static", StaticFiles(directory="static"), name="static")
app.state.templates = Jinja2Templates(directory="templates")

# API routes.
app.include_router(router)


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize the application on startup."""

    ensure_folders()

    print("Loading long-term memory...")
    load_memories_from_disk()

    print("Building/loading Chroma vector store...")
    runtime.VECTORSTORE = ingest_documents(force_reindex=False)
    print(f"Vector store chunks: {vectorstore_count(runtime.VECTORSTORE)}")

    print("Loading local MCP tools...")
    try:
        client, tools_by_name = await load_mcp_client_and_tools()
        runtime.MCP_CLIENT = client
        runtime.MCP_TOOLS_BY_NAME = tools_by_name
        print(f"Loaded MCP tools: {list(runtime.MCP_TOOLS_BY_NAME.keys())}")
    except Exception as error:
        runtime.MCP_CLIENT = None
        runtime.MCP_TOOLS_BY_NAME = {}
        print(f"MCP tools could not be loaded: {error}")


@app.get("/health")
def health():
    """Simple health check."""

    chunk_count = 0

    if runtime.VECTORSTORE is not None:
        chunk_count = vectorstore_count(runtime.VECTORSTORE)

    return {
        "status": "ok",
        "chunks": chunk_count,
        "mcp_tools": list(runtime.MCP_TOOLS_BY_NAME.keys()),
    }
