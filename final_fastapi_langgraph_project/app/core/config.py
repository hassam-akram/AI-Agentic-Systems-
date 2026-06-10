from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv


# Load .env once for the whole application.
load_dotenv()


class Settings:
    """Application settings loaded from .env."""

    # Groq
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    # Folders and storage
    INPUT_FOLDER: Path = Path(os.getenv("INPUT_FOLDER", "input_files"))
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_store")
    CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "final_fastapi_docs")
    SQLITE_DB: str = os.getenv("SQLITE_DB", "agent_threads.db")
    LONG_MEMORY_FILE: Path = Path(os.getenv("LONG_MEMORY_FILE", "long_memory.json"))

    # Embeddings
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    # Runtime constants
    TOP_K: int = 5
    MAX_RECENT_MESSAGES: int = 10
    MAX_REWRITES: int = 1

    # Output folders
    LOGS_DIR: Path = Path("logs")
    APPROVED_ACTIONS_DIR: Path = Path("approved_actions")


settings = Settings()


def ensure_folders() -> None:
    """Create required folders if they do not exist."""

    settings.INPUT_FOLDER.mkdir(exist_ok=True)
    settings.LOGS_DIR.mkdir(exist_ok=True)
    settings.APPROVED_ACTIONS_DIR.mkdir(exist_ok=True)
