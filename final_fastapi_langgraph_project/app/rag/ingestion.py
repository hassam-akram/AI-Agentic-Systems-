from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create local embedding model."""

    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    """Create or load Chroma vector store."""

    return Chroma(
        collection_name=settings.CHROMA_COLLECTION,
        persist_directory=settings.CHROMA_DIR,
        embedding_function=get_embeddings(),
    )


def vectorstore_count(vectorstore: Chroma) -> int:
    """Return number of chunks in Chroma."""

    try:
        return vectorstore._collection.count()
    except Exception:
        return 0


def load_raw_documents() -> list[Document]:
    """Load PDF, TXT, and CSV files from input folder."""

    documents: list[Document] = []

    for file_path in settings.INPUT_FOLDER.glob("*"):
        suffix = file_path.suffix.lower()

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()

            elif suffix == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()

            elif suffix == ".csv":
                loader = CSVLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()

            else:
                continue

            for doc in loaded:
                doc.metadata["source"] = file_path.name

            documents.extend(loaded)

        except Exception as error:
            print(f"Could not load {file_path.name}: {error}")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=160,
    )

    return splitter.split_documents(documents)


def clear_chroma_collection(vectorstore: Chroma) -> None:
    """
    Clear the current Chroma collection without deleting the folder.

    On Windows, Chroma keeps files like data_level0.bin open while FastAPI is running.
    Because of that, shutil.rmtree("chroma_store") can fail with WinError 32.
    Deleting collection IDs is safer and works while the app is alive.
    """

    try:
        data = vectorstore.get(include=[])
        ids = data.get("ids", [])

        if not ids:
            return

        batch_size = 500

        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            vectorstore._collection.delete(ids=batch)

    except Exception as error:
        print(f"Could not clear Chroma collection cleanly: {error}")


def ingest_documents(force_reindex: bool = False) -> Chroma:
    """
    Load, chunk, embed, and persist documents in Chroma.

    This follows the RAG pipeline:
    load -> chunk -> embed -> persist

    Important:
    We do not delete the Chroma folder during reindex.
    Windows can lock Chroma files while FastAPI is running.
    """

    vectorstore = get_vectorstore()

    if vectorstore_count(vectorstore) > 0 and not force_reindex:
        return vectorstore

    if force_reindex:
        clear_chroma_collection(vectorstore)

    docs = load_raw_documents()

    if not docs:
        return vectorstore

    chunks = split_documents(docs)
    vectorstore.add_documents(chunks)

    return vectorstore