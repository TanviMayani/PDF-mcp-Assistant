from pathlib import Path

import chromadb
from chromadb.config import Settings

from rag.config import CHROMA_DB_DIR, DEFAULT_COLLECTION_NAME


def create_chroma_client(persist_directory: Path = CHROMA_DB_DIR) -> chromadb.PersistentClient:
    """Initialize a persistent local ChromaDB client stored in chroma_db/."""
    persist_directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_directory),
        settings=Settings(anonymized_telemetry=False),
    )


def get_pdf_collection(
    chroma_client: chromadb.ClientAPI | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    collection_metadata: dict[str, str] | None = None,
):
    """Get or create the local ChromaDB collection for PDF chunks."""
    if not collection_name or not collection_name.strip():
        raise ValueError("ChromaDB collection name cannot be empty.")

    metadata: dict[str, str] = {"hnsw:space": "cosine"}
    if collection_metadata:
        for key, value in collection_metadata.items():
            if isinstance(value, str) and value.strip():
                metadata[key] = value.strip()

    client = chroma_client or create_chroma_client()
    return client.get_or_create_collection(
        name=collection_name.strip(),
        metadata=metadata,
    )
