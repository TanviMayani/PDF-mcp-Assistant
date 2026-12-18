import logging
import time

from main import PDF_FOLDER
from rag.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_pdf
from rag.config import get_collection_name
from rag.embeddings import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    generate_embeddings_for_provider,
)
from rag.vector_store import create_chroma_client, get_pdf_collection

logger = logging.getLogger("pdf_reader_rag.ingestion")

CHROMA_UPSERT_BATCH_SIZE = 100


def _sanitize_scalar_metadata(metadata: dict) -> dict[str, str | int | float | bool]:
    """Ensure metadata values use only ChromaDB-supported scalar types."""
    required_keys = ("filename", "page_number", "chunk_index", "total_chunks")
    for key in required_keys:
        if key not in metadata:
            raise ValueError(f"Missing required chunk metadata field: {key}")

    return {
        "filename": str(metadata["filename"]),
        "page_number": int(metadata["page_number"]),
        "chunk_index": int(metadata["chunk_index"]),
        "total_chunks": int(metadata["total_chunks"]),
    }


def index_pdf(
    filename: str,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    collection_name: str | None = None,
    provider: str | None = None,
    allow_fallback: bool | None = None,
) -> dict:
    """Chunk a PDF, generate embeddings using the configured provider, and store in ChromaDB."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid PDF filename is required.")

    clean_name = filename.strip()
    total_start = time.perf_counter()
    logger.info("PDF indexing started for '%s' (requested_provider=%s)", clean_name, provider or "env")

    try:
        chunk_start = time.perf_counter()
        chunks = chunk_pdf(
            clean_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunk_ms = (time.perf_counter() - chunk_start) * 1000
        if not chunks:
            raise ValueError(
                f"No extractable text found in '{clean_name}'. Cannot index PDF."
            )

        logger.info("Generated %d chunk(s) for '%s' in %.1fms", len(chunks), clean_name, chunk_ms)

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [_sanitize_scalar_metadata(chunk["metadata"]) for chunk in chunks]

        # Generate and validate all embeddings BEFORE modifying ChromaDB so prior data stays safe on failure.
        embed_start = time.perf_counter()
        embeddings, used_provider, used_model, used_fallback = generate_embeddings_for_provider(
            documents,
            batch_size=batch_size,
            provider=provider,
            allow_fallback=allow_fallback,
        )
        embed_ms = (time.perf_counter() - embed_start) * 1000
        if len(embeddings) != len(chunks):
            raise RuntimeError("Embedding count mismatch after generation.")

        embedding_dimensions = len(embeddings[0])
        target_collection_name = collection_name or get_collection_name(used_provider, used_model)

        chroma_start = time.perf_counter()
        chroma_client = create_chroma_client()
        collection = get_pdf_collection(
            chroma_client,
            collection_name=target_collection_name,
            collection_metadata={
                "embedding_provider": used_provider,
                "embedding_model": used_model,
            },
        )

        # Prevent accidental dimension mixing if an existing collection already stores vectors.
        sample = collection.get(limit=1, include=["embeddings"])
        sample_embeddings = sample.get("embeddings")
        if sample_embeddings is not None and len(sample_embeddings) > 0:
            existing_dim = len(sample_embeddings[0])
            if existing_dim != embedding_dimensions:
                raise ValueError(
                    f"Cannot store {embedding_dimensions}-dim embeddings ({used_provider}/{used_model}) "
                    f"into collection '{collection.name}' with existing {existing_dim}-dim vectors."
                )

        existing = collection.get(where={"filename": clean_name}, include=[])
        existing_ids = existing.get("ids") or []
        new_id_set = set(ids)
        stale_ids = [cid for cid in existing_ids if cid not in new_id_set]

        for start in range(0, len(ids), CHROMA_UPSERT_BATCH_SIZE):
            end = start + CHROMA_UPSERT_BATCH_SIZE
            collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

        if stale_ids:
            collection.delete(ids=stale_ids)
            logger.info(
                "Removed %d stale chunk(s) from previous version of '%s' in '%s'",
                len(stale_ids),
                clean_name,
                collection.name,
            )

        chroma_ms = (time.perf_counter() - chroma_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        logger.info(
            "Stored %d record(s) in ChromaDB collection '%s' for '%s' "
            "(provider=%s, model=%s, fallback=%s, dimensions=%d, chunk_ms=%.1f, "
            "embed_ms=%.1f, chroma_ms=%.1f, total_ms=%.1f)",
            len(ids),
            collection.name,
            clean_name,
            used_provider,
            used_model,
            used_fallback,
            embedding_dimensions,
            chunk_ms,
            embed_ms,
            chroma_ms,
            total_ms,
        )
        return {
            "filename": clean_name,
            "total_chunks": len(chunks),
            "indexed_chunks": len(ids),
            "embedding_dimensions": embedding_dimensions,
            "embedding_provider": used_provider,
            "embedding_model": used_model,
            "collection_name": collection.name,
            "used_fallback": used_fallback,
            "status": "indexed",
        }
    except Exception as exc:
        logger.error("PDF indexing failed for '%s' (%s): %s", clean_name, type(exc).__name__, exc)
        raise


def reindex_pdf(
    filename: str,
    provider: str | None = None,
    allow_fallback: bool | None = None,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
) -> dict:
    """Safely re-index a single PDF into the target provider's ChromaDB collection."""
    return index_pdf(
        filename=filename,
        batch_size=batch_size,
        provider=provider,
        allow_fallback=allow_fallback,
    )


def reindex_all_pdfs(
    provider: str | None = None,
    allow_fallback: bool | None = None,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
) -> dict:
    """Safely re-index all PDFs currently inside pdfs/ using the selected provider."""
    PDF_FOLDER.mkdir(exist_ok=True)
    pdf_files = sorted(
        path.name
        for path in PDF_FOLDER.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    indexed: list[dict] = []
    failed: list[dict] = []

    for pdf_name in pdf_files:
        try:
            summary = index_pdf(
                filename=pdf_name,
                batch_size=batch_size,
                provider=provider,
                allow_fallback=allow_fallback,
            )
            indexed.append(summary)
        except Exception as exc:
            failed.append({
                "filename": pdf_name,
                "error": str(exc),
                "error_type": type(exc).__name__,
            })

    return {
        "total_files": len(pdf_files),
        "indexed_count": len(indexed),
        "failed_count": len(failed),
        "indexed": indexed,
        "failed": failed,
    }


def delete_pdf_chunks(filename: str) -> int:
    """Remove any ChromaDB chunks belonging to `filename` across all collections."""
    if not isinstance(filename, str) or not filename.strip():
        return 0

    clean_name = filename.strip()
    removed_total = 0
    chroma_client = create_chroma_client()

    for col in chroma_client.list_collections():
        existing = col.get(where={"filename": clean_name}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            col.delete(ids=existing_ids)
            removed_total += len(existing_ids)
            logger.info(
                "Removed %d chunk(s) for deleted PDF '%s' from collection '%s'",
                len(existing_ids),
                clean_name,
                col.name,
            )

    return removed_total
