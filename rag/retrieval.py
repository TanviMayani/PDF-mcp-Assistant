import logging
import time
from pathlib import Path

from rag.config import (
    DEFAULT_COLLECTION_NAME,
    get_collection_name,
    get_embedding_provider_settings,
)
from rag.embeddings import EmbeddingError, generate_query_embedding_for_provider
from rag.vector_store import create_chroma_client, get_pdf_collection

logger = logging.getLogger("pdf_reader_rag.retrieval")

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20


class RetrievalError(Exception):
    """Raised when semantic retrieval from ChromaDB fails."""


def _validate_filter_filename(filename: str) -> str:
    """Validate optional PDF filename filter against path traversal."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename filter cannot be empty.")

    clean_name = filename.strip()
    if (
        "\x00" in clean_name
        or ":" in clean_name
        or "/" in clean_name
        or "\\" in clean_name
        or ".." in clean_name
        or Path(clean_name).name != clean_name
        or not clean_name.lower().endswith(".pdf")
    ):
        raise ValueError("Invalid PDF filename filter.")

    return clean_name


def _cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (1 - cosine_similarity) back to cosine similarity."""
    return 1.0 - distance


def _get_provider_model(settings, provider: str) -> str:
    """Return the configured embedding model name for a provider."""
    if provider == "ollama":
        if settings.ollama is None:
            raise RetrievalError("Ollama embedding settings are not configured.")
        return settings.ollama.model
    if settings.openrouter is None:
        raise RetrievalError("OpenRouter embedding settings are not configured.")
    return settings.openrouter.model


def _infer_collection_provider(collection, settings) -> str:
    """Infer which embedding provider owns a given ChromaDB collection."""
    meta = getattr(collection, "metadata", None) or {}
    stored_provider = meta.get("embedding_provider")
    if stored_provider in {"ollama", "openrouter"}:
        return stored_provider
    if collection.name == DEFAULT_COLLECTION_NAME:
        return "openrouter"
    if collection.name.startswith(f"{DEFAULT_COLLECTION_NAME}_ollama"):
        return "ollama"
    return settings.primary_provider


def _semantic_search_single_collection(
    clean_query: str,
    clean_filename: str | None,
    top_k: int,
    collection_name: str,
    provider: str,
    total_start: float,
    _collection=None,
    _preloaded_count: int | None = None,
    _preloaded_available_count: int | None = None,
) -> list[dict]:
    """Execute semantic search against one provider-matched ChromaDB collection."""
    setup_start = time.perf_counter()
    if _collection is not None:
        collection = _collection
    else:
        chroma_client = create_chroma_client()
        collection = get_pdf_collection(chroma_client, collection_name=collection_name)

    meta = getattr(collection, "metadata", None) or {}
    stored_provider = meta.get("embedding_provider")
    if stored_provider and stored_provider != provider:
        raise RetrievalError(
            f"Collection '{collection.name}' belongs to '{stored_provider}', not '{provider}'."
        )

    total_count = _preloaded_count if _preloaded_count is not None else collection.count()
    if total_count == 0:
        logger.info(
            "Semantic search found 0 records in empty collection '%s' (provider=%s, duration_ms=%.1f).",
            collection.name,
            provider,
            (time.perf_counter() - total_start) * 1000,
        )
        return []

    if _preloaded_available_count is not None:
        available_count = _preloaded_available_count
        if available_count == 0:
            logger.info(
                "Semantic search found no indexed chunks for '%s' in '%s' (duration_ms=%.1f).",
                clean_filename or "ALL",
                collection.name,
                (time.perf_counter() - total_start) * 1000,
            )
            return []
    elif clean_filename is not None:
        matching = collection.get(where={"filename": clean_filename}, include=[])
        available_count = len(matching.get("ids") or [])
        if available_count == 0:
            logger.info(
                "Semantic search found no indexed chunks for '%s' in '%s' (duration_ms=%.1f).",
                clean_filename,
                collection.name,
                (time.perf_counter() - total_start) * 1000,
            )
            return []
    else:
        available_count = total_count

    n_results = min(top_k, available_count)

    # Read one stored embedding dimension to prevent incompatible query vectors.
    expected_dim: int | None = None
    sample = collection.get(limit=1, include=["embeddings"])
    sample_embeddings = sample.get("embeddings")
    if sample_embeddings is not None and len(sample_embeddings) > 0:
        expected_dim = len(sample_embeddings[0])
    setup_ms = (time.perf_counter() - setup_start) * 1000

    # Strict: allow_fallback=False here so a collection is NEVER queried with a different model's vector.
    embed_start = time.perf_counter()
    query_vector, used_provider, used_model, _ = generate_query_embedding_for_provider(
        clean_query,
        expected_dim=expected_dim,
        provider=provider,
        allow_fallback=False,
    )
    embed_ms = (time.perf_counter() - embed_start) * 1000

    query_start = time.perf_counter()
    query_kwargs: dict = {
        "query_embeddings": [query_vector],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if clean_filename is not None:
        query_kwargs["where"] = {"filename": clean_filename}

    raw = collection.query(**query_kwargs)
    chroma_query_ms = (time.perf_counter() - query_start) * 1000

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict] = []
    for chunk_id, doc, meta_item, dist in zip(ids, documents, metadatas, distances):
        if not isinstance(doc, str) or not isinstance(meta_item, dict):
            continue

        stored_filename = meta_item.get("filename")
        page_number = meta_item.get("page_number")
        chunk_index = meta_item.get("chunk_index")
        total_chunks = meta_item.get("total_chunks", 0)

        if (
            not isinstance(stored_filename, str)
            or isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
        ):
            logger.warning("Skipping result '%s' with invalid metadata.", chunk_id)
            continue

        distance_val = float(dist)
        similarity_val = _cosine_distance_to_similarity(distance_val)

        results.append({
            "id": str(chunk_id),
            "text": doc,
            "filename": stored_filename,
            "page_number": page_number,
            "chunk_index": chunk_index,
            "total_chunks": int(total_chunks) if isinstance(total_chunks, int) else 0,
            "distance": round(distance_val, 6),
            "similarity": round(similarity_val, 6),
            "embedding_provider": used_provider,
            "embedding_model": used_model,
            "collection_name": collection.name,
        })

    total_ms = (time.perf_counter() - total_start) * 1000
    logger.info(
        "Semantic search retrieved %d result(s) (provider=%s, model=%s, collection=%s, "
        "filename=%s, chroma_setup_ms=%.1f, query_embedding_ms=%.1f, chroma_query_ms=%.1f, total_ms=%.1f)",
        len(results),
        used_provider,
        used_model,
        collection.name,
        clean_filename or "ALL",
        setup_ms,
        embed_ms,
        chroma_query_ms,
        total_ms,
    )
    return results


def semantic_search(
    query: str,
    filename: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str | None = None,
    provider: str | None = None,
    allow_fallback: bool | None = None,
    _collection=None,
    _preloaded_count: int | None = None,
    _preloaded_available_count: int | None = None,
) -> list[dict]:
    """Retrieve the top_k most semantically similar chunks using provider-isolated collections."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}.")

    clean_filename = _validate_filter_filename(filename) if filename is not None else None
    clean_query = query.strip()
    total_start = time.perf_counter()
    settings = get_embedding_provider_settings(provider_override=provider)
    primary_provider = settings.primary_provider

    logger.info(
        "Semantic search started (provider=%s, filename=%s, top_k=%d)",
        primary_provider,
        clean_filename or "ALL",
        top_k,
    )

    try:
        # When an explicit collection is targeted, lock query embeddings strictly to that collection's provider.
        if collection_name is not None or _collection is not None:
            chroma_client = create_chroma_client() if _collection is None else None
            target_collection = _collection or get_pdf_collection(
                chroma_client,
                collection_name=collection_name or DEFAULT_COLLECTION_NAME,
            )
            locked_provider = provider or _infer_collection_provider(target_collection, settings)
            return _semantic_search_single_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                collection_name=target_collection.name,
                provider=locked_provider,
                total_start=total_start,
                _collection=target_collection,
                _preloaded_count=_preloaded_count,
                _preloaded_available_count=_preloaded_available_count,
            )

        primary_model = _get_provider_model(settings, primary_provider)
        primary_collection = get_collection_name(primary_provider, primary_model)

        try:
            return _semantic_search_single_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                collection_name=primary_collection,
                provider=primary_provider,
                total_start=total_start,
            )
        except EmbeddingError as primary_exc:
            use_fallback = settings.fallback_enabled if allow_fallback is None else allow_fallback
            fallback_provider = "openrouter" if primary_provider == "ollama" else "ollama"
            fallback_cfg = (
                settings.openrouter if fallback_provider == "openrouter" else settings.ollama
            )
            if not use_fallback or fallback_cfg is None:
                raise

            fallback_model = _get_provider_model(settings, fallback_provider)
            fallback_collection = get_collection_name(fallback_provider, fallback_model)
            logger.warning(
                "Primary semantic search failed (%s); switching to fallback provider '%s' and collection '%s'.",
                primary_exc,
                fallback_provider,
                fallback_collection,
            )
            return _semantic_search_single_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                collection_name=fallback_collection,
                provider=fallback_provider,
                total_start=total_start,
            )
    except (ValueError, EmbeddingError, RetrievalError) as exc:
        logger.error(
            "Semantic search failed after %.1fms (%s): %s",
            (time.perf_counter() - total_start) * 1000,
            type(exc).__name__,
            exc,
        )
        raise
    except Exception as exc:
        logger.error(
            "Semantic search failed after %.1fms (%s).",
            (time.perf_counter() - total_start) * 1000,
            type(exc).__name__,
        )
        raise RetrievalError(f"ChromaDB semantic search failed ({type(exc).__name__}).") from exc
