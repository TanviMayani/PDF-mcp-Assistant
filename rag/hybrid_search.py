import logging
import re
import time

from rank_bm25 import BM25Okapi

from rag.config import (
    DEFAULT_COLLECTION_NAME,
    get_collection_name,
    get_embedding_provider_settings,
)
from rag.embeddings import EmbeddingError
from rag.retrieval import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    RetrievalError,
    _get_provider_model,
    _validate_filter_filename,
    semantic_search,
)
from rag.vector_store import create_chroma_client, get_pdf_collection

logger = logging.getLogger("pdf_reader_rag.hybrid_search")

DEFAULT_RRF_K = 60


class HybridSearchError(Exception):
    """Raised when BM25 or hybrid fusion fails."""


def tokenize_text(text: str) -> list[str]:
    """Lowercase and tokenize text into alphanumeric words for consistent BM25 matching."""
    if not isinstance(text, str):
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_search(
    query: str,
    filename: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    _collection=None,
    _stats: dict | None = None,
) -> list[dict]:
    """Run in-memory BM25 keyword retrieval over stored chunks in ChromaDB."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}.")

    clean_filename = _validate_filter_filename(filename) if filename is not None else None
    query_tokens = tokenize_text(query)

    load_start = time.perf_counter()
    try:
        if _collection is not None:
            collection = _collection
        else:
            chroma_client = create_chroma_client()
            collection = get_pdf_collection(chroma_client, collection_name=collection_name)
            if collection.count() == 0:
                if _stats is not None:
                    _stats["stored_count"] = 0
                return []

        get_kwargs: dict = {"include": ["documents", "metadatas"]}
        if clean_filename is not None:
            get_kwargs["where"] = {"filename": clean_filename}

        stored = collection.get(**get_kwargs)
    except Exception as exc:
        logger.error("BM25 failed loading chunks from ChromaDB (%s).", type(exc).__name__)
        raise HybridSearchError(
            f"BM25 could not load chunks from ChromaDB ({type(exc).__name__})."
        ) from exc
    chroma_load_ms = (time.perf_counter() - load_start) * 1000

    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    if _stats is not None:
        _stats["stored_count"] = len(ids)
        _stats["chroma_load_ms"] = chroma_load_ms

    if not ids or not query_tokens:
        return []

    valid_records: list[dict] = []
    tokenized_corpus: list[list[str]] = []

    for chunk_id, doc, meta in zip(ids, documents, metadatas):
        if not isinstance(doc, str) or not isinstance(meta, dict):
            continue

        stored_filename = meta.get("filename")
        page_number = meta.get("page_number")
        chunk_index = meta.get("chunk_index")
        total_chunks = meta.get("total_chunks", 0)

        if (
            not isinstance(stored_filename, str)
            or isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
        ):
            continue

        tokens = tokenize_text(doc)
        tokenized_corpus.append(tokens)
        valid_records.append({
            "id": str(chunk_id),
            "text": doc,
            "filename": stored_filename,
            "page_number": page_number,
            "chunk_index": chunk_index,
            "total_chunks": int(total_chunks) if isinstance(total_chunks, int) else 0,
            "tokens": set(tokens),
        })

    if not valid_records or not any(tokenized_corpus):
        return []

    score_start = time.perf_counter()
    try:
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(query_tokens)
    except Exception as exc:
        logger.error("BM25 scoring failed (%s).", type(exc).__name__)
        raise HybridSearchError(f"BM25 scoring failed ({type(exc).__name__}).") from exc
    bm25_score_ms = (time.perf_counter() - score_start) * 1000
    if _stats is not None:
        _stats["bm25_score_ms"] = bm25_score_ms

    logger.debug(
        "BM25 search finished (collection=%s, filename=%s, chunks=%d, chroma_load_ms=%.1f, bm25_score_ms=%.1f)",
        collection.name,
        clean_filename or "ALL",
        len(valid_records),
        chroma_load_ms,
        bm25_score_ms,
    )

    query_token_set = set(query_tokens)
    scored_matches: list[tuple[float, int, dict]] = []

    for record, raw_score in zip(valid_records, raw_scores):
        overlap_count = len(query_token_set & record["tokens"])
        if overlap_count == 0:
            continue

        # Clamp tiny-corpus negative IDF edge cases while preserving relative term ranking.
        score_val = max(0.0, float(raw_score))
        scored_matches.append((score_val, overlap_count, record))

    scored_matches.sort(
        key=lambda item: (item[0], item[1], -item[2]["chunk_index"]),
        reverse=True,
    )

    results: list[dict] = []
    for score_val, _overlap, record in scored_matches[:top_k]:
        results.append({
            "id": record["id"],
            "text": record["text"],
            "filename": record["filename"],
            "page_number": record["page_number"],
            "chunk_index": record["chunk_index"],
            "total_chunks": record["total_chunks"],
            "bm25_score": round(score_val, 6),
        })

    return results


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    semantic_results: list[dict],
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict]:
    """Combine BM25 and semantic rankings using Reciprocal Rank Fusion (1 / (k + rank))."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    fused: dict[str, dict] = {}

    for rank, item in enumerate(bm25_results, start=1):
        chunk_id = item["id"]
        rrf_contribution = 1.0 / (rrf_k + rank)

        fused[chunk_id] = {
            "id": chunk_id,
            "text": item["text"],
            "filename": item["filename"],
            "page_number": item["page_number"],
            "chunk_index": item["chunk_index"],
            "total_chunks": item.get("total_chunks", 0),
            "bm25_score": item["bm25_score"],
            "semantic_distance": None,
            "semantic_similarity": None,
            "hybrid_score": rrf_contribution,
            "retrieval_sources": "BM25",
        }

    for rank, item in enumerate(semantic_results, start=1):
        chunk_id = item["id"]
        rrf_contribution = 1.0 / (rrf_k + rank)

        if chunk_id in fused:
            entry = fused[chunk_id]
            entry["semantic_distance"] = item["distance"]
            entry["semantic_similarity"] = item["similarity"]
            entry["hybrid_score"] += rrf_contribution
            entry["retrieval_sources"] = "both"
        else:
            fused[chunk_id] = {
                "id": chunk_id,
                "text": item["text"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "chunk_index": item["chunk_index"],
                "total_chunks": item.get("total_chunks", 0),
                "bm25_score": None,
                "semantic_distance": item["distance"],
                "semantic_similarity": item["similarity"],
                "hybrid_score": rrf_contribution,
                "retrieval_sources": "semantic",
            }

    ranked = sorted(
        fused.values(),
        key=lambda row: (row["hybrid_score"], -row["chunk_index"]),
        reverse=True,
    )

    for row in ranked:
        row["hybrid_score"] = round(row["hybrid_score"], 6)

    return ranked[:top_k]


def _run_hybrid_on_collection(
    clean_query: str,
    clean_filename: str | None,
    top_k: int,
    rrf_k: int,
    collection_name: str,
    provider: str | None,
    total_start: float,
) -> list[dict]:
    """Run BM25 + semantic search + RRF against a single provider-isolated ChromaDB collection."""
    candidate_k = min(MAX_TOP_K, max(top_k * 2, 10))
    bm25_stats: dict = {}

    chroma_start = time.perf_counter()
    chroma_client = create_chroma_client()
    collection = get_pdf_collection(chroma_client, collection_name=collection_name)
    total_count = collection.count()
    chroma_init_ms = (time.perf_counter() - chroma_start) * 1000

    if total_count == 0:
        logger.info(
            "Hybrid search skipped empty collection '%s' (provider=%s, filename=%s, chroma_init_ms=%.1f)",
            collection.name,
            provider or "auto",
            clean_filename or "ALL",
            chroma_init_ms,
        )
        return []

    bm25_start = time.perf_counter()
    bm25_results = bm25_search(
        clean_query,
        filename=clean_filename,
        top_k=candidate_k,
        collection_name=collection.name,
        _collection=collection,
        _stats=bm25_stats,
    )
    bm25_ms = (time.perf_counter() - bm25_start) * 1000
    stored_count = bm25_stats.get("stored_count", 0)
    logger.info(
        "BM25 retrieval returned %d result(s) (collection=%s, filename=%s, stored_chunks=%d, bm25_ms=%.1f)",
        len(bm25_results),
        collection.name,
        clean_filename or "ALL",
        stored_count,
        bm25_ms,
    )

    if stored_count == 0:
        logger.info(
            "Hybrid search skipped semantic retrieval because 0 chunks matched in '%s' (filename=%s, total_ms=%.1f)",
            collection.name,
            clean_filename or "ALL",
            (time.perf_counter() - total_start) * 1000,
        )
        return []

    semantic_start = time.perf_counter()
    semantic_results = semantic_search(
        clean_query,
        filename=clean_filename,
        top_k=candidate_k,
        collection_name=collection.name,
        provider=provider,
        allow_fallback=False,
        _collection=collection,
        _preloaded_count=total_count,
        _preloaded_available_count=stored_count,
    )
    semantic_ms = (time.perf_counter() - semantic_start) * 1000
    logger.info(
        "Semantic retrieval returned %d result(s) (collection=%s, filename=%s, semantic_ms=%.1f)",
        len(semantic_results),
        collection.name,
        clean_filename or "ALL",
        semantic_ms,
    )

    if not bm25_results and not semantic_results:
        logger.info(
            "Hybrid search fused 0 results (collection=%s, filename=%s, total_ms=%.1f)",
            collection.name,
            clean_filename or "ALL",
            (time.perf_counter() - total_start) * 1000,
        )
        return []

    rrf_start = time.perf_counter()
    fused_results = reciprocal_rank_fusion(
        bm25_results=bm25_results,
        semantic_results=semantic_results,
        top_k=top_k,
        rrf_k=rrf_k,
    )
    rrf_ms = (time.perf_counter() - rrf_start) * 1000
    total_ms = (time.perf_counter() - total_start) * 1000
    logger.info(
        "Hybrid search fused %d unique result(s) (provider=%s, collection=%s, filename=%s, "
        "chroma_init_ms=%.1f, bm25_ms=%.1f, semantic_ms=%.1f, rrf_ms=%.1f, total_ms=%.1f)",
        len(fused_results),
        provider or "auto",
        collection.name,
        clean_filename or "ALL",
        chroma_init_ms,
        bm25_ms,
        semantic_ms,
        rrf_ms,
        total_ms,
    )
    return fused_results


def hybrid_search(
    query: str,
    filename: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    collection_name: str | None = None,
    provider: str | None = None,
    allow_fallback: bool | None = None,
) -> list[dict]:
    """Run BM25 keyword search + semantic search over isolated provider collections with RRF."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}.")

    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")

    clean_filename = _validate_filter_filename(filename) if filename is not None else None
    clean_query = query.strip()
    total_start = time.perf_counter()
    settings = get_embedding_provider_settings(provider_override=provider)
    primary_provider = settings.primary_provider

    logger.info(
        "Hybrid search started (provider=%s, filename=%s, top_k=%d, rrf_k=%d)",
        primary_provider,
        clean_filename or "ALL",
        top_k,
        rrf_k,
    )

    try:
        if collection_name is not None:
            return _run_hybrid_on_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                rrf_k=rrf_k,
                collection_name=collection_name,
                provider=provider,
                total_start=total_start,
            )

        primary_model = _get_provider_model(settings, primary_provider)
        primary_collection = get_collection_name(primary_provider, primary_model)

        try:
            return _run_hybrid_on_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                rrf_k=rrf_k,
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
                "Primary hybrid search embedding failed (%s); falling back to provider '%s' and collection '%s'.",
                primary_exc,
                fallback_provider,
                fallback_collection,
            )
            return _run_hybrid_on_collection(
                clean_query=clean_query,
                clean_filename=clean_filename,
                top_k=top_k,
                rrf_k=rrf_k,
                collection_name=fallback_collection,
                provider=fallback_provider,
                total_start=total_start,
            )
    except (ValueError, EmbeddingError, RetrievalError, HybridSearchError) as exc:
        logger.error(
            "Hybrid search failed after %.1fms (%s): %s",
            (time.perf_counter() - total_start) * 1000,
            type(exc).__name__,
            exc,
        )
        raise
    except Exception as exc:
        logger.error(
            "Hybrid search failed after %.1fms (%s).",
            (time.perf_counter() - total_start) * 1000,
            type(exc).__name__,
        )
        raise HybridSearchError(f"Hybrid search failed ({type(exc).__name__}).") from exc
