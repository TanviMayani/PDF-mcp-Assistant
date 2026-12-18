import logging
import math
import time

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from rag.config import (
    EmbeddingConfig,
    OllamaEmbeddingConfig,
    get_embedding_config,
    get_embedding_provider_settings,
    get_ollama_embedding_config,
)

logger = logging.getLogger("pdf_reader_rag.embeddings")

DEFAULT_EMBEDDING_BATCH_SIZE = 16


class EmbeddingError(Exception):
    """Raised when embedding generation or response validation fails."""


def create_embedding_client(config: EmbeddingConfig | None = None) -> OpenAI:
    """Create a dedicated OpenAI SDK client pointed at OpenRouter's embeddings base URL."""
    resolved = config or get_embedding_config()
    return OpenAI(
        base_url=resolved.base_url,
        api_key=resolved.api_key,
        timeout=35.0,
        max_retries=1,
    )


def _format_embedding_api_error(exc: Exception) -> str:
    """Build a clear error message without exposing API keys or auth headers."""
    if isinstance(exc, AuthenticationError):
        return "OpenRouter authentication failed. Check OPENROUTER_API_KEY in .env."
    if isinstance(exc, PermissionDeniedError):
        return "OpenRouter denied access to the embedding model (403 Forbidden)."
    if isinstance(exc, RateLimitError):
        return "OpenRouter embedding rate limit reached (429). Please wait and retry."
    if isinstance(exc, APITimeoutError):
        return "OpenRouter embeddings request timed out."
    if isinstance(exc, APIConnectionError):
        return "Could not connect to OpenRouter embeddings endpoint."
    if isinstance(exc, (NotFoundError, BadRequestError)):
        return "Configured OpenRouter embedding model is unavailable or rejected the input batch."
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", "unknown")
        return f"OpenRouter embeddings endpoint returned HTTP {status}."
    return f"OpenRouter embedding generation failed ({type(exc).__name__})."


def _format_ollama_embedding_error(exc: Exception, model: str) -> str:
    """Build a clear Ollama embedding error message without exposing sensitive details."""
    if isinstance(exc, httpx.ConnectError):
        return "Could not connect to Ollama embeddings service. Verify Ollama is running."
    if isinstance(exc, httpx.TimeoutException):
        return "Ollama embeddings request timed out."
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 404:
            return (
                f"Ollama embedding model '{model}' was not found. "
                f"Run 'ollama pull {model}' or restart Ollama with OLLAMA_MODELS configured."
            )
        if status == 400:
            return f"Ollama rejected the embedding request for model '{model}'."
        return f"Ollama embeddings endpoint returned HTTP {status}."
    return f"Ollama embedding generation failed ({type(exc).__name__})."


def _validate_vector(raw_vector: object, expected_dim: int | None) -> list[float]:
    """Validate that a single embedding vector is non-empty, finite, and matches dimensions."""
    if not isinstance(raw_vector, list) or len(raw_vector) == 0:
        raise EmbeddingError("Received an empty or non-list embedding vector.")

    vector: list[float] = []
    for val in raw_vector:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise EmbeddingError("Received invalid non-numeric value inside embedding vector.")
        vector.append(float(val))

    if expected_dim is not None and len(vector) != expected_dim:
        raise EmbeddingError(
            f"Inconsistent embedding dimensions: expected {expected_dim}, got {len(vector)}."
        )

    return vector


def _validate_texts_and_batch_size(texts: list[str], batch_size: int) -> None:
    """Validate embedding inputs and batch_size before calling any provider."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not isinstance(texts, list) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("texts must be a list of non-empty strings.")


def generate_ollama_embeddings(
    texts: list[str],
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    config: OllamaEmbeddingConfig | None = None,
    expected_dim: int | None = None,
) -> list[list[float]]:
    """Generate and validate embeddings in batches via Ollama's /api/embed endpoint."""
    _validate_texts_and_batch_size(texts, batch_size)
    if not texts:
        return []

    resolved_config = config or get_ollama_embedding_config()
    endpoint = f"{resolved_config.base_url}/api/embed"
    all_embeddings: list[list[float]] = []
    dim_tracker = expected_dim
    total_batches = (len(texts) + batch_size - 1) // batch_size

    with httpx.Client(timeout=resolved_config.timeout) as http_client:
        for batch_num, start in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[start : start + batch_size]
            batch_start = time.perf_counter()
            logger.info(
                "Generating embeddings batch %d/%d (provider=ollama, size=%d, model=%s, keep_alive=%s)",
                batch_num,
                total_batches,
                len(batch),
                resolved_config.model,
                resolved_config.keep_alive,
            )

            try:
                response = http_client.post(
                    endpoint,
                    json={
                        "model": resolved_config.model,
                        "input": batch,
                        "keep_alive": resolved_config.keep_alive,
                    },
                )
                response.raise_for_status()
                payload = response.json()
            except Exception as exc:
                batch_ms = (time.perf_counter() - batch_start) * 1000
                message = _format_ollama_embedding_error(exc, resolved_config.model)
                logger.error(
                    "Embedding batch %d/%d failed after %.1fms (provider=ollama, %s): %s",
                    batch_num,
                    total_batches,
                    batch_ms,
                    type(exc).__name__,
                    message,
                )
                raise EmbeddingError(message) from exc

            raw_embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
                logger.error(
                    "Embedding batch %d/%d returned incomplete response (provider=ollama, expected=%d, got=%s).",
                    batch_num,
                    total_batches,
                    len(batch),
                    len(raw_embeddings) if isinstance(raw_embeddings, list) else "invalid",
                )
                raise EmbeddingError(
                    "Ollama returned an incomplete or malformed embeddings response."
                )

            for raw_vec in raw_embeddings:
                vector = _validate_vector(raw_vec, dim_tracker)
                if dim_tracker is None:
                    dim_tracker = len(vector)
                all_embeddings.append(vector)

            batch_ms = (time.perf_counter() - batch_start) * 1000
            logger.info(
                "Embedding batch %d/%d succeeded in %.1fms (provider=ollama, model=%s, dimensions=%d)",
                batch_num,
                total_batches,
                batch_ms,
                resolved_config.model,
                dim_tracker,
            )

    return all_embeddings


def generate_embeddings(
    texts: list[str],
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    config: EmbeddingConfig | None = None,
    client: OpenAI | None = None,
    expected_dim: int | None = None,
) -> list[list[float]]:
    """Generate and validate embeddings in batches via OpenRouter's /embeddings endpoint."""
    _validate_texts_and_batch_size(texts, batch_size)
    if not texts:
        return []

    resolved_config = config or get_embedding_config()
    embedding_client = client or create_embedding_client(resolved_config)

    all_embeddings: list[list[float]] = []
    dim_tracker = expected_dim
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_num, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        batch_start = time.perf_counter()
        logger.info(
            "Generating embeddings batch %d/%d (provider=openrouter, size=%d, model=%s)",
            batch_num,
            total_batches,
            len(batch),
            resolved_config.model,
        )

        try:
            response = embedding_client.embeddings.create(
                model=resolved_config.model,
                input=batch,
            )
        except Exception as exc:
            batch_ms = (time.perf_counter() - batch_start) * 1000
            message = _format_embedding_api_error(exc)
            logger.error(
                "Embedding batch %d/%d failed after %.1fms (provider=openrouter, %s): %s",
                batch_num,
                total_batches,
                batch_ms,
                type(exc).__name__,
                message,
            )
            raise EmbeddingError(message) from exc

        data = getattr(response, "data", None)
        if not isinstance(data, list) or len(data) != len(batch):
            logger.error(
                "Embedding batch %d/%d returned incomplete response (provider=openrouter, expected=%d, got=%s).",
                batch_num,
                total_batches,
                len(batch),
                len(data) if isinstance(data, list) else "invalid",
            )
            raise EmbeddingError(
                "OpenRouter returned an incomplete or malformed embeddings response."
            )

        # Sort by response index when provided so vector order always matches input batch order.
        if all(isinstance(getattr(item, "index", None), int) for item in data):
            data = sorted(data, key=lambda item: item.index)
            if [item.index for item in data] != list(range(len(batch))):
                raise EmbeddingError("OpenRouter embeddings response indices are misaligned.")

        for item in data:
            vector = _validate_vector(getattr(item, "embedding", None), dim_tracker)
            if dim_tracker is None:
                dim_tracker = len(vector)
            all_embeddings.append(vector)

        batch_ms = (time.perf_counter() - batch_start) * 1000
        logger.info(
            "Embedding batch %d/%d succeeded in %.1fms (provider=openrouter, model=%s, dimensions=%d)",
            batch_num,
            total_batches,
            batch_ms,
            resolved_config.model,
            dim_tracker,
        )

    return all_embeddings


def generate_query_embedding(
    query: str,
    expected_dim: int | None = None,
    config: EmbeddingConfig | None = None,
    client: OpenAI | None = None,
) -> list[float]:
    """Generate and validate a single OpenRouter query embedding."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query_start = time.perf_counter()
    vectors = generate_embeddings(
        texts=[query.strip()],
        batch_size=1,
        config=config,
        client=client,
        expected_dim=expected_dim,
    )
    if len(vectors) != 1:
        raise EmbeddingError("Expected exactly one query embedding vector.")

    query_vector = vectors[0]
    query_ms = (time.perf_counter() - query_start) * 1000
    logger.info(
        "Generated query embedding in %.1fms (provider=openrouter, dimensions=%d)",
        query_ms,
        len(query_vector),
    )
    return query_vector


def _generate_with_single_provider(
    provider: str,
    texts: list[str],
    batch_size: int,
    ollama_config: OllamaEmbeddingConfig | None,
    openrouter_config: EmbeddingConfig | None,
    expected_dim: int | None = None,
) -> tuple[list[list[float]], str]:
    """Run batch embedding generation for one named provider and return (vectors, model)."""
    if provider == "ollama":
        cfg = ollama_config or get_ollama_embedding_config()
        vectors = generate_ollama_embeddings(
            texts=texts,
            batch_size=batch_size,
            config=cfg,
            expected_dim=expected_dim,
        )
        return vectors, cfg.model

    cfg = openrouter_config or get_embedding_config()
    vectors = generate_embeddings(
        texts=texts,
        batch_size=batch_size,
        config=cfg,
        expected_dim=expected_dim,
    )
    return vectors, cfg.model


def generate_embeddings_for_provider(
    texts: list[str],
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    provider: str | None = None,
    allow_fallback: bool | None = None,
    expected_dim: int | None = None,
) -> tuple[list[list[float]], str, str, bool]:
    """Generate embeddings using the primary provider with optional fallback.

    Returns (embeddings, used_provider, used_model, used_fallback).
    """
    _validate_texts_and_batch_size(texts, batch_size)
    settings = get_embedding_provider_settings(provider_override=provider)
    primary = settings.primary_provider
    use_fallback = settings.fallback_enabled if allow_fallback is None else allow_fallback
    fallback_provider = "openrouter" if primary == "ollama" else "ollama"
    fallback_config = (
        settings.openrouter if fallback_provider == "openrouter" else settings.ollama
    )

    try:
        vectors, used_model = _generate_with_single_provider(
            provider=primary,
            texts=texts,
            batch_size=batch_size,
            ollama_config=settings.ollama,
            openrouter_config=settings.openrouter,
            expected_dim=expected_dim,
        )
        return vectors, primary, used_model, False
    except EmbeddingError as primary_exc:
        if not use_fallback or fallback_config is None:
            raise

        logger.warning(
            "Primary embedding provider '%s' failed (%s); falling back to '%s'.",
            primary,
            primary_exc,
            fallback_provider,
        )
        try:
            vectors, used_model = _generate_with_single_provider(
                provider=fallback_provider,
                texts=texts,
                batch_size=batch_size,
                ollama_config=settings.ollama,
                openrouter_config=settings.openrouter,
                expected_dim=expected_dim,
            )
            return vectors, fallback_provider, used_model, True
        except Exception as fallback_exc:
            raise EmbeddingError(
                f"Both embedding providers failed. {primary.title()}: {primary_exc} "
                f"{fallback_provider.title()}: {fallback_exc}"
            ) from fallback_exc


def generate_query_embedding_for_provider(
    query: str,
    expected_dim: int | None = None,
    provider: str | None = None,
    allow_fallback: bool | None = None,
) -> tuple[list[float], str, str, bool]:
    """Generate a single query embedding for the requested provider (with optional fallback).

    Returns (vector, used_provider, used_model, used_fallback).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query_start = time.perf_counter()
    vectors, used_provider, used_model, used_fallback = generate_embeddings_for_provider(
        texts=[query.strip()],
        batch_size=1,
        provider=provider,
        allow_fallback=allow_fallback,
        expected_dim=expected_dim,
    )
    if len(vectors) != 1:
        raise EmbeddingError("Expected exactly one query embedding vector.")

    query_ms = (time.perf_counter() - query_start) * 1000
    logger.info(
        "Query embedding ready in %.1fms (provider=%s, model=%s, fallback=%s, dimensions=%d)",
        query_ms,
        used_provider,
        used_model,
        used_fallback,
        len(vectors[0]),
    )
    return vectors[0], used_provider, used_model, used_fallback
