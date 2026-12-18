import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
DEFAULT_COLLECTION_NAME = "pdf_chunks"

DEFAULT_EMBEDDING_PROVIDER = "ollama"
SUPPORTED_PROVIDERS = ("ollama", "openrouter")

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_EMBEDDING_KEEP_ALIVE = "1m"
DEFAULT_OLLAMA_EMBEDDING_TIMEOUT = 30.0

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_EMBEDDING_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for OpenRouter's embeddings endpoint (separate from chat LLM)."""

    api_key: str
    model: str
    base_url: str


@dataclass(frozen=True)
class OllamaEmbeddingConfig:
    """Configuration for local/remote Ollama /api/embed requests."""

    base_url: str
    model: str
    keep_alive: str
    timeout: float


@dataclass(frozen=True)
class EmbeddingProviderSettings:
    """Resolved primary and fallback embedding configuration from environment variables."""

    primary_provider: str
    fallback_enabled: bool
    ollama: OllamaEmbeddingConfig | None
    openrouter: EmbeddingConfig | None


def parse_bool_env(name: str, default: bool = True) -> bool:
    """Parse boolean environment flags such as true/false, 1/0, yes/no."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    clean = raw.strip().lower()
    if clean in {"1", "true", "yes", "on"}:
        return True
    if clean in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value ('true' or 'false').")


def _normalize_provider(raw_provider: str | None, default: str, env_name: str) -> str:
    """Validate and normalize provider names ('ollama' or 'openrouter')."""
    value = (raw_provider or default).strip().lower()
    if value not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"{env_name} must be one of {SUPPORTED_PROVIDERS}, got '{value}'."
        )
    return value


def get_embedding_config() -> EmbeddingConfig:
    """Load and validate OpenRouter embedding settings from environment variables."""
    load_dotenv()

    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing or empty. Set it in your .env file."
        )

    model = (os.getenv("OPENROUTER_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    if not model:
        raise ValueError("OPENROUTER_EMBEDDING_MODEL cannot be empty.")

    raw_base_url = (
        os.getenv("OPENROUTER_EMBEDDING_BASE_URL") or DEFAULT_EMBEDDING_BASE_URL
    ).strip()
    if not raw_base_url:
        raise ValueError("OPENROUTER_EMBEDDING_BASE_URL cannot be empty.")

    base_url = raw_base_url.rstrip("/")
    if not (base_url.startswith("https://") or base_url.startswith("http://")):
        raise ValueError(
            "OPENROUTER_EMBEDDING_BASE_URL must start with 'https://' or 'http://'."
        )

    return EmbeddingConfig(
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


def get_ollama_embedding_config() -> OllamaEmbeddingConfig:
    """Load and validate Ollama embedding settings from environment variables."""
    load_dotenv()

    raw_base_url = (os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).strip()
    if not raw_base_url:
        raise ValueError("OLLAMA_BASE_URL cannot be empty.")

    base_url = raw_base_url.rstrip("/")
    if not (base_url.startswith("https://") or base_url.startswith("http://")):
        raise ValueError("OLLAMA_BASE_URL must start with 'https://' or 'http://'.")

    model = (os.getenv("OLLAMA_EMBEDDING_MODEL") or DEFAULT_OLLAMA_EMBEDDING_MODEL).strip()
    if not model:
        raise ValueError("OLLAMA_EMBEDDING_MODEL cannot be empty.")

    keep_alive = (
        os.getenv("OLLAMA_EMBEDDING_KEEP_ALIVE") or DEFAULT_OLLAMA_EMBEDDING_KEEP_ALIVE
    ).strip()
    if not keep_alive:
        keep_alive = DEFAULT_OLLAMA_EMBEDDING_KEEP_ALIVE

    raw_timeout = (os.getenv("OLLAMA_EMBEDDING_TIMEOUT") or "").strip()
    if raw_timeout:
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise ValueError("OLLAMA_EMBEDDING_TIMEOUT must be a positive number.") from exc
        if timeout <= 0:
            raise ValueError("OLLAMA_EMBEDDING_TIMEOUT must be greater than 0.")
    else:
        timeout = DEFAULT_OLLAMA_EMBEDDING_TIMEOUT

    return OllamaEmbeddingConfig(
        base_url=base_url,
        model=model,
        keep_alive=keep_alive,
        timeout=timeout,
    )


def get_embedding_provider_settings(
    provider_override: str | None = None,
) -> EmbeddingProviderSettings:
    """Resolve active primary and optional fallback embedding configurations."""
    load_dotenv()

    primary = _normalize_provider(
        provider_override or os.getenv("EMBEDDING_PROVIDER"),
        default=DEFAULT_EMBEDDING_PROVIDER,
        env_name="EMBEDDING_PROVIDER",
    )
    fallback_enabled = parse_bool_env("PROVIDER_FALLBACK_ENABLED", default=True)

    ollama_cfg: OllamaEmbeddingConfig | None = None
    openrouter_cfg: EmbeddingConfig | None = None

    if primary == "ollama":
        ollama_cfg = get_ollama_embedding_config()
        if fallback_enabled and (os.getenv("OPENROUTER_API_KEY") or "").strip():
            openrouter_cfg = get_embedding_config()
    else:
        openrouter_cfg = get_embedding_config()
        if fallback_enabled and (os.getenv("OLLAMA_BASE_URL") or "").strip():
            ollama_cfg = get_ollama_embedding_config()

    return EmbeddingProviderSettings(
        primary_provider=primary,
        fallback_enabled=fallback_enabled,
        ollama=ollama_cfg,
        openrouter=openrouter_cfg,
    )


def get_collection_name(provider: str, model: str | None = None) -> str:
    """Return a ChromaDB collection name isolated per embedding provider and model.

    Preserves the existing 'pdf_chunks' collection for OpenRouter's default embedding model
    while isolating Ollama and other models into separate collections.
    """
    clean_provider = _normalize_provider(provider, default="ollama", env_name="provider")
    resolved_model = (
        model
        or (DEFAULT_OLLAMA_EMBEDDING_MODEL if clean_provider == "ollama" else DEFAULT_EMBEDDING_MODEL)
    ).strip()

    if clean_provider == "openrouter" and resolved_model == DEFAULT_EMBEDDING_MODEL:
        return DEFAULT_COLLECTION_NAME

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved_model).strip("._-") or "default"
    raw_name = f"{DEFAULT_COLLECTION_NAME}_{clean_provider}_{safe_model}"
    clean_name = raw_name[:63].strip("._-")
    if len(clean_name) < 3:
        clean_name = f"{DEFAULT_COLLECTION_NAME}_{clean_provider}"
    return clean_name
