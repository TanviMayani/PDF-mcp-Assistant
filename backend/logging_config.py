import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "backend.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
MAX_LOG_BYTES = 2 * 1024 * 1024  # 2 MB per log file
BACKUP_COUNT = 5

VALID_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}

_LOGGING_CONFIGURED = False


def resolve_log_level(raw_level: str | None = None) -> int:
    """Resolve configured log level safely, defaulting to INFO."""
    candidate = (raw_level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    return VALID_LOG_LEVELS.get(candidate, logging.INFO)


def setup_logging(level: int | None = None, enable_file: bool = True) -> None:
    """Configure centralized console and rotating file logging safely."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    # Ensure logging errors (for example, disk full) never crash the app.
    logging.raiseExceptions = False

    resolved_level = level if level is not None else resolve_log_level()
    formatter = logging.Formatter(LOG_FORMAT)

    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)
    # Remove any pre-installed handlers (e.g., FastMCP's RichHandler) to prevent duplicate console logs.
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if enable_file:
        try:
            LOG_DIR.mkdir(exist_ok=True)
            file_handler = RotatingFileHandler(
                LOG_FILE,
                maxBytes=MAX_LOG_BYTES,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as exc:
            root_logger.warning(
                "Could not initialize rotating file logger (%s); continuing with console logging only.",
                type(exc).__name__,
            )

    # Reduce noisy third-party HTTP/client logs while keeping application logs detailed.
    for noisy_logger in ("httpx", "httpcore", "httpx2", "httpcore2", "openai"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    _LOGGING_CONFIGURED = True
