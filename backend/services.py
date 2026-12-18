import asyncio
import io
import logging
import re
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from fastapi import UploadFile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pypdf import PdfReader
from pypdf.errors import EmptyFileError, PdfReadError

import client as pdf_client
from backend.errors import APIError
from main import PDF_FOLDER

logger = logging.getLogger("pdf_reader_api.services")
mcp_logger = logging.getLogger("pdf_reader_api.mcp")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit
MAX_FILENAME_LENGTH = 150
MAX_CONVERSATION_ID_LENGTH = 64
SAFE_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]")
RESERVED_WINDOWS_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class MCPClientManager:
    """Manages a single stdio MCP client connection across the FastAPI lifespan."""

    def __init__(self) -> None:
        self._exit_stack: AsyncExitStack | None = None
        self._connect_lock = asyncio.Lock()
        self.session: ClientSession | None = None
        self.tools: list[dict] = []

    @property
    def is_connected(self) -> bool:
        return self.session is not None

    @property
    def tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.tools]

    async def startup(self) -> None:
        """Start the MCP server subprocess and initialize the ClientSession safely."""
        start_time = time.perf_counter()
        mcp_logger.info("Starting PDF Reader MCP Server connection...")
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["main.py"],
            cwd=str(PROJECT_ROOT)
        )

        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(server_params)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await asyncio.wait_for(session.initialize(), timeout=15.0)
            tools = await asyncio.wait_for(
                pdf_client.collect_mcp_tools(session),
                timeout=10.0
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            mcp_logger.error(
                "Failed to connect to PDF Reader MCP Server after %.1fms (%s).",
                duration_ms,
                type(exc).__name__,
            )
            try:
                await stack.aclose()
            except Exception:
                pass
            self._exit_stack = None
            self.session = None
            self.tools = []
            return

        self._exit_stack = stack
        self.session = session
        self.tools = tools
        duration_ms = (time.perf_counter() - start_time) * 1000
        mcp_logger.info(
            "Connected to PDF Reader MCP Server in %.1fms (tools=%s).",
            duration_ms,
            self.tool_names,
        )

    async def ensure_connected(self) -> bool:
        """Ensure an active MCP session exists, attempting a single reconnect if needed."""
        if self.is_connected:
            return True

        async with self._connect_lock:
            if self.is_connected:
                return True
            mcp_logger.info("Attempting MCP server reconnect...")
            await self.startup()
            return self.is_connected

    async def shutdown(self) -> None:
        """Cleanly close the MCP client session and server subprocess."""
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                mcp_logger.warning("Error closing MCP connection (%s).", type(exc).__name__)
            self._exit_stack = None
        self.session = None
        self.tools = []
        mcp_logger.info("Disconnected from PDF Reader MCP Server.")


_conversation_locks: dict[str, asyncio.Lock] = {}
_upload_lock = asyncio.Lock()


def get_conversation_lock(conversation_id: str) -> asyncio.Lock:
    """Return a per-conversation lock so concurrent writes don't overwrite each other."""
    lock = _conversation_locks.get(conversation_id)
    if lock is None:
        lock = asyncio.Lock()
        _conversation_locks[conversation_id] = lock
    return lock


def validate_conversation_id(conversation_id: str) -> str:
    """Validate conversation ID format to prevent path traversal."""
    clean_id = conversation_id.strip()
    if (
        not clean_id
        or len(clean_id) > MAX_CONVERSATION_ID_LENGTH
        or not SAFE_CONVERSATION_ID_RE.fullmatch(clean_id)
    ):
        raise APIError(400, "Invalid conversation ID format.", "INVALID_CONVERSATION_ID")
    return clean_id


def sanitize_pdf_filename(raw_filename: str | None) -> str:
    """Validate and sanitize an uploaded or requested PDF filename safely."""
    if not raw_filename or not raw_filename.strip():
        raise APIError(400, "Filename is required.", "INVALID_FILENAME")

    stripped = raw_filename.strip()
    if len(stripped) > MAX_FILENAME_LENGTH:
        raise APIError(
            400,
            f"Filename must be {MAX_FILENAME_LENGTH} characters or fewer.",
            "INVALID_FILENAME",
        )

    # Reject null bytes, drive prefixes, path separators, or parent directory references.
    if "\x00" in stripped or ":" in stripped or "/" in stripped or "\\" in stripped or ".." in stripped:
        raise APIError(400, "Unsafe filename.", "INVALID_FILENAME")

    base_name = Path(stripped).name
    if not base_name.lower().endswith(".pdf"):
        raise APIError(400, "Only .pdf files are allowed.", "INVALID_PDF_FILE")

    safe_name = SAFE_FILENAME_CHARS_RE.sub("_", base_name).lstrip("._")
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise APIError(400, "Invalid PDF filename.", "INVALID_FILENAME")

    if Path(safe_name).stem.upper() in RESERVED_WINDOWS_STEMS:
        raise APIError(400, "Reserved filename is not allowed.", "INVALID_FILENAME")

    return safe_name


def list_pdf_files() -> list[dict]:
    """List available PDFs from the shared PDF_FOLDER safely."""
    try:
        PDF_FOLDER.mkdir(exist_ok=True)
        entries = sorted(PDF_FOLDER.iterdir(), key=lambda p: p.name.lower())
    except OSError as exc:
        logger.error("Could not access PDF folder (%s).", type(exc).__name__)
        raise APIError(500, "Could not access the PDF library folder.", "STORAGE_ERROR") from exc

    pdfs = []
    for file_path in entries:
        try:
            if file_path.is_file() and file_path.suffix.lower() == ".pdf":
                pdfs.append({
                    "filename": file_path.name,
                    "size_bytes": file_path.stat().st_size
                })
        except OSError as exc:
            logger.warning("Skipping inaccessible PDF '%s' (%s).", file_path.name, type(exc).__name__)
    return pdfs


async def save_uploaded_pdf(upload_file: UploadFile) -> dict:
    """Validate with pypdf and atomically store an uploaded PDF without overwriting existing files."""
    if upload_file is None:
        raise APIError(400, "No file was provided for upload.", "INVALID_PDF_FILE")

    safe_name = sanitize_pdf_filename(upload_file.filename)

    allowed_content_types = {
        "",
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream"
    }
    content_type = (upload_file.content_type or "").lower()
    if content_type not in allowed_content_types:
        raise APIError(
            400,
            f"Invalid content type '{content_type}'. Only PDF files are allowed.",
            "INVALID_PDF_FILE",
        )

    # Read up to MAX_PDF_SIZE_BYTES + 1 to enforce the 10 MB limit safely.
    chunks = []
    total_size = 0
    chunk_size = 64 * 1024

    try:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_PDF_SIZE_BYTES:
                raise APIError(
                    413,
                    f"PDF exceeds maximum allowed size of {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB.",
                    "FILE_TOO_LARGE",
                )
            chunks.append(chunk)
    except APIError:
        raise
    except Exception as exc:
        logger.warning("Failed reading uploaded PDF '%s' (%s).", safe_name, type(exc).__name__)
        raise APIError(400, "Could not read the uploaded file.", "INVALID_PDF_FILE") from exc
    finally:
        await upload_file.close()

    if total_size == 0:
        raise APIError(400, "Uploaded PDF file is empty.", "INVALID_PDF_FILE")

    content = b"".join(chunks)
    if not content[:1024].lstrip().startswith(b"%PDF-"):
        raise APIError(400, "Uploaded file does not have a valid PDF header.", "INVALID_PDF_FILE")

    # Validate actual PDF structure using pypdf while preserving encrypted PDF upload support.
    try:
        reader = PdfReader(io.BytesIO(content))
        if not reader.is_encrypted:
            page_count = len(reader.pages)
            if page_count == 0:
                raise APIError(400, "Uploaded PDF contains no pages.", "EMPTY_PDF")
            _ = reader.pages[0]
    except APIError:
        raise
    except (EmptyFileError, PdfReadError, EOFError, ValueError, KeyError, IndexError, TypeError) as exc:
        logger.warning("Rejected corrupted or unsupported PDF '%s' (%s).", safe_name, type(exc).__name__)
        raise APIError(
            400,
            "Uploaded file is corrupted or has an unsupported PDF structure.",
            "CORRUPTED_PDF",
        ) from exc

    async with _upload_lock:
        try:
            PDF_FOLDER.mkdir(exist_ok=True)
            pdf_folder_resolved = PDF_FOLDER.resolve()
            target_path = (PDF_FOLDER / safe_name).resolve()
        except OSError as exc:
            logger.error("Could not prepare PDF upload path (%s).", type(exc).__name__)
            raise APIError(500, "Failed to prepare PDF storage.", "STORAGE_ERROR") from exc

        if not target_path.is_relative_to(pdf_folder_resolved):
            raise APIError(400, "Unsafe destination path.", "INVALID_FILENAME")

        if target_path.exists():
            raise APIError(
                409,
                f"A PDF named '{safe_name}' already exists. Rename the file or delete the existing PDF first.",
                "DUPLICATE_FILENAME",
            )

        tmp_path = target_path.with_name(f".{target_path.name}.tmp")
        try:
            tmp_path.write_bytes(content)
            tmp_path.replace(target_path)
        except PermissionError as exc:
            logger.error("Permission denied saving PDF '%s' (%s).", safe_name, type(exc).__name__)
            raise APIError(403, f"Permission denied while saving '{safe_name}'.", "PERMISSION_DENIED") from exc
        except OSError as exc:
            logger.error("Failed to save uploaded PDF '%s' (%s).", safe_name, type(exc).__name__)
            raise APIError(500, "Failed to save uploaded PDF.", "STORAGE_ERROR") from exc
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    logger.info("Uploaded PDF saved: %s (%d bytes)", safe_name, total_size)
    return {
        "message": "PDF uploaded successfully.",
        "filename": safe_name,
        "size_bytes": total_size
    }


def delete_pdf_file(filename: str) -> dict:
    """Safely delete a PDF inside PDF_FOLDER after validating the filename."""
    safe_name = sanitize_pdf_filename(filename)
    pdf_folder_resolved = PDF_FOLDER.resolve()
    target_path = (PDF_FOLDER / safe_name).resolve()

    if not target_path.is_relative_to(pdf_folder_resolved):
        raise APIError(400, "Unsafe file path.", "INVALID_FILENAME")

    if not target_path.is_file() or target_path.suffix.lower() != ".pdf":
        raise APIError(404, f"PDF '{safe_name}' not found.", "RESOURCE_NOT_FOUND")

    try:
        target_path.unlink()
    except PermissionError as exc:
        logger.error("Permission denied deleting PDF '%s' (%s).", safe_name, type(exc).__name__)
        raise APIError(403, f"Permission denied while deleting '{safe_name}'.", "PERMISSION_DENIED") from exc
    except OSError as exc:
        logger.error("Failed to delete PDF '%s' (%s).", safe_name, type(exc).__name__)
        raise APIError(500, f"Failed to delete PDF '{safe_name}'.", "STORAGE_ERROR") from exc

    try:
        from rag.ingestion import delete_pdf_chunks

        removed_chunks = delete_pdf_chunks(safe_name)
        if removed_chunks:
            logger.info("Cleaned %d indexed vector chunk(s) for deleted PDF '%s'.", removed_chunks, safe_name)
    except Exception as exc:
        logger.warning(
            "Deleted PDF '%s', but could not clean vector store chunks (%s).",
            safe_name,
            type(exc).__name__,
        )

    logger.info("Deleted PDF: %s", safe_name)
    return {
        "message": f"PDF '{safe_name}' deleted successfully.",
        "filename": safe_name
    }


def _resolve_conversation_title(conv: dict) -> str:
    """Return stored title or derive a concise fallback title for older history files."""
    stored = conv.get("title", "")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()

    for msg in conv.get("messages", []):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return pdf_client.generate_conversation_title(msg["content"])

    return "New Conversation"


def get_conversation_summaries(query: str | None = None) -> list[dict]:
    """Return user-facing summaries of saved conversations, optionally filtered by query."""
    conversations = pdf_client.list_conversations()
    clean_query = (query or "").strip().lower()
    summaries = []

    for conv in conversations:
        title = _resolve_conversation_title(conv)
        preview = "No messages yet"
        for msg in conv["messages"]:
            if msg["role"] == "user":
                text = msg["content"].replace("\n", " ").strip()
                preview = text[:80] + ("..." if len(text) > 80 else "")
                break

        search_text = " ".join(
            msg["content"]
            for msg in conv["messages"]
            if isinstance(msg.get("content"), str)
        )

        if clean_query:
            in_title = clean_query in title.lower()
            in_messages = clean_query in search_text.lower()
            if not (in_title or in_messages):
                continue

        summaries.append({
            "conversation_id": conv["conversation_id"],
            "title": title,
            "pinned": bool(conv.get("pinned", False)),
            "created_at": conv.get("created_at", ""),
            "updated_at": conv.get("updated_at", ""),
            "pdf_files": conv.get("pdf_files", []),
            "message_count": len(conv["messages"]),
            "preview": preview,
            "search_text": search_text
        })
    return summaries


def _load_raw_conversation_checked(clean_id: str) -> dict:
    """Load and validate a conversation by ID (with backup recovery), raising clear APIErrors."""
    history_dir_resolved = pdf_client.HISTORY_DIR.resolve()
    file_path = (pdf_client.HISTORY_DIR / f"{clean_id}.json").resolve()
    if not file_path.is_relative_to(history_dir_resolved):
        raise APIError(400, "Invalid conversation ID format.", "INVALID_CONVERSATION_ID")

    conv, status = pdf_client.load_conversation_with_status(file_path, expected_id=clean_id)
    if conv is not None:
        return conv

    if status == "corrupted":
        raise APIError(
            500,
            f"Conversation '{clean_id}' is corrupted and could not be recovered.",
            "CONVERSATION_CORRUPTED",
        )

    raise APIError(404, f"Conversation '{clean_id}' not found.", "RESOURCE_NOT_FOUND")


async def get_conversation_detail(conversation_id: str) -> dict:
    """Load a specific saved conversation by ID safely under its conversation lock."""
    clean_id = validate_conversation_id(conversation_id)
    lock = get_conversation_lock(clean_id)

    async with lock:
        conv = _load_raw_conversation_checked(clean_id)

    conv["title"] = _resolve_conversation_title(conv)
    return conv


async def rename_conversation_by_id(conversation_id: str, raw_title: str) -> dict:
    """Validate and update a conversation's title without changing its ID or messages."""
    clean_id = validate_conversation_id(conversation_id)
    clean_title = " ".join((raw_title or "").split())

    if not clean_title:
        raise APIError(400, "Conversation title cannot be empty.", "VALIDATION_ERROR")

    if len(clean_title) > pdf_client.MAX_TITLE_LENGTH:
        raise APIError(
            400,
            f"Conversation title must be {pdf_client.MAX_TITLE_LENGTH} characters or fewer.",
            "VALIDATION_ERROR",
        )

    lock = get_conversation_lock(clean_id)
    async with lock:
        conv = _load_raw_conversation_checked(clean_id)
        conv["title"] = clean_title
        try:
            pdf_client.save_conversation(conv, raise_on_error=True)
        except PermissionError as exc:
            logger.error("Permission denied renaming '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                403,
                f"Permission denied while renaming conversation '{clean_id}'.",
                "PERMISSION_DENIED",
            ) from exc
        except (OSError, ValueError) as exc:
            logger.error("Failed to rename conversation '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                500,
                f"Failed to save renamed conversation '{clean_id}'.",
                "STORAGE_ERROR",
            ) from exc

    logger.info("Renamed conversation '%s'", clean_id)
    return {
        "message": "Conversation renamed successfully.",
        "conversation_id": clean_id,
        "title": clean_title,
        "updated_at": conv.get("updated_at", "")
    }


async def pin_conversation_by_id(conversation_id: str, pinned: bool) -> dict:
    """Update a conversation's pinned status while preserving title, messages, and timestamps."""
    clean_id = validate_conversation_id(conversation_id)
    lock = get_conversation_lock(clean_id)

    async with lock:
        conv = _load_raw_conversation_checked(clean_id)
        conv["pinned"] = bool(pinned)
        try:
            pdf_client.save_conversation(
                conv,
                raise_on_error=True,
                update_timestamp=False
            )
        except PermissionError as exc:
            logger.error("Permission denied updating pin for '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                403,
                f"Permission denied while updating conversation '{clean_id}'.",
                "PERMISSION_DENIED",
            ) from exc
        except (OSError, ValueError) as exc:
            logger.error("Failed to update pin status for '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                500,
                f"Failed to update pin status for conversation '{clean_id}'.",
                "STORAGE_ERROR",
            ) from exc

    action = "pinned" if conv["pinned"] else "unpinned"
    logger.info("Conversation '%s' %s", clean_id, action)
    return {
        "message": f"Conversation {action} successfully.",
        "conversation_id": clean_id,
        "pinned": conv["pinned"],
        "updated_at": conv.get("updated_at", "")
    }


async def delete_conversation_by_id(conversation_id: str) -> dict:
    """Safely delete a conversation JSON file along with its backup and temp files."""
    clean_id = validate_conversation_id(conversation_id)
    lock = get_conversation_lock(clean_id)

    async with lock:
        history_dir_resolved = pdf_client.HISTORY_DIR.resolve()
        target_path = (pdf_client.HISTORY_DIR / f"{clean_id}.json").resolve()
        backup_path = pdf_client.get_backup_path(target_path).resolve()

        if (
            not target_path.is_relative_to(history_dir_resolved)
            or not backup_path.is_relative_to(history_dir_resolved)
        ):
            raise APIError(400, "Unsafe conversation path.", "INVALID_CONVERSATION_ID")

        if not target_path.is_file() and not backup_path.is_file():
            raise APIError(404, f"Conversation '{clean_id}' not found.", "RESOURCE_NOT_FOUND")

        files_to_remove = []
        if target_path.is_file():
            files_to_remove.append(target_path)
        if backup_path.is_file():
            files_to_remove.append(backup_path)

        if pdf_client.HISTORY_DIR.is_dir():
            for tmp_file in pdf_client.HISTORY_DIR.glob(f".{clean_id}.*.tmp"):
                resolved_tmp = tmp_file.resolve()
                if resolved_tmp.is_file() and resolved_tmp.is_relative_to(history_dir_resolved):
                    files_to_remove.append(resolved_tmp)

        try:
            for path_item in files_to_remove:
                path_item.unlink(missing_ok=True)
        except PermissionError as exc:
            logger.error("Permission denied deleting conversation '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                403,
                f"Permission denied while deleting conversation '{clean_id}'.",
                "PERMISSION_DENIED",
            ) from exc
        except OSError as exc:
            logger.error("Failed to delete conversation '%s' (%s).", clean_id, type(exc).__name__)
            raise APIError(
                500,
                f"Failed to delete conversation '{clean_id}'.",
                "STORAGE_ERROR",
            ) from exc

    logger.info("Deleted conversation: %s", clean_id)
    return {
        "message": f"Conversation '{clean_id}' deleted successfully.",
        "conversation_id": clean_id
    }


async def handle_chat(
    mcp_manager: MCPClientManager,
    question: str,
    conversation_id: str | None = None,
    selected_pdf: str | None = None
) -> dict:
    """Execute one chat turn via the existing MCP assistant and persist history safely."""
    if not await mcp_manager.ensure_connected() or mcp_manager.session is None:
        raise APIError(
            503,
            "MCP PDF Server is currently unavailable. Please try again shortly.",
            "MCP_UNAVAILABLE",
        )

    clean_question = question.strip()
    if not clean_question:
        raise APIError(400, "Question cannot be empty.", "VALIDATION_ERROR")

    clean_selected_pdf = (
        sanitize_pdf_filename(selected_pdf)
        if selected_pdf and selected_pdf.strip()
        else None
    )

    if conversation_id is not None:
        clean_id = validate_conversation_id(conversation_id)
        lock = get_conversation_lock(clean_id)
        async with lock:
            conversation = _load_raw_conversation_checked(clean_id)
            return await _execute_chat_turn(
                mcp_manager,
                conversation,
                clean_question,
                clean_selected_pdf
            )

    conversation = pdf_client.create_conversation()
    lock = get_conversation_lock(conversation["conversation_id"])
    async with lock:
        return await _execute_chat_turn(
            mcp_manager,
            conversation,
            clean_question,
            clean_selected_pdf
        )


async def _execute_chat_turn(
    mcp_manager: MCPClientManager,
    conversation: dict,
    question: str,
    selected_pdf: str | None = None
) -> dict:
    """Run a single isolated chat turn for a locked conversation."""
    conv_id = conversation["conversation_id"]
    logger.info("Running chat turn for conversation '%s'", conv_id)

    try:
        turn_result = await pdf_client.run_chat_turn(
            session=mcp_manager.session,
            tools=mcp_manager.tools,
            conversation=conversation,
            question=question,
            selected_pdf=selected_pdf
        )
    except pdf_client.AssistantError as exc:
        if exc.error_code == "MCP_UNAVAILABLE":
            await mcp_manager.shutdown()
        raise APIError(exc.status_code, str(exc), exc.error_code) from exc

    return {
        "conversation_id": conv_id,
        "title": turn_result.get("title", _resolve_conversation_title(conversation)),
        "pinned": turn_result.get("pinned", bool(conversation.get("pinned", False))),
        "question": question,
        "answer": turn_result["answer"],
        "pdf_files": turn_result["pdf_files"],
        "tools_used": turn_result["tools_used"],
        "sources": turn_result.get("sources", []),
        "created_at": conversation.get("created_at", ""),
        "updated_at": conversation.get("updated_at", "")
    }
