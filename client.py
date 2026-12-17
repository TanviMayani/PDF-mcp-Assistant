
import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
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

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger("pdf_reader_client")
history_logger = logging.getLogger("pdf_reader_client.history")
openrouter_logger = logging.getLogger("pdf_reader_client.openrouter")
mcp_logger = logging.getLogger("pdf_reader_client.mcp")

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

ai = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    timeout=45.0,
    max_retries=1
)


SYSTEM_PROMPT = (
    "You are a reliable PDF document assistant.\n"
    "Tool selection guide:\n"
    "- list_pdfs(): Use to discover available PDFs or verify whether a requested filename exists.\n"
    "- get_pdf_info(filename): Use for metadata questions (title, author, total pages, encryption).\n"
    "- read_pdf_page(filename, page_number): Use for specific page requests (e.g., 'read page 1').\n"
    "- search_pdf(filename, keyword): Use for exact keyword searches within a PDF.\n"
    "- extract_pdf_text(filename): Use only when broader full-document content or a complete summary is needed (avoid repeating full extraction on large PDFs when search_pdf or read_pdf_page suffices).\n"
    "\nRules:\n"
    "1. Never assume a default PDF filename.\n"
    "2. EXPLICIT FILENAME: If the user names a PDF, verify it exists with list_pdfs() first "
    "(unless already verified in this conversation). If not found, explain clearly and list available PDFs.\n"
    "3. NO FILENAME PROVIDED: For a new topic with no active PDF, call list_pdfs() first, then inspect candidate PDFs "
    "consistently using get_pdf_info() and read_pdf_page(filename, 1) (or the same search_pdf() keyword) "
    "rather than relying only on filenames.\n"
    "4. MULTIPLE RELEVANT PDFS: If two or more PDFs match equally, list them with a brief summary and ask the user "
    "which one to use before answering.\n"
    "5. FOLLOW-UP QUESTIONS: Reuse the previously selected or clarified PDF when the user refers to it "
    "(e.g., 'it', 'that PDF', 'its second module', 'explain more', 'read page 2'). Ask for clarification if unclear.\n"
    "6. Never repeat the exact same tool call if you already received its result in this turn.\n"
    "7. Never invent information not in the PDF. Include the PDF filename and page numbers whenever available."
)

MAX_TURNS = 6
MAX_TOOL_ROUNDS = 8
MAX_TITLE_LENGTH = 80
HISTORY_DIR = Path(__file__).parent / "history"


def current_timestamp() -> str:
    """Return the current local timestamp as an ISO-8601 string."""
    return datetime.now().isoformat(timespec="seconds")


def generate_conversation_title(question: str, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Create a concise 3-7 word title from the first user question without calling an LLM."""
    normalized = " ".join(question.split()).strip(" ?!.,:;\"'")
    if not normalized:
        return "Untitled Conversation"

    words = normalized.split()
    if len(words) > 6:
        title = " ".join(words[:6])
    else:
        title = " ".join(words)

    title = title.strip(" ?!.,:;\"'") or "Untitled Conversation"

    if len(title) > max_length:
        title = title[: max_length - 3].rstrip() + "..."

    return title


def create_conversation() -> dict:
    """Create a new conversation record with a unique ID."""
    now = current_timestamp()
    conv_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    history_logger.info("Created new conversation '%s'", conv_id)
    return {
        "conversation_id": conv_id,
        "title": "",
        "pinned": False,
        "created_at": now,
        "updated_at": now,
        "pdf_files": [],
        "messages": []
    }


SAFE_CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _is_valid_iso_timestamp(value: object) -> bool:
    """Return True if value is a non-empty valid ISO-8601 timestamp string."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


def _validate_and_normalize_conversation(
    data: object,
    expected_id: str | None = None
) -> dict | None:
    """Validate conversation dictionary structure and normalize optional fields."""
    if not isinstance(data, dict):
        return None

    conv_id = data.get("conversation_id")
    if not isinstance(conv_id, str) or not SAFE_CONV_ID_RE.fullmatch(conv_id.strip()):
        return None
    conv_id = conv_id.strip()

    if expected_id is not None and conv_id != expected_id:
        return None

    created_at = data.get("created_at")
    if not _is_valid_iso_timestamp(created_at):
        return None

    raw_updated = data.get("updated_at")
    if raw_updated is None or raw_updated == "":
        updated_at = created_at
    elif _is_valid_iso_timestamp(raw_updated):
        updated_at = raw_updated
    else:
        return None

    saved_messages = data.get("messages")
    pdf_files = data.get("pdf_files", [])
    if not isinstance(saved_messages, list) or not isinstance(pdf_files, list):
        return None

    if not all(isinstance(name, str) and name.strip() for name in pdf_files):
        return None

    valid_messages = []
    for msg in saved_messages:
        if not isinstance(msg, dict):
            return None
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            return None

        msg_ts = msg.get("timestamp", "")
        if msg_ts != "" and not _is_valid_iso_timestamp(msg_ts):
            return None

        item = {
            "role": role,
            "content": content,
            "timestamp": msg_ts if isinstance(msg_ts, str) else ""
        }

        if "sources" in msg and msg["sources"] is not None:
            raw_sources = msg["sources"]
            if not isinstance(raw_sources, list):
                return None
            clean_sources = []
            for src in raw_sources:
                if not isinstance(src, dict) or not isinstance(src.get("filename"), str):
                    return None
                raw_pages = src.get("pages", [])
                if not isinstance(raw_pages, list):
                    return None
                pages = [
                    p for p in raw_pages
                    if isinstance(p, int) and not isinstance(p, bool) and p >= 1
                ]
                clean_sources.append({
                    "filename": src["filename"],
                    "pages": sorted(set(pages))
                })
            if clean_sources:
                item["sources"] = clean_sources

        valid_messages.append(item)

    raw_title = data.get("title", "")
    clean_title = (
        " ".join(raw_title.split())[:MAX_TITLE_LENGTH]
        if isinstance(raw_title, str)
        else ""
    )

    raw_pinned = data.get("pinned", False)
    is_pinned = raw_pinned if isinstance(raw_pinned, bool) else False

    return {
        "conversation_id": conv_id,
        "title": clean_title,
        "pinned": is_pinned,
        "created_at": created_at,
        "updated_at": updated_at,
        "pdf_files": list(pdf_files),
        "messages": valid_messages
    }


def _read_and_validate_file(file_path: Path, expected_id: str | None = None) -> tuple[dict | None, str]:
    """Read a JSON file and validate its schema. Returns (conversation, status)."""
    if not file_path.is_file():
        return None, "not_found"

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        history_logger.warning(
            "Corrupted or unreadable history file '%s' (%s).",
            file_path.name,
            type(exc).__name__
        )
        return None, "corrupted"

    validated = _validate_and_normalize_conversation(data, expected_id=expected_id)
    if validated is None:
        history_logger.warning("Invalid conversation structure in '%s'.", file_path.name)
        return None, "corrupted"

    return validated, "ok"


def get_backup_path(file_path: Path) -> Path:
    """Return the backup path (<id>.json.bak) for a conversation JSON path."""
    return file_path.with_name(f"{file_path.name}.bak")


def load_conversation_with_status(
    file_path: Path,
    expected_id: str | None = None
) -> tuple[dict | None, str]:
    """Load a conversation JSON file, falling back safely to its valid backup if corrupted."""
    target_id = expected_id or (file_path.stem if file_path.suffix == ".json" else None)
    conv, status = _read_and_validate_file(file_path, expected_id=target_id)
    if conv is not None:
        history_logger.debug(
            "Loaded conversation '%s' (messages=%d)",
            conv["conversation_id"],
            len(conv["messages"]),
        )
        return conv, "ok"

    backup_path = get_backup_path(file_path)
    if backup_path.is_file():
        backup_conv, backup_status = _read_and_validate_file(backup_path, expected_id=target_id)
        if backup_conv is not None:
            history_logger.info(
                "Recovered conversation '%s' from backup after '%s' state.",
                target_id or file_path.stem,
                status
            )
            return backup_conv, "recovered"
        history_logger.error(
            "Backup recovery failed for conversation '%s' (backup status: %s).",
            target_id or file_path.stem,
            backup_status
        )
        return None, "corrupted"

    return None, status


def load_conversation(file_path: Path) -> dict | None:
    """Load and validate a saved conversation JSON file safely (with backup recovery)."""
    conv, _ = load_conversation_with_status(file_path)
    return conv


def list_conversations() -> list[dict]:
    """Return all valid (or backup-recovered) conversations, pinned first then newest activity."""
    HISTORY_DIR.mkdir(exist_ok=True)
    conversations = []
    seen_ids = set()

    for file_path in HISTORY_DIR.glob("*.json"):
        conv, _ = load_conversation_with_status(file_path, expected_id=file_path.stem)
        if conv is not None and conv["conversation_id"] not in seen_ids:
            seen_ids.add(conv["conversation_id"])
            conversations.append(conv)

    # Also recover orphaned conversations whose primary .json is missing while a valid .json.bak exists.
    for backup_path in HISTORY_DIR.glob("*.json.bak"):
        conv_id = backup_path.name[:-len(".json.bak")]
        if conv_id in seen_ids or not SAFE_CONV_ID_RE.fullmatch(conv_id):
            continue
        backup_conv, _ = _read_and_validate_file(backup_path, expected_id=conv_id)
        if backup_conv is not None:
            history_logger.info("Recovered orphaned conversation '%s' from backup.", conv_id)
            seen_ids.add(conv_id)
            conversations.append(backup_conv)

    conversations.sort(
        key=lambda c: (
            bool(c.get("pinned", False)),
            c.get("updated_at") or c.get("created_at") or ""
        ),
        reverse=True
    )
    return conversations


def _atomic_write_text(target_path: Path, text: str, temp_prefix: str) -> None:
    """Write text to a unique temp file, flush, fsync, close, and atomically replace target_path."""
    HISTORY_DIR.mkdir(exist_ok=True)
    tmp_path = HISTORY_DIR / f".{temp_prefix}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def save_conversation(
    conversation: dict,
    raise_on_error: bool = False,
    update_timestamp: bool = True
) -> None:
    """Atomically save conversation history to JSON after backing up the last valid version."""
    HISTORY_DIR.mkdir(exist_ok=True)
    if update_timestamp or not conversation.get("updated_at"):
        conversation["updated_at"] = current_timestamp()

    validated = _validate_and_normalize_conversation(conversation)
    if validated is None:
        history_logger.error("Refused to save invalid conversation payload.")
        if raise_on_error:
            raise ValueError("Conversation data failed validation before saving.")
        return

    conv_id = validated["conversation_id"]
    file_path = HISTORY_DIR / f"{conv_id}.json"
    backup_path = get_backup_path(file_path)
    backup_updated = False

    try:
        # Back up the existing file only if it currently passes validation.
        if file_path.is_file():
            existing_valid, _ = _read_and_validate_file(file_path, expected_id=conv_id)
            if existing_valid is not None:
                existing_text = json.dumps(existing_valid, indent=2, ensure_ascii=False)
                _atomic_write_text(backup_path, existing_text, f"{conv_id}.bak")
                backup_updated = True

        payload_text = json.dumps(validated, indent=2, ensure_ascii=False)
        _atomic_write_text(file_path, payload_text, conv_id)
        history_logger.debug(
            "Saved conversation '%s' (messages=%d, backup_updated=%s)",
            conv_id,
            len(validated["messages"]),
            backup_updated,
        )
    except OSError as exc:
        history_logger.error(
            "Could not save conversation history '%s': %s",
            conv_id,
            type(exc).__name__
        )
        if raise_on_error:
            raise


def print_conversations_menu(conversations: list[dict]) -> None:
    """Display saved conversations so the user can choose one."""
    print("\nPrevious Conversations:")
    for index, conv in enumerate(conversations, start=1):
        pdfs = ", ".join(conv["pdf_files"]) if conv["pdf_files"] else "None"
        preview = "No messages yet"
        for msg in conv["messages"]:
            if msg["role"] == "user":
                text = msg["content"].replace("\n", " ").strip()
                preview = text[:55] + ("..." if len(text) > 55 else "")
                break

        label = conv.get("title") or preview
        print(
            f"  {index}. [{conv['conversation_id']}] "
            f"Updated: {conv.get('updated_at', 'unknown')} | "
            f"PDFs: {pdfs} | \"{label}\""
        )


def select_initial_conversation() -> dict:
    """Prompt the user to start a new conversation or continue an existing one."""
    conversations = list_conversations()
    if not conversations:
        conv = create_conversation()
        print(f"\nStarted new conversation: {conv['conversation_id']}")
        return conv

    print_conversations_menu(conversations)
    print("\nEnter a number to continue a conversation, or press Enter for a new one.")

    while True:
        try:
            choice = input("Select conversation (Enter = new): ").strip()
        except (EOFError, KeyboardInterrupt):
            conv = create_conversation()
            print(f"\nStarted new conversation: {conv['conversation_id']}")
            return conv

        if not choice or choice.lower() in {"n", "new"}:
            conv = create_conversation()
            print(f"Started new conversation: {conv['conversation_id']}")
            return conv

        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(conversations):
                selected = conversations[idx]
                file_path = HISTORY_DIR / f"{selected['conversation_id']}.json"
                reloaded = load_conversation(file_path)
                if reloaded is not None:
                    print(f"Continuing conversation: {reloaded['conversation_id']}")
                    return reloaded
                print("That conversation could not be loaded. Please choose another or press Enter for new.")
                continue

        print("Invalid selection. Enter a listed number or press Enter for a new conversation.")


def build_llm_messages(conversation: dict) -> list[dict]:
    """Build runtime LLM messages from saved user-facing messages (excluding tool calls)."""
    llm_messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    if conversation["pdf_files"]:
        llm_messages.append({
            "role": "system",
            "content": (
                "Previously referenced PDFs in this conversation: "
                + ", ".join(conversation["pdf_files"])
                + "."
            )
        })

    for msg in conversation["messages"]:
        llm_messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    trim_old_turns(llm_messages)
    return llm_messages


def print_recent_messages(conversation: dict, limit: int = 4) -> None:
    """Show the most recent saved messages when resuming a conversation."""
    recent = conversation["messages"][-limit:]
    if not recent:
        return

    print("\n--- Recent Conversation History ---")
    for msg in recent:
        label = "You" if msg["role"] == "user" else "AI"
        print(f"{label}: {msg['content']}")
    print("-----------------------------------")


def trim_old_turns(messages: list[dict], max_turns: int = MAX_TURNS) -> None:
    """Keep the system messages and at most max_turns recent user turns for token efficiency."""
    user_indices = [i for i, msg in enumerate(messages) if msg.get("role") == "user"]
    if len(user_indices) > max_turns:
        first_user = user_indices[0]
        cutoff = user_indices[-max_turns]
        del messages[first_user:cutoff]


def validate_tool_call(
    tool_name: str,
    raw_arguments: str | None,
    valid_tools: set[str]
) -> tuple[dict | None, str | None]:
    """Validate tool name, JSON parsing, and basic tool arguments before calling MCP."""
    if tool_name not in valid_tools:
        available = ", ".join(sorted(valid_tools))
        return None, f"Error: Unknown tool '{tool_name}'. Available tools: {available}."

    raw_text = raw_arguments if raw_arguments and raw_arguments.strip() else "{}"
    try:
        arguments = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"Error: Malformed JSON arguments for '{tool_name}': {exc}"

    if not isinstance(arguments, dict):
        return None, f"Error: Arguments for '{tool_name}' must be a JSON object."

    if tool_name in {"get_pdf_info", "extract_pdf_text", "read_pdf_page", "search_pdf"}:
        filename = arguments.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            return None, f"Error: '{tool_name}' requires a non-empty 'filename' string."
        clean_name = filename.strip()
        if (
            len(clean_name) > 150
            or "\x00" in clean_name
            or ":" in clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or ".." in clean_name
            or Path(clean_name).name != clean_name
            or not clean_name.lower().endswith(".pdf")
        ):
            return None, f"Error: '{tool_name}' received an unsafe or invalid PDF filename."
        arguments["filename"] = clean_name

    if tool_name == "read_pdf_page":
        page_number = arguments.get("page_number")
        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            return None, "Error: 'read_pdf_page' requires 'page_number' as a positive integer (>= 1)."

    if tool_name == "search_pdf":
        keyword = arguments.get("keyword")
        if not isinstance(keyword, str) or not keyword.strip():
            return None, "Error: 'search_pdf' requires a non-empty 'keyword' string."
        if len(keyword.strip()) > 200:
            return None, "Error: 'search_pdf' keyword must be 200 characters or fewer."

    return arguments, None


class AssistantError(Exception):
    """Friendly error raised when an AI turn cannot complete."""

    def __init__(self, message: str, status_code: int = 500, error_code: str = "ASSISTANT_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


def format_ai_error(exc: Exception) -> tuple[str, int, str]:
    """Return a clear, beginner-friendly error message, HTTP status, and error code without exposing secrets."""
    if isinstance(exc, AuthenticationError):
        return (
            "AI service authentication failed. Please verify OPENROUTER_API_KEY in your configuration.",
            502,
            "AI_AUTH_ERROR",
        )
    if isinstance(exc, PermissionDeniedError):
        return (
            "AI service access was denied (403 Forbidden). Please check API permissions or model access.",
            502,
            "AI_AUTH_ERROR",
        )
    if isinstance(exc, RateLimitError):
        return (
            "OpenRouter rate limit reached. Please wait a moment and try again.",
            429,
            "RATE_LIMIT_EXCEEDED",
        )
    if isinstance(exc, APITimeoutError):
        return (
            "The AI service timed out while processing your request. Please try again.",
            504,
            "AI_TIMEOUT",
        )
    if isinstance(exc, APIConnectionError):
        return (
            "Could not connect to the OpenRouter AI service. Please check your internet connection.",
            502,
            "AI_SERVICE_UNAVAILABLE",
        )
    if isinstance(exc, (NotFoundError, BadRequestError)):
        return (
            "The configured AI model is unavailable or rejected the request.",
            502,
            "AI_BAD_RESPONSE",
        )
    if isinstance(exc, APIStatusError):
        upstream_status = getattr(exc, "status_code", None)
        if upstream_status == 429:
            return (
                "OpenRouter rate limit reached. Please wait a moment and try again.",
                429,
                "RATE_LIMIT_EXCEEDED",
            )
        if upstream_status in {401, 403}:
            return (
                "AI service authentication failed. Please check API credentials.",
                502,
                "AI_AUTH_ERROR",
            )
        return (
            "The AI service returned an unexpected upstream error. Please try again.",
            502,
            "AI_SERVICE_UNAVAILABLE",
        )
    return (
        f"AI request failed ({type(exc).__name__}). Please try again.",
        502,
        "AI_SERVICE_UNAVAILABLE",
    )


def _extract_tool_result_text(result: object) -> str:
    """Safely extract text from an MCP tool result object."""
    if result is None:
        return ""
    content = getattr(result, "content", None)
    if not isinstance(content, (list, tuple)):
        return ""
    parts = [
        item.text
        for item in content
        if hasattr(item, "text") and isinstance(item.text, str)
    ]
    return "\n".join(parts)


def _extract_pages_from_tool_result(tool_name: str, arguments: dict, tool_result: str) -> list[int]:
    """Extract only real page numbers observed from a successful MCP tool call."""
    if tool_name == "read_pdf_page":
        page_num = arguments.get("page_number")
        if isinstance(page_num, int) and not isinstance(page_num, bool) and page_num >= 1:
            return [page_num]

    if tool_name == "search_pdf":
        matches = re.findall(r"^Page\s+(\d+):", tool_result, flags=re.MULTILINE)
        return sorted({int(p) for p in matches if int(p) >= 1})

    if tool_name == "extract_pdf_text":
        matches = re.findall(r"^---\s*Page\s+(\d+)\s*---$", tool_result, flags=re.MULTILINE)
        return sorted({int(p) for p in matches if int(p) >= 1})

    return []


async def collect_mcp_tools(session: ClientSession) -> list[dict]:
    """Fetch MCP tools from an initialized session and convert them to OpenAI tool format."""
    mcp_tools = await session.list_tools()
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema
            }
        }
        for tool in mcp_tools.tools
    ]


async def run_chat_turn(
    session: ClientSession,
    tools: list[dict],
    conversation: dict,
    question: str,
    selected_pdf: str | None = None
) -> dict:
    """Run one user turn with MCP tool calling, update conversation history, and return result."""
    clean_question = question.strip()
    if not clean_question:
        raise AssistantError("Question cannot be empty.", status_code=400, error_code="VALIDATION_ERROR")

    messages = build_llm_messages(conversation)
    if selected_pdf:
        insert_at = next(
            (i for i, msg in enumerate(messages) if msg.get("role") == "user"),
            len(messages)
        )
        messages.insert(insert_at, {
            "role": "system",
            "content": (
                f"The user selected '{selected_pdf}' in the interface for this question. "
                f"Verify '{selected_pdf}' exists with list_pdfs() if not yet verified, and focus on it "
                "unless the question explicitly names a different PDF."
            )
        })

    user_timestamp = current_timestamp()
    messages.append({
        "role": "user",
        "content": clean_question
    })
    trim_old_turns(messages)

    turn_pdfs = []
    turn_sources: dict[str, set[int]] = {}
    tools_used = []
    seen_calls = set()
    valid_tools = {t["function"]["name"] for t in tools}

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):

        openrouter_logger.info(
            "OpenRouter request started (round=%d/%d, model=%s, message_count=%d)",
            round_num,
            MAX_TOOL_ROUNDS,
            MODEL,
            len(messages),
        )
        ai_start = time.perf_counter()

        try:
            response = await asyncio.to_thread(
                ai.chat.completions.create,
                model=MODEL,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                max_tokens=1500
            )
        except Exception as exc:
            ai_duration_ms = (time.perf_counter() - ai_start) * 1000
            error_message, status_code, error_code = format_ai_error(exc)
            upstream_status = getattr(exc, "status_code", "none")
            openrouter_logger.warning(
                "OpenRouter request failed (round=%d/%d, duration_ms=%.1f, error_type=%s, upstream_status=%s, error_code=%s)",
                round_num,
                MAX_TOOL_ROUNDS,
                ai_duration_ms,
                type(exc).__name__,
                upstream_status,
                error_code,
            )
            raise AssistantError(error_message, status_code=status_code, error_code=error_code) from exc

        ai_duration_ms = (time.perf_counter() - ai_start) * 1000
        choices = getattr(response, "choices", None)
        if not choices or not getattr(choices[0], "message", None):
            openrouter_logger.warning(
                "OpenRouter returned invalid or empty choices (round=%d/%d, duration_ms=%.1f)",
                round_num,
                MAX_TOOL_ROUNDS,
                ai_duration_ms,
            )
            raise AssistantError(
                "Received an invalid or empty response from the AI service. Please try again.",
                status_code=502,
                error_code="AI_BAD_RESPONSE",
            )

        message = choices[0].message
        tool_call_list = getattr(message, "tool_calls", None) or []
        openrouter_logger.info(
            "OpenRouter request succeeded (round=%d/%d, duration_ms=%.1f, tool_calls=%d)",
            round_num,
            MAX_TOOL_ROUNDS,
            ai_duration_ms,
            len(tool_call_list),
        )
        messages.append(message.model_dump(exclude_none=True))

        if tool_call_list:

            for tool_call in tool_call_list:
                tool_call_id = getattr(tool_call, "id", None)
                tool_fn = getattr(tool_call, "function", None)
                if not tool_call_id or not tool_fn or not getattr(tool_fn, "name", None):
                    openrouter_logger.warning("Received malformed tool_call payload from AI model.")
                    raise AssistantError(
                        "The AI model returned an invalid tool call format. Please try again.",
                        status_code=502,
                        error_code="AI_BAD_RESPONSE",
                    )

                tool_name = tool_fn.name
                arguments, validation_error = validate_tool_call(
                    tool_name,
                    getattr(tool_fn, "arguments", None),
                    valid_tools
                )

                if validation_error:
                    mcp_logger.warning(
                        "Blocked invalid tool call '%s' (%s)",
                        tool_name,
                        validation_error,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": validation_error
                    })
                    continue

                call_key = (tool_name, json.dumps(arguments, sort_keys=True))
                if call_key in seen_calls:
                    tool_result = (
                        f"Duplicate tool call skipped: '{tool_name}' was already called "
                        f"with {arguments} in this turn. Use the previous result or answer the user."
                    )
                    mcp_logger.debug("Skipped duplicate MCP tool call '%s'", tool_name)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_result
                    })
                    continue

                seen_calls.add(call_key)
                mcp_logger.debug(
                    "Executing MCP tool '%s' (arg_keys=%s)",
                    tool_name,
                    list(arguments.keys()),
                )
                tool_start = time.perf_counter()

                try:
                    result = await asyncio.wait_for(
                        session.call_tool(tool_name, arguments),
                        timeout=30.0
                    )
                    tool_duration_ms = (time.perf_counter() - tool_start) * 1000
                    tool_result = _extract_tool_result_text(result)

                    if getattr(result, "isError", False):
                        if not tool_result:
                            tool_result = f"Tool '{tool_name}' reported an execution error."
                        mcp_logger.warning(
                            "MCP tool '%s' failed (duration_ms=%.1f, result_chars=%d)",
                            tool_name,
                            tool_duration_ms,
                            len(tool_result),
                        )
                    else:
                        mcp_logger.info(
                            "MCP tool '%s' succeeded (duration_ms=%.1f, result_chars=%d)",
                            tool_name,
                            tool_duration_ms,
                            len(tool_result),
                        )
                        if tool_name not in tools_used:
                            tools_used.append(tool_name)
                        filename = arguments.get("filename")
                        if isinstance(filename, str) and filename:
                            if filename not in turn_pdfs:
                                turn_pdfs.append(filename)
                            if filename not in turn_sources:
                                turn_sources[filename] = set()
                            turn_sources[filename].update(
                                _extract_pages_from_tool_result(tool_name, arguments, tool_result)
                            )

                except TimeoutError as exc:
                    tool_duration_ms = (time.perf_counter() - tool_start) * 1000
                    tool_result = f"Tool '{tool_name}' timed out after 30 seconds."
                    mcp_logger.warning(
                        "MCP tool '%s' timed out (duration_ms=%.1f, error_type=%s)",
                        tool_name,
                        tool_duration_ms,
                        type(exc).__name__,
                    )
                except (EOFError, ConnectionError, BrokenPipeError) as exc:
                    tool_duration_ms = (time.perf_counter() - tool_start) * 1000
                    mcp_logger.error(
                        "Lost MCP server connection during '%s' (duration_ms=%.1f, error_type=%s)",
                        tool_name,
                        tool_duration_ms,
                        type(exc).__name__,
                    )
                    raise AssistantError(
                        "Lost connection to the PDF Reader MCP server. Please try again.",
                        status_code=503,
                        error_code="MCP_UNAVAILABLE",
                    ) from exc
                except Exception as exc:
                    tool_duration_ms = (time.perf_counter() - tool_start) * 1000
                    exc_name = type(exc).__name__
                    if "ClosedResourceError" in exc_name or "BrokenResourceError" in exc_name:
                        mcp_logger.error(
                            "MCP stream closed during '%s' (duration_ms=%.1f, error_type=%s)",
                            tool_name,
                            tool_duration_ms,
                            exc_name,
                        )
                        raise AssistantError(
                            "Lost connection to the PDF Reader MCP server. Please try again.",
                            status_code=503,
                            error_code="MCP_UNAVAILABLE",
                        ) from exc
                    tool_result = f"Tool execution error for '{tool_name}': {exc_name}."
                    mcp_logger.warning(
                        "MCP tool '%s' raised %s (duration_ms=%.1f)",
                        tool_name,
                        exc_name,
                        tool_duration_ms,
                    )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": tool_result
                })

        else:
            raw_content = getattr(message, "content", None)
            if raw_content is not None and not isinstance(raw_content, str):
                openrouter_logger.warning(
                    "OpenRouter message content had unexpected type: %s",
                    type(raw_content).__name__,
                )
                raise AssistantError(
                    "The AI service returned a malformed response. Please try again.",
                    status_code=502,
                    error_code="AI_BAD_RESPONSE",
                )

            answer = (raw_content or "").strip() or "No text response received."
            sources_list = [
                {
                    "filename": pdf_name,
                    "pages": sorted(turn_sources.get(pdf_name, set()))
                }
                for pdf_name in turn_pdfs
            ]

            user_entry = {
                "role": "user",
                "content": clean_question,
                "timestamp": user_timestamp
            }
            assistant_entry = {
                "role": "assistant",
                "content": answer,
                "timestamp": current_timestamp()
            }
            if sources_list:
                assistant_entry["sources"] = sources_list

            prev_len = len(conversation["messages"])
            prev_title = conversation.get("title", "")
            prev_pdfs = list(conversation["pdf_files"])

            conversation["messages"].append(user_entry)
            conversation["messages"].append(assistant_entry)
            if not prev_title:
                conversation["title"] = generate_conversation_title(clean_question)
            for pdf_name in turn_pdfs:
                if pdf_name not in conversation["pdf_files"]:
                    conversation["pdf_files"].append(pdf_name)

            try:
                save_conversation(conversation, raise_on_error=True)
            except (OSError, ValueError) as exc:
                del conversation["messages"][prev_len:]
                conversation["title"] = prev_title
                conversation["pdf_files"] = prev_pdfs
                raise AssistantError(
                    "Could not save conversation history to disk.",
                    status_code=500,
                    error_code="STORAGE_ERROR",
                ) from exc

            return {
                "answer": answer,
                "title": conversation.get("title", ""),
                "pinned": bool(conversation.get("pinned", False)),
                "pdf_files": list(conversation["pdf_files"]),
                "tools_used": tools_used,
                "sources": sources_list
            }

    raise AssistantError(
        f"Stopped after reaching the maximum number of tool-calling rounds ({MAX_TOOL_ROUNDS}). "
        "Please try a more specific question or filename.",
        status_code=504,
        error_code="TOOL_LOOP_LIMIT",
    )


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["main.py"],
        cwd=str(Path(__file__).parent)
    )

    print("Connecting to PDF Reader MCP Server...")

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            await session.initialize()

            print("PDF Reader MCP Server connected!")

            tools = await collect_mcp_tools(session)

            print("\nAvailable PDF Tools:")
            for tool in tools:
                print("-", tool["function"]["name"])

            conversation = select_initial_conversation()
            print_recent_messages(conversation)

            print(
                "\nCommands: '/history' to list/switch conversations, "
                "'/new' for a new conversation, 'exit' or 'quit' to stop."
            )

            while True:
                try:
                    question = input("\nAsk something about your PDFs: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break

                if not question:
                    continue

                if question.lower() in {"exit", "quit"}:
                    print("Goodbye!")
                    break

                if question.lower() == "/new":
                    conversation = create_conversation()
                    print(f"Started new conversation: {conversation['conversation_id']}")
                    continue

                if question.lower() == "/history":
                    conversations = list_conversations()
                    if not conversations:
                        print("No saved conversations found.")
                        continue

                    print_conversations_menu(conversations)
                    try:
                        selection = input(
                            "Enter number to switch (or press Enter to stay on current): "
                        ).strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nGoodbye!")
                        break

                    if not selection:
                        continue

                    if selection.isdigit():
                        idx = int(selection) - 1
                        if 0 <= idx < len(conversations):
                            chosen = conversations[idx]
                            reloaded = load_conversation(
                                HISTORY_DIR / f"{chosen['conversation_id']}.json"
                            )
                            if reloaded is not None:
                                conversation = reloaded
                                print(f"Switched to conversation: {conversation['conversation_id']}")
                                print_recent_messages(conversation)
                                continue

                    print("Invalid selection. Staying on current conversation.")
                    continue

                try:
                    turn_result = await run_chat_turn(
                        session=session,
                        tools=tools,
                        conversation=conversation,
                        question=question
                    )
                    print("\nAI Answer:")
                    print(turn_result["answer"])
                except AssistantError as exc:
                    print(f"\nError: {exc}")


if __name__ == "__main__":
    logging.raiseExceptions = False
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    asyncio.run(main())
