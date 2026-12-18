import hashlib
import logging
import re
from collections.abc import Iterator
from pathlib import Path

from pypdf.errors import FileNotDecryptedError, PdfReadError

from main import _open_pdf_reader

logger = logging.getLogger("pdf_reader_rag.chunking")

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def _extract_overlap_tail(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing characters snapped cleanly to a word boundary."""
    if overlap <= 0 or not text:
        return ""

    if len(text) <= overlap:
        return text.strip()

    tail = text[-overlap:]
    # Avoid starting mid-word unless there is no whitespace in the tail.
    first_space = re.search(r"\s+", tail)
    if first_space and first_space.end() < len(tail):
        tail = tail[first_space.end():]
    return tail.strip()


def _split_long_block(block: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an oversized text block into word-aligned overlapping chunks."""
    pieces: list[str] = []
    start = 0
    text_len = len(block)

    while start < text_len:
        end = min(text_len, start + chunk_size)

        if end < text_len:
            # Snap end backward to whitespace when possible to avoid splitting words.
            search_floor = start + (chunk_size // 2)
            split_at = -1
            for idx in range(end, search_floor, -1):
                if block[idx - 1].isspace():
                    split_at = idx
                    break
            if split_at > start:
                end = split_at

        piece = block[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end

        # Advance past leading whitespace and partial word at the overlap boundary.
        while next_start < text_len and block[next_start].isspace():
            next_start += 1
        if next_start > start and next_start < text_len and not block[next_start - 1].isspace():
            space_match = re.search(r"\s+", block[next_start:end])
            if space_match:
                candidate = next_start + space_match.end()
                if candidate < end:
                    next_start = candidate

        start = next_start

    return pieces


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split page text into overlapping chunks while preserving paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    if not isinstance(text, str) or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current_chunk = ""

    for paragraph in paragraphs:
        if not current_chunk:
            if len(paragraph) <= chunk_size:
                current_chunk = paragraph
            else:
                split_parts = _split_long_block(paragraph, chunk_size, chunk_overlap)
                chunks.extend(split_parts[:-1])
                current_chunk = split_parts[-1] if split_parts else ""
            continue

        combined = f"{current_chunk}\n\n{paragraph}"
        if len(combined) <= chunk_size:
            current_chunk = combined
            continue

        chunks.append(current_chunk.strip())
        overlap_tail = _extract_overlap_tail(current_chunk, chunk_overlap)
        next_block = f"{overlap_tail}\n\n{paragraph}" if overlap_tail else paragraph

        if len(next_block) <= chunk_size:
            current_chunk = next_block
        else:
            split_parts = _split_long_block(next_block, chunk_size, chunk_overlap)
            chunks.extend(split_parts[:-1])
            current_chunk = split_parts[-1] if split_parts else ""

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return [chunk for chunk in chunks if chunk.strip()]


def generate_chunk_id(filename: str, page_number: int, chunk_index: int) -> str:
    """Create a deterministic, collision-safe ID for a PDF chunk."""
    digest = hashlib.sha256(
        f"{filename}\0{page_number}\0{chunk_index}".encode("utf-8")
    ).hexdigest()[:12]
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(filename).stem)[:40] or "pdf"
    return f"{safe_stem}_p{page_number}_c{chunk_index}_{digest}"


def iter_pdf_pages(filename: str) -> Iterator[tuple[int, str]]:
    """Yield (1-based page_number, page_text) lazily so large PDFs stay memory-efficient."""
    clean_name = filename.strip() if isinstance(filename, str) else ""
    reader = _open_pdf_reader(clean_name)

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except (PdfReadError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(
            f"Could not read pages from '{clean_name}'. The PDF structure may be corrupted."
        ) from exc

    if total_pages == 0:
        raise ValueError(f"PDF '{clean_name}' contains no pages.")

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
        except Exception as exc:
            logger.warning(
                "Skipping unreadable page %d of '%s' (%s).",
                page_number,
                clean_name,
                type(exc).__name__,
            )
            continue

        if not page_text.strip():
            logger.debug("Skipping page %d of '%s' (no extractable text).", page_number, clean_name)
            continue

        yield page_number, page_text


def chunk_pdf(
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Extract a PDF page by page and return chunk dicts with metadata and deterministic IDs."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid PDF filename is required.")

    clean_name = filename.strip()
    chunks: list[dict] = []
    chunk_index = 0

    for page_number, page_text in iter_pdf_pages(clean_name):
        page_chunks = split_text_into_chunks(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_text in page_chunks:
            chunk_id = generate_chunk_id(clean_name, page_number, chunk_index)
            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "filename": clean_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "total_chunks": 0,
                },
            })
            chunk_index += 1

    total_chunks = len(chunks)
    if total_chunks == 0:
        logger.warning("No extractable text chunks produced for '%s'.", clean_name)
        return []

    for chunk in chunks:
        chunk["metadata"]["total_chunks"] = total_chunks

    logger.info("Chunked '%s' into %d chunk(s).", clean_name, total_chunks)
    return chunks
