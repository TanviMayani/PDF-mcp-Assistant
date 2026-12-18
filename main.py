import logging
import re
import sys
import time
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("PDF Reader Server")

PDF_FOLDER = Path(__file__).parent / "pdfs"
MAX_EXTRACTED_CHARS = 30000

server_logger = logging.getLogger("pdf_reader_mcp_server")
server_logger.propagate = False
if not server_logger.handlers:
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    server_logger.addHandler(_stderr_handler)
    server_logger.setLevel(logging.INFO)


def _validate_pdf_filename(filename: str, require_exists: bool = True) -> tuple[str, Path]:
    """Validate a PDF filename against path traversal and resolve its path inside pdfs/."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid PDF filename is required.")

    clean_name = filename.strip()
    if (
        "\x00" in clean_name
        or ":" in clean_name
        or "/" in clean_name
        or "\\" in clean_name
        or ".." in clean_name
        or Path(clean_name).name != clean_name
    ):
        raise ValueError("Access outside the PDF folder is not allowed.")

    pdf_folder_resolved = PDF_FOLDER.resolve()
    pdf_path = (PDF_FOLDER / clean_name).resolve()

    if not pdf_path.is_relative_to(pdf_folder_resolved):
        server_logger.warning("Rejected path traversal attempt in MCP tool.")
        raise ValueError("Access outside the PDF folder is not allowed.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only '.pdf' files are supported.")

    if require_exists and not pdf_path.is_file():
        server_logger.warning("PDF not found: '%s'", clean_name)
        raise FileNotFoundError(f"PDF not found: {clean_name}")

    return clean_name, pdf_path


def _open_pdf_reader(filename: str) -> PdfReader:
    """Validate path and open a non-encrypted PdfReader safely."""
    clean_name, pdf_path = _validate_pdf_filename(filename, require_exists=True)

    try:
        reader = PdfReader(pdf_path)
    except (PdfReadError, OSError, ValueError, EOFError) as exc:
        server_logger.warning("Failed to open PDF '%s' (%s).", clean_name, type(exc).__name__)
        raise ValueError(
            f"Could not read PDF '{clean_name}'. The file may be corrupted or unsupported."
        ) from exc

    if reader.is_encrypted:
        server_logger.info("Rejected encrypted PDF read attempt for '%s'.", clean_name)
        raise ValueError("Encrypted PDFs require a password and are not supported.")

    return reader


@mcp.tool()
def extract_pdf_text(filename: str) -> str:
    """Extract all text from a digital PDF document."""

    reader = _open_pdf_reader(filename)

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except (PdfReadError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(
            f"Could not read pages from '{filename}'. The PDF structure may be corrupted."
        ) from exc

    if total_pages == 0:
        return "This PDF contains no pages."

    extracted_parts = []
    has_text = False
    total_chars = 0

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
        except Exception:
            text = ""

        if text.strip():
            has_text = True

        page_block = f"\n--- Page {page_number} ---\n{text}"
        if total_chars + len(page_block) > MAX_EXTRACTED_CHARS:
            remaining = max(0, MAX_EXTRACTED_CHARS - total_chars)
            if remaining > 0:
                extracted_parts.append(page_block[:remaining])
            extracted_parts.append(
                f"\n\n[Output truncated at {MAX_EXTRACTED_CHARS} characters. "
                "Use read_pdf_page() or search_pdf() for specific sections.]"
            )
            break

        extracted_parts.append(page_block)
        total_chars += len(page_block)

    if not has_text:
        return f"No extractable text found in '{filename}'. This PDF may contain only scanned images."

    return "".join(extracted_parts)


@mcp.tool()
def search_pdf(filename: str, keyword: str) -> str:
    """Search a PDF and return only paragraphs containing the keyword."""

    if not keyword.strip():
        raise ValueError("Keyword cannot be empty.")

    reader = _open_pdf_reader(filename)

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except (PdfReadError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(
            f"Could not read pages from '{filename}'. The PDF structure may be corrupted."
        ) from exc

    if total_pages == 0:
        return "This PDF contains no pages."

    results = []
    has_any_text = False

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
        except Exception:
            text = ""

        if text.strip():
            has_any_text = True

        # Split page text into paragraphs using blank lines
        paragraphs = re.split(r"\n\s*\n", text)

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if keyword.lower() in paragraph.lower():
                results.append(
                    f"Page {page_number}:\n{paragraph}"
                )

    if not has_any_text:
        return f"No extractable text found in '{filename}' to search."

    if not results:
        return f"No results found for '{keyword}'."

    return "\n\n".join(results)


@mcp.tool()
def get_pdf_info(filename: str) -> str:
    """Get basic information about a PDF document."""

    reader = _open_pdf_reader(filename)

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except (PdfReadError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(
            f"Could not read metadata from '{filename}'. The PDF structure may be corrupted."
        ) from exc

    if total_pages == 0:
        return "This PDF contains no pages."

    metadata = reader.metadata

    title = metadata.title if metadata and metadata.title else "Not available"
    author = metadata.author if metadata and metadata.author else "Not available"

    return (
        f"File Name: {filename}\n"
        f"Title: {title}\n"
        f"Author: {author}\n"
        f"Total Pages: {total_pages}\n"
        f"Encrypted: {reader.is_encrypted}"
    )

@mcp.tool()
def list_pdfs() -> str:
    """List all PDF files available in the PDF folder."""

    PDF_FOLDER.mkdir(exist_ok=True)

    pdf_files = sorted(
        file.name
        for file in PDF_FOLDER.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        return "No PDF documents found."

    result = "Available PDF Documents:\n\n"

    for number, filename in enumerate(pdf_files, start=1):
        result += f"{number}. {filename}\n"

    result += f"\nTotal PDFs: {len(pdf_files)}"

    return result


@mcp.tool()
def read_pdf_page(filename: str, page_number: int) -> str:
    """Extract text from a specific PDF page. Page numbers start from 1."""

    reader = _open_pdf_reader(filename)

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except (PdfReadError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(
            f"Could not read pages from '{filename}'. The PDF structure may be corrupted."
        ) from exc

    if total_pages == 0:
        raise ValueError("This PDF contains no pages.")

    if page_number < 1 or page_number > total_pages:
        raise ValueError(
            f"Invalid page number. PDF contains {total_pages} pages."
        )

    try:
        page_text = reader.pages[page_number - 1].extract_text() or ""
    except FileNotDecryptedError as exc:
        raise ValueError("Encrypted PDFs require a password and are not supported.") from exc
    except Exception as exc:
        raise ValueError(
            f"Could not extract text from page {page_number} of '{filename}'."
        ) from exc

    if not page_text.strip():
        return f"No extractable text found on page {page_number}."

    return f"Page {page_number} of {filename}:\n\n{page_text}"


def _format_rag_tool_error(
    exc: Exception,
    os_error_message: str,
    fallback_prefix: str,
) -> str:
    """Return a safe, user-friendly error message without leaking paths or secrets."""
    rag_error_names = {"EmbeddingError", "RetrievalError", "HybridSearchError"}
    if isinstance(exc, (FileNotFoundError, ValueError, RuntimeError)) or type(exc).__name__ in rag_error_names:
        return str(exc)
    if isinstance(exc, OSError):
        return os_error_message
    return f"{fallback_prefix} ({type(exc).__name__})."


@mcp.tool()
def index_pdf(filename: str) -> dict:
    """Index an existing PDF into ChromaDB for Hybrid RAG.

    Use when a PDF has not yet been indexed for Hybrid RAG or when the user
    explicitly requests indexing or refreshing a PDF index.
    Do not claim a PDF has been indexed unless indexing succeeds.
    """
    raw_name = filename.strip() if isinstance(filename, str) else ""
    safe_label = Path(raw_name).name if raw_name else ""
    clean_name = ""

    server_logger.info("MCP tool 'index_pdf' started (filename='%s')", safe_label)
    tool_start = time.perf_counter()

    try:
        clean_name, _ = _validate_pdf_filename(filename, require_exists=True)
        # Lazy import avoids a circular dependency with rag.chunking and keeps MCP startup fast.
        import_start = time.perf_counter()
        from rag.ingestion import index_pdf as rag_index_pdf
        import_ms = (time.perf_counter() - import_start) * 1000

        result = rag_index_pdf(clean_name)
        indexed_chunks = result.get("indexed_chunks", 0)
        embedding_dimensions = result.get("embedding_dimensions")
        embedding_provider = result.get("embedding_provider")
        embedding_model = result.get("embedding_model")
        collection_name = result.get("collection_name")
        used_fallback = bool(result.get("used_fallback", False))
        total_ms = (time.perf_counter() - tool_start) * 1000

        server_logger.info(
            "MCP tool 'index_pdf' completed (filename='%s', provider=%s, model=%s, "
            "collection=%s, fallback=%s, indexed_chunks=%s, dimensions=%s, import_ms=%.1f, total_ms=%.1f)",
            clean_name,
            embedding_provider,
            embedding_model,
            collection_name,
            used_fallback,
            indexed_chunks,
            embedding_dimensions,
            import_ms,
            total_ms,
        )
        return {
            "success": True,
            "status": result.get("status", "indexed"),
            "filename": result.get("filename", clean_name),
            "indexed_chunks": indexed_chunks,
            "embedding_dimensions": embedding_dimensions,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "collection_name": collection_name,
            "used_fallback": used_fallback,
            "message": (
                f"Successfully indexed '{clean_name}' into ChromaDB collection '{collection_name}' "
                f"using {embedding_provider} ({embedding_model}, {indexed_chunks} chunk(s), "
                f"{embedding_dimensions} dimensions)."
            ),
        }
    except Exception as exc:
        error_message = _format_rag_tool_error(
            exc,
            os_error_message="A filesystem error occurred while indexing the PDF.",
            fallback_prefix="Failed to index PDF",
        )
        server_logger.warning(
            "MCP tool 'index_pdf' failed (filename='%s', error_type=%s)",
            safe_label,
            type(exc).__name__,
        )
        return {
            "success": False,
            "status": "failed",
            "filename": clean_name,
            "indexed_chunks": 0,
            "embedding_dimensions": None,
            "message": error_message,
        }


@mcp.tool()
def hybrid_search_pdf(
    query: str,
    filename: str | None = None,
    top_k: int = 5,
) -> dict:
    """Retrieve relevant PDF chunks using Hybrid RAG (BM25 + semantic search + RRF).

    Use when the user asks a question about PDF content and relevant context
    should be retrieved using keyword and semantic search together.
    """
    raw_name = filename.strip() if isinstance(filename, str) else ""
    safe_label = Path(raw_name).name if raw_name else "ALL"
    safe_top_k = top_k if isinstance(top_k, int) and not isinstance(top_k, bool) else 5
    clean_filename: str | None = None

    server_logger.info(
        "MCP tool 'hybrid_search_pdf' started (filename='%s', top_k=%s)",
        safe_label,
        safe_top_k,
    )
    tool_start = time.perf_counter()

    try:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            raise ValueError("top_k must be an integer between 1 and 20.")

        if filename is not None:
            clean_filename, _ = _validate_pdf_filename(filename, require_exists=False)

        # Lazy import avoids a circular dependency with rag.chunking and keeps MCP startup fast.
        import_start = time.perf_counter()
        from rag.hybrid_search import hybrid_search as rag_hybrid_search
        import_ms = (time.perf_counter() - import_start) * 1000

        matches = rag_hybrid_search(
            query=query.strip(),
            filename=clean_filename,
            top_k=top_k,
        )

        formatted_results = [
            {
                "filename": item["filename"],
                "page_number": item["page_number"],
                "chunk_index": item["chunk_index"],
                "text": item["text"],
                "hybrid_score": item["hybrid_score"],
                "retrieval_sources": item["retrieval_sources"],
                "bm25_score": item["bm25_score"],
                "semantic_distance": item["semantic_distance"],
                "semantic_similarity": item["semantic_similarity"],
            }
            for item in matches
        ]

        total_ms = (time.perf_counter() - tool_start) * 1000
        server_logger.info(
            "MCP tool 'hybrid_search_pdf' completed (filename='%s', result_count=%d, "
            "import_ms=%.1f, total_ms=%.1f)",
            clean_filename or "ALL",
            len(formatted_results),
            import_ms,
            total_ms,
        )

        if not formatted_results:
            if clean_filename:
                empty_message = (
                    f"No relevant chunks found in '{clean_filename}'. "
                    "Verify the PDF has been indexed with index_pdf()."
                )
            else:
                empty_message = (
                    "No relevant chunks found across indexed PDFs. "
                    "Verify that PDFs have been indexed with index_pdf()."
                )
            return {
                "success": True,
                "filename": clean_filename,
                "top_k": top_k,
                "total_results": 0,
                "results": [],
                "message": empty_message,
            }

        return {
            "success": True,
            "filename": clean_filename,
            "top_k": top_k,
            "total_results": len(formatted_results),
            "results": formatted_results,
            "message": f"Retrieved {len(formatted_results)} relevant chunk(s) using hybrid search.",
        }
    except Exception as exc:
        error_message = _format_rag_tool_error(
            exc,
            os_error_message="A storage error occurred while searching indexed PDFs.",
            fallback_prefix="Hybrid search failed",
        )
        server_logger.warning(
            "MCP tool 'hybrid_search_pdf' failed (filename='%s', error_type=%s)",
            safe_label,
            type(exc).__name__,
        )
        return {
            "success": False,
            "filename": clean_filename,
            "top_k": safe_top_k,
            "total_results": 0,
            "results": [],
            "message": error_message,
        }


if __name__ == "__main__":
    _rag_logger = logging.getLogger("pdf_reader_rag")
    _rag_logger.propagate = False
    if not _rag_logger.handlers:
        _rag_stderr = logging.StreamHandler(sys.stderr)
        _rag_stderr.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        _rag_logger.addHandler(_rag_stderr)
        _rag_logger.setLevel(logging.INFO)

    # Preload RAG modules (especially rank_bm25/numpy/chromadb) on the main thread BEFORE mcp.run()
    # starts anyio's blocking stdin reader, preventing a Windows import deadlock inside tool worker threads.
    _preload_start = time.perf_counter()
    try:
        import rag.hybrid_search  # noqa: F401
        import rag.ingestion  # noqa: F401
        server_logger.info(
            "Preloaded Hybrid RAG modules in %.1fms.",
            (time.perf_counter() - _preload_start) * 1000,
        )
    except Exception as exc:
        server_logger.warning("RAG preload skipped (%s).", type(exc).__name__)

    mcp.run()
