import logging
import re
import sys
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


def _open_pdf_reader(filename: str) -> PdfReader:
    """Validate path and open a non-encrypted PdfReader safely."""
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

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        server_logger.warning("PDF not found: '%s'", clean_name)
        raise FileNotFoundError(f"PDF not found: {clean_name}")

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

if __name__ == "__main__":
    mcp.run()
