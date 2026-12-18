# PDF Reader MCP Server & Hybrid RAG AI Assistant

A full-stack PDF document assistant built with **FastMCP**, **Hybrid RAG (BM25 + ChromaDB Semantic Search + Reciprocal Rank Fusion)**, **Ollama (local GPU primary)**, **OpenRouter (automatic fallback & cloud mode)**, **FastAPI**, and **React + Vite**. Users can upload digital PDFs, ask natural-language questions, verify exact source PDF filenames and page numbers, continue multi-turn follow-up conversations, and manage saved chat history locally using JSON files.

---

## Features

- **7 MCP PDF & Hybrid RAG Tools**: Dynamically discovers PDFs (`list_pdfs`), inspects metadata (`get_pdf_info`), reads specific pages (`read_pdf_page`), performs exact keyword matching (`search_pdf`), extracts full text (`extract_pdf_text`), indexes PDFs into ChromaDB (`index_pdf`), and runs Hybrid RAG (`hybrid_search_pdf`).
- **Auto-Discover & Active PDF Selection**: Choose a specific document in the sidebar/header to lock focus onto it, or leave **Active PDF: Auto-discover PDF** selected so the assistant inspects `list_pdfs()`, matches the relevant document automatically (or asks when multiple match equally), auto-indexes if needed, and preserves context for follow-ups.
- **Hybrid RAG (BM25 + Semantic Search + RRF)**: Splits PDFs page by page into ~800-character chunks with ~150-character overlap, stores vectors persistently in ChromaDB, combines `rank_bm25` keyword scores with cosine similarity via Reciprocal Rank Fusion (`k = 60`), and cites `[Source: <filename>, Page <page_number>]`.
- **Ollama Primary + OpenRouter Fallback**: Runs locally using Ollama (`qwen2.5:7b` for chat + `nomic-embed-text` for embeddings) with automatic fallback to OpenRouter (`openrouter/free` + `nvidia/nemotron-3.5-embed-1b:free`), switchable purely via `.env` for cloud deployment.
- **Provider-Isolated Vector Collections**: Isolates Ollama embeddings (`pdf_chunks_ollama_nomic-embed-text`, 768 dims) and OpenRouter embeddings (`pdf_chunks`, 2048 dims) in separate ChromaDB collections so incompatible vector spaces never mix.
- **Multi-Turn Follow-up & Persistent JSON History**: Preserves active PDF context and saves user-facing messages, timestamps, and deduplicated `sources` in `history/*.json` with atomic writes and `.json.bak` recovery.
- **Chat & PDF Library Management**: Auto-titles, inline rename, search, pin/unpin, delete (with ChromaDB chunk cleanup), upload progress bar, `pypdf` validation, `10 MB` upload cap, and `409` duplicate checks.
- **Hardened & Observable Backend**: Standardized `{detail, error_code}` JSON errors, path-traversal guards, restricted local CORS, security headers, and rotating logs in `logs/backend.log`.

---

## Architecture & Component Responsibilities

```text
React Frontend (localhost:5173)
  └── HTTP / JSON / Multipart (frontend/src/api/pdfAssistantApi.js)
        ↓
FastAPI Backend (127.0.0.1:8000)
  ├── backend/app.py             # Lifespan, CORS, security headers, request timing
  ├── backend/routes.py          # REST endpoints (/health, /pdfs, /chat, /conversations)
  ├── backend/services.py        # MCPClientManager, upload/delete + vector cleanup, locks
  ├── backend/schemas.py         # Pydantic request/response models
  ├── backend/errors.py          # Global handlers returning {detail, error_code}
  └── backend/logging_config.py  # Console + rotating file logs (logs/backend.log)
        ↓
Shared MCP Client & LLM Router (client.py)
  ├── Ollama /api/chat           # Primary local LLM (qwen2.5:7b) with tool calling
  ├── OpenRouter API             # Automatic fallback & cloud primary (OpenAI SDK)
  ├── MCP ClientSession          # stdio JSON-RPC client calling main.py
  └── JSON History Manager       # Atomic saves, .json.bak backup & recovery
        ↓
FastMCP PDF & RAG Server (main.py)
  ├── pypdf Tools                # Direct PDF reading/metadata/search inside pdfs/
  └── Hybrid RAG (rag/)          # Chunking, Ollama/OpenRouter embeddings, ChromaDB, BM25, RRF
```

---

## Project Folder Structure

```text
pdf-reader-mcp-server/
├── main.py                       # FastMCP PDF + Hybrid RAG Server (7 tools)
├── client.py                     # MCP client, Ollama/OpenRouter router, history + CLI
├── pyproject.toml                # Python project metadata and dependencies (uv)
├── uv.lock                       # Locked Python dependency tree
├── .python-version               # Python 3.12
├── .env                          # Local provider settings & keys (not committed)
├── .env.example                  # Documented environment variable template
├── rag/
│   ├── __init__.py               # Public RAG exports
│   ├── config.py                 # Provider settings & isolated collection naming
│   ├── vector_store.py           # Persistent ChromaDB client & collection access
│   ├── chunking.py               # Page-by-page pypdf chunking & deterministic IDs
│   ├── embeddings.py             # Ollama /api/embed + OpenRouter /embeddings
│   ├── ingestion.py              # index_pdf, reindex_pdf, reindex_all_pdfs, cleanup
│   ├── retrieval.py              # Provider-matched ChromaDB cosine semantic search
│   └── hybrid_search.py          # BM25 + semantic search + Reciprocal Rank Fusion
├── backend/
│   ├── __init__.py
│   ├── app.py                    # FastAPI app, CORS, security headers, request logging
│   ├── errors.py                 # Standardized error responses and exception handlers
│   ├── logging_config.py         # Centralized rotating file & stderr logging
│   ├── routes.py                 # FastAPI endpoints
│   ├── schemas.py                # Pydantic schemas
│   └── services.py               # Business logic, MCP lifecycle, locking, file validation
├── frontend/
│   ├── package.json
│   ├── vite.config.js            # Vite dev server on http://localhost:5173
│   ├── index.html
│   └── src/
│       ├── main.jsx              # React entry point with ErrorBoundary
│       ├── App.jsx               # Main state & orchestration
│       ├── App.css               # Responsive layout & component styles
│       ├── index.css
│       ├── api/
│       │   └── pdfAssistantApi.js
│       └── components/
│           ├── Sidebar.jsx       # PDF library, upload progress, history search/pin/rename/delete
│           ├── ChatArea.jsx      # Chat header, active PDF switcher, composer, loading state
│           ├── MessageBubble.jsx # Messages + clickable source PDF/page chips
│           ├── ConfirmDialog.jsx # Reusable delete confirmation modal
│           └── ErrorBoundary.jsx # Render fallback UI
├── chroma_db/                    # Persistent local ChromaDB vector collections
├── pdfs/                         # Uploaded/available PDF files
├── history/                      # Saved JSON conversations and .json.bak backups
└── logs/                         # Rotating backend logs (backend.log)
```

---

## Prerequisites & Installation

- **Python** `>= 3.12` and **uv**
- **Node.js** and **npm**
- **Ollama** (for local execution) with `qwen2.5:7b` and `nomic-embed-text`
- An **OpenRouter API key** (for fallback or cloud deployment)

### 1. Install Python dependencies
```powershell
Set-Location D:\pdf-reader-mcp-server
uv sync
```

### 2. Install Frontend dependencies
```powershell
Set-Location D:\pdf-reader-mcp-server\frontend
npm install
```

### 3. Pull Ollama models (if not already present)
```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

---

## Environment Configuration

Copy `.env.example` to `.env` in `D:\pdf-reader-mcp-server\.env` (never commit `.env` or expose keys):

**Local Development (Ollama primary + OpenRouter fallback):**
```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_KEEP_ALIVE=5m

EMBEDDING_PROVIDER=ollama
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_EMBEDDING_KEEP_ALIVE=1m
OLLAMA_EMBEDDING_TIMEOUT=30.0

PROVIDER_FALLBACK_ENABLED=true

OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
OPENROUTER_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b:free
OPENROUTER_EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
LOG_LEVEL=INFO
```

**Cloud Deployment (OpenRouter primary):** set `LLM_PROVIDER=openrouter`, `EMBEDDING_PROVIDER=openrouter`, `PROVIDER_FALLBACK_ENABLED=false`, and omit `OLLAMA_BASE_URL`.

---

## Running the Application

### Option A: Web Application (FastAPI + React)

1. Ensure Ollama is running (`ollama list` shows `qwen2.5:7b` and `nomic-embed-text`). If models are in a custom directory (`D:\ollama_models`), ensure `$env:OLLAMA_MODELS = "D:\ollama_models"` is set before starting Ollama.
2. **Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`):**
   ```powershell
   Set-Location D:\pdf-reader-mcp-server
   uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```
3. **Terminal 2 — Start React Frontend (`http://localhost:5173`):**
   ```powershell
   Set-Location D:\pdf-reader-mcp-server\frontend
   npm run dev
   ```
4. Open `http://localhost:5173` in your browser. Interactive API docs are at `http://127.0.0.1:8000/docs`.

### Option B: Terminal MCP Client

```powershell
Set-Location D:\pdf-reader-mcp-server
uv run python client.py
```

---

## FastAPI Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns backend status (`ok` / `degraded`), `mcp_connected`, and loaded MCP tools |
| `GET` | `/pdfs` | Lists available `.pdf` files in `pdfs/` with sizes |
| `POST` | `/pdfs/upload` | Validates (`.pdf`, header, `pypdf` parse, max 10 MB, `409` on duplicate) and stores PDF |
| `DELETE` | `/pdfs/{filename}` | Deletes a PDF inside `pdfs/` and cleans its chunks from ChromaDB (`404` if missing) |
| `POST` | `/chat` | Sends `{question, conversation_id?, selected_pdf?}` and returns answer + `sources` |
| `GET` | `/conversations` | Lists conversation summaries (optional `?q=` search), pinned first then latest activity |
| `GET` | `/conversations/{conversation_id}` | Retrieves full user-facing conversation messages and sources |
| `PATCH` | `/conversations/{conversation_id}` | Renames conversation title (1–80 chars) without modifying messages |
| `PATCH` | `/conversations/{conversation_id}/pin` | Pins or unpins a conversation (`{"pinned": true|false}`) |
| `DELETE` | `/conversations/{conversation_id}` | Deletes conversation `.json`, `.json.bak`, and temp files inside `history/` |

---

## Available MCP Tools (`main.py`)

| Tool | Purpose |
|------|---------|
| `list_pdfs()` | Lists all `.pdf` files inside `pdfs/` |
| `get_pdf_info(filename)` | Returns title, author, total page count, and encryption status |
| `read_pdf_page(filename, page_number)` | Extracts text for a specific 1-based page number |
| `search_pdf(filename, keyword)` | Case-insensitive exact paragraph keyword search |
| `extract_pdf_text(filename)` | Extracts text across pages (truncated cleanly at 30,000 characters) |
| `index_pdf(filename)` | Chunks a PDF, generates embeddings, and upserts into the active ChromaDB collection |
| `hybrid_search_pdf(query, filename=None, top_k=5)` | Retrieves top chunks using BM25 + semantic search + Reciprocal Rank Fusion |

---

## Known Limitations

- **No OCR**: Only digital PDFs with extractable text are supported; image-only scanned PDFs return empty extraction notices.
- **Encrypted PDFs**: Password-protected PDFs can be uploaded but cannot be read or indexed.
- **In-Memory BM25**: BM25 loads stored chunks from the active ChromaDB collection per query; ideal for small-to-medium local PDF collections.
- **Single-Worker Locking**: Per-conversation `asyncio.Lock` coordinates concurrent writes within a single Uvicorn process.
- **No Authentication**: Built for local single-user use (`localhost:5173` / `127.0.0.1:8000`).
