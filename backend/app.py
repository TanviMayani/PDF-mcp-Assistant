import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.errors import register_exception_handlers
from backend.logging_config import setup_logging
from backend.routes import router
from backend.services import MCPClientManager

setup_logging()
http_logger = logging.getLogger("pdf_reader_api.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the MCP server subprocess lifecycle for the FastAPI application."""
    mcp_manager = MCPClientManager()
    await mcp_manager.startup()
    app.state.mcp_manager = mcp_manager
    try:
        yield
    finally:
        await mcp_manager.shutdown()


app = FastAPI(
    title="PDF Reader MCP API",
    description="FastAPI backend integrating the PDF Reader MCP server and OpenRouter AI assistant.",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.middleware("http")
async def add_security_headers_and_monitor(request: Request, call_next):
    """Log API request metrics and attach baseline HTTP security headers."""
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000

    http_logger.info(
        "HTTP %s %s -> %s (%.1fms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

    if request.url.path not in {"/docs", "/redoc", "/openapi.json"}:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'"
        )

    return response


register_exception_handlers(app)
app.include_router(router)
