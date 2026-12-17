import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("pdf_reader_api.errors")

STATUS_TO_ERROR_CODE = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "PERMISSION_DENIED",
    404: "RESOURCE_NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "FILE_TOO_LARGE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMIT_EXCEEDED",
    500: "INTERNAL_SERVER_ERROR",
    502: "BAD_GATEWAY",
    503: "SERVICE_UNAVAILABLE",
    504: "GATEWAY_TIMEOUT",
}


class APIError(Exception):
    """Application-level API error with a standardized JSON payload."""

    def __init__(self, status_code: int, detail: str, error_code: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code


def _format_validation_errors(exc: RequestValidationError) -> str:
    """Turn FastAPI validation errors into a concise, safe string."""
    messages = []
    for err in exc.errors()[:5]:
        loc_parts = [str(part) for part in err.get("loc", []) if part != "body"]
        field = ".".join(loc_parts) if loc_parts else "request"
        msg = str(err.get("msg", "Invalid value"))
        messages.append(f"{field}: {msg}")
    combined = "; ".join(messages) if messages else "Invalid request parameters."
    return combined[:300]


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers returning {detail, error_code}."""

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        logger.warning(
            "APIError on %s %s -> %s (%s): %s",
            request.method,
            request.url.path,
            exc.status_code,
            exc.error_code,
            exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "error_code": exc.error_code,
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        error_code = STATUS_TO_ERROR_CODE.get(exc.status_code, "HTTP_ERROR")
        logger.warning(
            "HTTPException on %s %s -> %s (%s): %s",
            request.method,
            request.url.path,
            exc.status_code,
            error_code,
            detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": detail,
                "error_code": error_code,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError
    ) -> JSONResponse:
        detail = _format_validation_errors(exc)
        logger.warning(
            "Validation error on %s %s: %s",
            request.method,
            request.url.path,
            detail,
        )
        return JSONResponse(
            status_code=422,
            content={
                "detail": detail,
                "error_code": "VALIDATION_ERROR",
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception
    ) -> JSONResponse:
        logger.error(
            "Unhandled error on %s %s (%s)",
            request.method,
            request.url.path,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unexpected internal server error occurred. Please try again.",
                "error_code": "INTERNAL_SERVER_ERROR",
            },
        )
