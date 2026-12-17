from fastapi import APIRouter, File, Query, Request, UploadFile

from backend import services
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDeleteResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationPinRequest,
    ConversationPinResponse,
    ConversationRenameRequest,
    ConversationRenameResponse,
    HealthResponse,
    PDFDeleteResponse,
    PDFListResponse,
    PDFUploadResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    """Check API and MCP server connection health."""
    mcp_manager = request.app.state.mcp_manager
    if not mcp_manager.is_connected:
        await mcp_manager.ensure_connected()
    return HealthResponse(
        status="ok" if mcp_manager.is_connected else "degraded",
        mcp_connected=mcp_manager.is_connected,
        tools=mcp_manager.tool_names
    )


@router.get("/pdfs", response_model=PDFListResponse, tags=["PDFs"])
async def list_pdfs() -> PDFListResponse:
    """List all available PDF documents."""
    pdfs = services.list_pdf_files()
    return PDFListResponse(pdfs=pdfs, total=len(pdfs))


@router.post("/pdfs/upload", response_model=PDFUploadResponse, status_code=201, tags=["PDFs"])
async def upload_pdf(file: UploadFile = File(...)) -> PDFUploadResponse:
    """Upload a PDF document after validating type, filename, and size."""
    result = await services.save_uploaded_pdf(file)
    return PDFUploadResponse(**result)


@router.delete("/pdfs/{filename}", response_model=PDFDeleteResponse, tags=["PDFs"])
async def delete_pdf(filename: str) -> PDFDeleteResponse:
    """Delete a PDF document from the PDF library."""
    result = services.delete_pdf_file(filename)
    return PDFDeleteResponse(**result)


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_with_pdfs(payload: ChatRequest, request: Request) -> ChatResponse:
    """Ask a question or continue an existing conversation using MCP tools and OpenRouter."""
    mcp_manager = request.app.state.mcp_manager
    result = await services.handle_chat(
        mcp_manager=mcp_manager,
        question=payload.question,
        conversation_id=payload.conversation_id,
        selected_pdf=payload.selected_pdf
    )
    return ChatResponse(**result)


@router.get("/conversations", response_model=ConversationListResponse, tags=["Conversations"])
async def list_conversations(
    q: str | None = Query(default=None, max_length=120)
) -> ConversationListResponse:
    """List saved conversation summaries from the history folder, optionally filtered by query."""
    conversations = services.get_conversation_summaries(query=q)
    return ConversationListResponse(
        conversations=conversations,
        total=len(conversations)
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    tags=["Conversations"]
)
async def get_conversation(conversation_id: str) -> ConversationDetailResponse:
    """Retrieve a single saved conversation by ID."""
    conversation = await services.get_conversation_detail(conversation_id)
    return ConversationDetailResponse(**conversation)


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationRenameResponse,
    tags=["Conversations"]
)
async def rename_conversation(
    conversation_id: str,
    payload: ConversationRenameRequest
) -> ConversationRenameResponse:
    """Rename a saved conversation without changing its ID or messages."""
    result = await services.rename_conversation_by_id(conversation_id, payload.title)
    return ConversationRenameResponse(**result)


@router.patch(
    "/conversations/{conversation_id}/pin",
    response_model=ConversationPinResponse,
    tags=["Conversations"]
)
async def pin_conversation(
    conversation_id: str,
    payload: ConversationPinRequest
) -> ConversationPinResponse:
    """Pin or unpin a saved conversation."""
    result = await services.pin_conversation_by_id(conversation_id, payload.pinned)
    return ConversationPinResponse(**result)


@router.delete(
    "/conversations/{conversation_id}",
    response_model=ConversationDeleteResponse,
    tags=["Conversations"]
)
async def delete_conversation(conversation_id: str) -> ConversationDeleteResponse:
    """Delete a saved conversation history JSON file."""
    result = await services.delete_conversation_by_id(conversation_id)
    return ConversationDeleteResponse(**result)
