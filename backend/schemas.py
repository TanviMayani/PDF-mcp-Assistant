from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str
    error_code: str


class HealthResponse(BaseModel):
    status: str
    mcp_connected: bool
    tools: list[str]


class PDFFileItem(BaseModel):
    filename: str
    size_bytes: int


class PDFListResponse(BaseModel):
    pdfs: list[PDFFileItem]
    total: int


class PDFUploadResponse(BaseModel):
    message: str
    filename: str
    size_bytes: int


class PDFDeleteResponse(BaseModel):
    message: str
    filename: str


class SourceReference(BaseModel):
    filename: str
    pages: list[int] = Field(default_factory=list)


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Question to ask about your PDFs."
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional conversation ID to continue an existing chat."
    )
    selected_pdf: str | None = Field(
        default=None,
        max_length=160,
        description="Optional PDF filename selected in the UI."
    )


class ChatResponse(BaseModel):
    conversation_id: str
    title: str = ""
    pinned: bool = False
    question: str
    answer: str
    pdf_files: list[str]
    tools_used: list[str]
    sources: list[SourceReference] = Field(default_factory=list)
    created_at: str
    updated_at: str


class ConversationMessage(BaseModel):
    role: str
    content: str
    timestamp: str = ""
    sources: list[SourceReference] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    pinned: bool = False
    created_at: str
    updated_at: str
    pdf_files: list[str]
    message_count: int
    preview: str
    search_text: str = ""


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary]
    total: int


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    title: str = ""
    pinned: bool = False
    created_at: str
    updated_at: str
    pdf_files: list[str]
    messages: list[ConversationMessage]


class ConversationRenameRequest(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="New conversation title (1-80 characters)."
    )


class ConversationRenameResponse(BaseModel):
    message: str
    conversation_id: str
    title: str
    updated_at: str


class ConversationPinRequest(BaseModel):
    pinned: bool = Field(..., description="Whether the conversation should be pinned.")


class ConversationPinResponse(BaseModel):
    message: str
    conversation_id: str
    pinned: bool
    updated_at: str


class ConversationDeleteResponse(BaseModel):
    message: str
    conversation_id: str
