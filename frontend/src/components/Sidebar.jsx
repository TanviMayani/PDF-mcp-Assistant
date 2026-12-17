import { useEffect, useRef, useState } from "react";

function formatFileSize(bytes) {
  if (typeof bytes !== "number" || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function Sidebar({
  isOpen,
  onClose,
  health,
  pdfs,
  pdfsLoading,
  selectedPdf,
  isUploading,
  uploadProgress,
  uploadingFilename,
  onUploadPdf,
  onSelectPdf,
  onRequestDeletePdf,
  conversations,
  conversationsLoading,
  activeConversationId,
  loadingConversationId,
  isBusy,
  isRenaming,
  isPinning,
  onSelectConversation,
  onRenameConversation,
  onTogglePinConversation,
  onRequestDeleteConversation,
  onNewChat,
  onRefresh,
}) {
  const fileInputRef = useRef(null);
  const [openMenuKey, setOpenMenuKey] = useState(null);
  const [editingConvId, setEditingConvId] = useState(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [renameError, setRenameError] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  useEffect(() => {
    if (!openMenuKey) return undefined;

    function handleOutsideClick() {
      setOpenMenuKey(null);
    }

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        setOpenMenuKey(null);
      }
    }

    document.addEventListener("click", handleOutsideClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("click", handleOutsideClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [openMenuKey]);

  function handleFileChange(event) {
    if (isUploading) return;
    const file = event.target.files?.[0];
    if (file) {
      onUploadPdf(file);
    }
    event.target.value = "";
  }

  function toggleMenu(event, menuKey) {
    event.stopPropagation();
    setOpenMenuKey((prev) => (prev === menuKey ? null : menuKey));
  }

  function startRenaming(conv) {
    setEditingConvId(conv.conversation_id);
    setDraftTitle(conv.title || conv.preview || "");
    setRenameError("");
  }

  function cancelRenaming() {
    if (isRenaming) return;
    setEditingConvId(null);
    setDraftTitle("");
    setRenameError("");
  }

  async function submitRename(event, conversationId) {
    event.preventDefault();
    event.stopPropagation();

    const cleaned = draftTitle.replace(/\s+/g, " ").trim();
    if (!cleaned) {
      setRenameError("Title cannot be empty.");
      return;
    }
    if (cleaned.length > 80) {
      setRenameError("Title must be 80 characters or fewer.");
      return;
    }

    const ok = await onRenameConversation(conversationId, cleaned);
    if (ok) {
      setEditingConvId(null);
      setDraftTitle("");
      setRenameError("");
    }
  }

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filteredConversations = normalizedQuery
    ? conversations.filter((conv) => {
        const titleMatch = (conv.title || "").toLowerCase().includes(normalizedQuery);
        const previewMatch = (conv.preview || "").toLowerCase().includes(normalizedQuery);
        const contentMatch = (conv.search_text || "").toLowerCase().includes(normalizedQuery);
        return titleMatch || previewMatch || contentMatch;
      })
    : conversations;

  const isActionLocked = isBusy || isRenaming || isPinning;

  return (
    <aside className={`sidebar ${isOpen ? "sidebar--open" : ""}`}>
      <div className="sidebar__header">
        <div className="sidebar__brand">
          <span className="sidebar__logo" aria-hidden="true">
            PDF
          </span>
          <div>
            <h1 className="sidebar__title">PDF MCP Assistant</h1>
            <div className="health-pill">
              <span
                className={`health-dot ${
                  health === null
                    ? "health-dot--connecting"
                    : health.mcp_connected
                      ? "health-dot--online"
                      : "health-dot--offline"
                }`}
              />
              <span>
                {health === null
                  ? "Connecting..."
                  : health.mcp_connected
                    ? "MCP Connected"
                    : health.status === "degraded"
                      ? "MCP Disconnected"
                      : "Backend Offline"}
              </span>
            </div>
          </div>
        </div>
        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onClose}
          aria-label="Close sidebar"
        >
          ✕
        </button>
      </div>

      <div className="sidebar__actions">
        <button
          type="button"
          className="btn btn--primary btn--full"
          onClick={onNewChat}
          disabled={isBusy}
        >
          + New Chat
        </button>
        <button
          type="button"
          className="btn btn--secondary"
          onClick={onRefresh}
          disabled={isBusy || isUploading}
          title="Refresh PDF library and conversation history"
        >
          Refresh
        </button>
      </div>

      <section className="sidebar__section">
        <div className="section-header">
          <h2 className="section-title">PDF Library ({pdfs.length})</h2>
          <button
            type="button"
            className="btn btn--small"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
          >
            {isUploading ? "Uploading..." : "+ Upload PDF"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="hidden-input"
            disabled={isUploading}
            onChange={handleFileChange}
          />
        </div>

        {isUploading && (
          <div className="upload-progress-box" role="status">
            <div className="upload-progress">
              <span className="spinner spinner--small" aria-hidden="true" />
              <span>
                {uploadProgress >= 100
                  ? `Validating ${uploadingFilename || "PDF"}...`
                  : `Uploading ${uploadingFilename || "PDF"}... ${uploadProgress}%`}
              </span>
            </div>
            <div className="upload-progress-bar" aria-hidden="true">
              <div
                className="upload-progress-bar__fill"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        {pdfsLoading ? (
          <div className="loading-inline">
            <span className="spinner spinner--small" aria-hidden="true" />
            <span>Loading PDFs...</span>
          </div>
        ) : pdfs.length === 0 ? (
          <p className="empty-hint">
            No PDFs uploaded yet. Upload a PDF to start asking questions.
          </p>
        ) : (
          <ul className="item-list">
            {pdfs.map((pdf) => {
              const isSelected = pdf.filename === selectedPdf;
              const menuKey = `pdf:${pdf.filename}`;
              const isMenuOpen = openMenuKey === menuKey;

              return (
                <li key={pdf.filename} className="item-row">
                  <button
                    type="button"
                    className={`list-item ${isSelected ? "list-item--active" : ""}`}
                    onClick={() => onSelectPdf(isSelected ? null : pdf.filename)}
                    title={
                      isSelected
                        ? `Selected (${pdf.filename}). Click to switch to Auto-discover.`
                        : `Select ${pdf.filename}`
                    }
                  >
                    <span className="list-item__name-group">
                      <span className="list-item__name">{pdf.filename}</span>
                      {isSelected && <span className="active-pill">Active</span>}
                    </span>
                    <span className="list-item__meta">{formatFileSize(pdf.size_bytes)}</span>
                  </button>

                  <div className="item-menu" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="menu-trigger"
                      aria-label={`Actions for ${pdf.filename}`}
                      aria-expanded={isMenuOpen}
                      disabled={isBusy || isUploading}
                      onClick={(e) => toggleMenu(e, menuKey)}
                    >
                      ⋯
                    </button>
                    {isMenuOpen && (
                      <div className="menu-dropdown" role="menu">
                        <button
                          type="button"
                          role="menuitem"
                          className="menu-dropdown__item menu-dropdown__item--danger"
                          onClick={() => {
                            setOpenMenuKey(null);
                            onRequestDeletePdf(pdf.filename);
                          }}
                        >
                          Delete PDF
                        </button>
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="sidebar__section sidebar__section--grow">
        <div className="section-header">
          <h2 className="section-title">Conversations ({conversations.length})</h2>
        </div>

        {conversations.length > 0 && (
          <div className="search-box">
            <input
              type="text"
              className="search-box__input"
              placeholder="Search titles or messages..."
              aria-label="Search conversations"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            {searchQuery && (
              <button
                type="button"
                className="search-box__clear"
                aria-label="Clear search"
                onClick={() => setSearchQuery("")}
              >
                ✕
              </button>
            )}
          </div>
        )}

        {conversationsLoading ? (
          <div className="loading-inline">
            <span className="spinner spinner--small" aria-hidden="true" />
            <span>Loading conversations...</span>
          </div>
        ) : conversations.length === 0 ? (
          <p className="empty-hint">
            No saved conversations yet. Send a message to begin.
          </p>
        ) : filteredConversations.length === 0 ? (
          <p className="empty-hint">
            No conversations match &ldquo;{searchQuery.trim()}&rdquo;.
          </p>
        ) : (
          <ul className="item-list">
            {filteredConversations.map((conv) => {
              const isActive = conv.conversation_id === activeConversationId;
              const isLoadingItem = conv.conversation_id === loadingConversationId;
              const isEditing = conv.conversation_id === editingConvId;
              const menuKey = `conv:${conv.conversation_id}`;
              const isMenuOpen = openMenuKey === menuKey;

              if (isEditing) {
                return (
                  <li key={conv.conversation_id} className="item-row item-row--conv">
                    <form
                      className="rename-form"
                      onSubmit={(e) => submitRename(e, conv.conversation_id)}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="text"
                        className="rename-form__input"
                        value={draftTitle}
                        maxLength={80}
                        autoFocus
                        disabled={isRenaming}
                        placeholder="Enter conversation title..."
                        onChange={(e) => {
                          setDraftTitle(e.target.value);
                          if (renameError) setRenameError("");
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") {
                            e.preventDefault();
                            cancelRenaming();
                          }
                        }}
                      />
                      {renameError && (
                        <span className="rename-form__error">{renameError}</span>
                      )}
                      <div className="rename-form__actions">
                        <span className="rename-form__count">
                          {draftTitle.trim().length}/80
                        </span>
                        <div className="rename-form__buttons">
                          <button
                            type="button"
                            className="btn btn--secondary btn--xs"
                            onClick={cancelRenaming}
                            disabled={isRenaming}
                          >
                            Cancel
                          </button>
                          <button
                            type="submit"
                            className="btn btn--primary btn--xs"
                            disabled={isRenaming}
                          >
                            {isRenaming ? "Saving..." : "Save"}
                          </button>
                        </div>
                      </div>
                    </form>
                  </li>
                );
              }

              return (
                <li key={conv.conversation_id} className="item-row item-row--conv">
                  <button
                    type="button"
                    className={`list-item list-item--conv ${
                      conv.pinned ? "list-item--pinned" : ""
                    } ${isActive ? "list-item--active" : ""}`}
                    onClick={() => onSelectConversation(conv.conversation_id)}
                    disabled={isActionLocked}
                  >
                    <span className="list-item__title-row">
                      <span className="list-item__preview">
                        {isLoadingItem
                          ? "Opening conversation..."
                          : conv.title || conv.preview}
                      </span>
                      {conv.pinned && <span className="pin-badge">Pinned</span>}
                    </span>
                    <span className="list-item__sub">
                      <span>{formatTimestamp(conv.updated_at)}</span>
                      <span>{conv.message_count} msgs</span>
                    </span>
                    {conv.pdf_files?.length > 0 && (
                      <span className="tag-row">
                        {conv.pdf_files.map((name) => (
                          <span key={name} className="mini-tag">
                            {name}
                          </span>
                        ))}
                      </span>
                    )}
                  </button>

                  <div className="item-menu" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="menu-trigger"
                      aria-label={`Actions for conversation ${conv.conversation_id}`}
                      aria-expanded={isMenuOpen}
                      disabled={isActionLocked}
                      onClick={(e) => toggleMenu(e, menuKey)}
                    >
                      ⋯
                    </button>
                    {isMenuOpen && (
                      <div className="menu-dropdown" role="menu">
                        <button
                          type="button"
                          role="menuitem"
                          className="menu-dropdown__item"
                          onClick={() => {
                            setOpenMenuKey(null);
                            onTogglePinConversation(conv);
                          }}
                        >
                          {conv.pinned ? "Unpin" : "Pin"}
                        </button>
                        <button
                          type="button"
                          role="menuitem"
                          className="menu-dropdown__item"
                          onClick={() => {
                            setOpenMenuKey(null);
                            startRenaming(conv);
                          }}
                        >
                          Rename
                        </button>
                        <button
                          type="button"
                          role="menuitem"
                          className="menu-dropdown__item menu-dropdown__item--danger"
                          onClick={() => {
                            setOpenMenuKey(null);
                            onRequestDeleteConversation(conv);
                          }}
                        >
                          Delete Conversation
                        </button>
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </aside>
  );
}
