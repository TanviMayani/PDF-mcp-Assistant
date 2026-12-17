import { useEffect, useRef, useState } from "react";
import MessageBubble from "./MessageBubble";

export default function ChatArea({
  messages,
  conversationId,
  conversationTitle,
  conversationPinned,
  conversationPdfs,
  availablePdfs,
  selectedPdf,
  onSelectPdf,
  health,
  isBackendConnected,
  question,
  onQuestionChange,
  onSendMessage,
  onPageReferenceClick,
  isSending,
  isLoadingConversation,
  error,
  hasRetry,
  onRetry,
  statusMessage,
  onDismissStatus,
  onDismissError,
  onOpenSidebar,
}) {
  const messagesEndRef = useRef(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const isBusy = isSending || isLoadingConversation;
  const availablePdfNames = new Set(availablePdfs.map((item) => item.filename));

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending, isLoadingConversation]);

  useEffect(() => {
    if (!isSending) {
      setElapsedSeconds(0);
      return undefined;
    }

    const intervalId = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(intervalId);
  }, [isSending]);

  function handleSubmit(event) {
    event.preventDefault();
    if (!question.trim() || isBusy || !isBackendConnected) return;
    onSendMessage(question);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (question.trim() && !isBusy && isBackendConnected) {
        onSendMessage(question);
      }
    }
  }

  const starterTargetPdf = selectedPdf || availablePdfs[0]?.filename || null;

  return (
    <main className="chat-main">
      <header className="chat-header">
        <div className="chat-header__left">
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onOpenSidebar}
            aria-label="Open sidebar"
          >
            ☰
          </button>
          <div>
            <div className="chat-header__title-row">
              <h2 className="chat-header__title">
                {conversationTitle ||
                  (conversationId ? "Continued Conversation" : "New Conversation")}
              </h2>
              {conversationId && conversationPinned && (
                <span className="pin-badge">Pinned</span>
              )}
            </div>
            <p className="chat-header__subtitle">
              {conversationId
                ? `ID: ${conversationId}`
                : "Select a PDF or let the assistant discover the right one"}
            </p>
          </div>
        </div>

        <div className="chat-header__right">
          {availablePdfs.length > 0 && (
            <label className="pdf-switcher">
              <span className="pdf-switcher__label">Active PDF:</span>
              <select
                className="pdf-switcher__select"
                value={selectedPdf || ""}
                onChange={(e) => onSelectPdf(e.target.value || null)}
                disabled={isBusy}
              >
                <option value="">Auto-discover PDF</option>
                {availablePdfs.map((pdf) => (
                  <option key={pdf.filename} value={pdf.filename}>
                    {pdf.filename}
                  </option>
                ))}
              </select>
            </label>
          )}

          {conversationPdfs.length > 0 && (
            <div className="chat-header__pdfs">
              {conversationPdfs.map((filename) => (
                <button
                  key={filename}
                  type="button"
                  className={`header-pdf-badge ${
                    selectedPdf === filename ? "header-pdf-badge--active" : ""
                  }`}
                  onClick={() => onSelectPdf(filename)}
                  title={`Switch active PDF to ${filename}`}
                >
                  {filename}
                </button>
              ))}
            </div>
          )}
        </div>
      </header>

      {health !== null && !isBackendConnected && !error && (
        <div className="banner banner--error" role="alert">
          <span>
            {health.status === "degraded"
              ? "FastAPI backend is running, but the MCP PDF Server is disconnected."
              : "Backend server is disconnected. Start FastAPI on http://127.0.0.1:8000 to chat."}
          </span>
          <button type="button" className="btn btn--small" onClick={onRetry}>
            Reconnect
          </button>
        </div>
      )}

      {error && (
        <div className="banner banner--error" role="alert">
          <span>{error}</span>
          <div className="banner__actions">
            {hasRetry && (
              <button
                type="button"
                className="btn btn--small"
                onClick={onRetry}
                disabled={isBusy}
              >
                Retry
              </button>
            )}
            <button
              type="button"
              className="banner__close"
              onClick={onDismissError}
              aria-label="Dismiss error"
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {statusMessage && (
        <div className="banner banner--success" role="status">
          <span>{statusMessage}</span>
          <button
            type="button"
            className="banner__close"
            onClick={onDismissStatus}
            aria-label="Dismiss message"
          >
            ✕
          </button>
        </div>
      )}

      <div className="chat-messages">
        {isLoadingConversation ? (
          <div className="empty-state empty-state--loading">
            <span className="spinner" aria-hidden="true" />
            <p>Loading conversation history...</p>
          </div>
        ) : messages.length === 0 ? (
          <div className="empty-state">
            <h3>Welcome to PDF Reader MCP</h3>
            <p>
              {selectedPdf
                ? `Active PDF: ${selectedPdf}. Ask any question about this document or switch PDFs anytime.`
                : "Ask questions across your uploaded PDFs. The assistant automatically discovers documents, searches content, reads specific pages, and remembers context for follow-up questions."}
            </p>
            {availablePdfs.length > 0 ? (
              <div className="starter-prompts">
                <button
                  type="button"
                  className="starter-chip"
                  onClick={() => onQuestionChange("Which PDF documents are available?")}
                >
                  Which PDF documents are available?
                </button>
                {starterTargetPdf && (
                  <>
                    <button
                      type="button"
                      className="starter-chip"
                      onClick={() =>
                        onQuestionChange(`Read page 1 of ${starterTargetPdf}.`)
                      }
                    >
                      Read page 1 of {starterTargetPdf}
                    </button>
                    <button
                      type="button"
                      className="starter-chip"
                      onClick={() =>
                        onQuestionChange(`Explain the main topics in ${starterTargetPdf}.`)
                      }
                    >
                      Summarize {starterTargetPdf}
                    </button>
                  </>
                )}
              </div>
            ) : (
              <div className="empty-state__actions">
                <p className="empty-state__hint">
                  Upload a PDF from the sidebar to get started.
                </p>
                <button
                  type="button"
                  className="btn btn--small mobile-only"
                  onClick={onOpenSidebar}
                >
                  Open Sidebar to Upload PDF
                </button>
              </div>
            )}
          </div>
        ) : (
          messages.map((msg, index) => (
            <MessageBubble
              key={`${msg.role}-${index}-${msg.timestamp || index}`}
              message={msg}
              availablePdfNames={availablePdfNames}
              onSelectPdf={onSelectPdf}
              onPageReferenceClick={onPageReferenceClick}
              isBusy={isBusy || !isBackendConnected}
            />
          ))
        )}

        {isSending && (
          <div className="message-row message-row--ai" role="status" aria-live="polite">
            <div className="message-bubble message-bubble--ai message-bubble--loading">
              <span className="spinner" aria-hidden="true" />
              <span>
                {selectedPdf
                  ? `Analyzing ${selectedPdf} and generating answer...`
                  : "Discovering PDFs and generating answer..."}
                {elapsedSeconds > 0 ? ` (${elapsedSeconds}s)` : ""}
              </span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <textarea
          className="chat-composer__input"
          rows={2}
          placeholder={
            !isBackendConnected
              ? "Backend offline — reconnect to send messages..."
              : selectedPdf
                ? `Ask about ${selectedPdf} (Enter to send, Shift+Enter for new line)...`
                : "Ask about your PDFs (Enter to send, Shift+Enter for new line)..."
          }
          value={question}
          onChange={(e) => onQuestionChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isBusy || !isBackendConnected}
        />
        <button
          type="submit"
          className="btn btn--primary chat-composer__send"
          disabled={!question.trim() || isBusy || !isBackendConnected}
        >
          {isSending ? "Sending..." : "Send"}
        </button>
      </form>
    </main>
  );
}
