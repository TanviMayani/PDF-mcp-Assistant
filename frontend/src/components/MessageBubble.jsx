function formatMessageTime(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export default function MessageBubble({
  message,
  availablePdfNames,
  onSelectPdf,
  onPageReferenceClick,
  isBusy,
}) {
  const isUser = message.role === "user";
  const backendSources = Array.isArray(message.sources) ? message.sources : [];
  const toolsUsed = Array.isArray(message.toolsUsed) ? message.toolsUsed : [];

  return (
    <div className={`message-row ${isUser ? "message-row--user" : "message-row--ai"}`}>
      <div className={`message-bubble ${isUser ? "message-bubble--user" : "message-bubble--ai"}`}>
        <div className="message-bubble__header">
          <span className="message-bubble__role">{isUser ? "You" : "PDF Assistant"}</span>
          {message.timestamp && (
            <span className="message-bubble__time">
              {formatMessageTime(message.timestamp)}
            </span>
          )}
        </div>

        <div className="message-bubble__content">{message.content}</div>

        {!isUser && (
          <div className="message-bubble__footer">
            {backendSources.length > 0 ? (
              backendSources.map((source) => {
                const fileExists =
                  !availablePdfNames || availablePdfNames.has(source.filename);

                return (
                  <div key={source.filename} className="source-group">
                    <button
                      type="button"
                      className={`source-chip source-chip--file source-chip--btn ${
                        fileExists ? "" : "source-chip--missing"
                      }`}
                      disabled={!fileExists}
                      onClick={() => onSelectPdf(source.filename)}
                      title={
                        fileExists
                          ? `Select ${source.filename} as active PDF`
                          : `${source.filename} is no longer in the PDF library`
                      }
                    >
                      PDF: {source.filename}
                      {!fileExists ? " (removed)" : ""}
                    </button>

                    {Array.isArray(source.pages) && source.pages.length > 0 ? (
                      source.pages.map((pageNum) => (
                        <button
                          key={`${source.filename}-p${pageNum}`}
                          type="button"
                          className="source-chip source-chip--page source-chip--btn"
                          disabled={isBusy || !fileExists}
                          onClick={() => onPageReferenceClick(source.filename, pageNum)}
                          title={
                            fileExists
                              ? `Read page ${pageNum} of ${source.filename}`
                              : `${source.filename} is no longer in the PDF library`
                          }
                        >
                          Page {pageNum}
                        </button>
                      ))
                    ) : (
                      <span className="source-unavailable">No page numbers cited</span>
                    )}
                  </div>
                );
              })
            ) : (
              <span className="source-unavailable">
                No source metadata available for this response.
              </span>
            )}

            {toolsUsed.map((tool) => (
              <span key={tool} className="source-chip source-chip--tool">
                {tool}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
