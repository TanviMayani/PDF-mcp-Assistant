import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteConversation,
  deletePdf,
  fetchConversationById,
  fetchConversations,
  fetchHealth,
  fetchPdfs,
  pinConversation,
  renameConversation,
  sendChatMessage,
  uploadPdf,
} from "./api/pdfAssistantApi";
import ChatArea from "./components/ChatArea";
import ConfirmDialog from "./components/ConfirmDialog";
import Sidebar from "./components/Sidebar";
import "./App.css";

const MAX_CLIENT_PDF_SIZE_BYTES = 10 * 1024 * 1024;

function isRetryableError(err) {
  if (!err) return false;
  if (err.isConnectionError || err.isTimeoutError) return true;
  if (err.status === 429) return true;
  return typeof err.status === "number" && err.status >= 500;
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [pdfs, setPdfs] = useState([]);
  const [pdfsLoading, setPdfsLoading] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadingFilename, setUploadingFilename] = useState("");

  const [conversations, setConversations] = useState([]);
  const [conversationsLoading, setConversationsLoading] = useState(true);

  const [activeConversationId, setActiveConversationId] = useState(null);
  const [activeConversationTitle, setActiveConversationTitle] = useState("");
  const [activeConversationPinned, setActiveConversationPinned] = useState(false);
  const [conversationPdfs, setConversationPdfs] = useState([]);
  const [selectedPdf, setSelectedPdf] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loadingConversationId, setLoadingConversationId] = useState(null);

  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState("");
  const [retryAction, setRetryAction] = useState(null);
  const [statusMessage, setStatusMessage] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pendingDelete, setPendingDelete] = useState(null);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isRenaming, setIsRenaming] = useState(false);
  const [isPinning, setIsPinning] = useState(false);

  const isSendingRef = useRef(false);
  const isUploadingRef = useRef(false);

  const isLoadingConversation = loadingConversationId !== null;
  const isBackendConnected = Boolean(health?.mcp_connected);

  function handleApiFailure(err, fallbackMessage, nextRetryAction) {
    if (err?.isConnectionError) {
      setHealth({ status: "offline", mcp_connected: false, tools: [] });
    }
    setError(err?.message || fallbackMessage);
    setRetryAction(nextRetryAction && isRetryableError(err) ? nextRetryAction : null);
  }

  const loadLibraryAndHistory = useCallback(async () => {
    setPdfsLoading(true);
    setConversationsLoading(true);

    try {
      const [healthData, pdfData, convData] = await Promise.all([
        fetchHealth(),
        fetchPdfs(),
        fetchConversations(),
      ]);
      setHealth(healthData);
      const loadedPdfs = pdfData.pdfs || [];
      setPdfs(loadedPdfs);
      setConversations(convData.conversations || []);
      setSelectedPdf((prev) =>
        prev && loadedPdfs.some((item) => item.filename === prev) ? prev : null
      );
      setError("");
      setRetryAction(null);
    } catch (err) {
      setHealth({ status: "offline", mcp_connected: false, tools: [] });
      setError(err.message || "Failed to connect to the FastAPI backend.");
      setRetryAction({ type: "load" });
    } finally {
      setPdfsLoading(false);
      setConversationsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLibraryAndHistory();
  }, [loadLibraryAndHistory]);

  useEffect(() => {
    function handleOnline() {
      loadLibraryAndHistory();
    }

    function handleOffline() {
      setHealth({ status: "offline", mcp_connected: false, tools: [] });
      setError("Your browser is offline. Reconnect to the network to continue.");
      setRetryAction({ type: "load" });
    }

    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, [loadLibraryAndHistory]);

  useEffect(() => {
    if (!statusMessage) return undefined;
    const timer = setTimeout(() => setStatusMessage(""), 5000);
    return () => clearTimeout(timer);
  }, [statusMessage]);

  async function refreshPdfs() {
    try {
      const pdfData = await fetchPdfs();
      setPdfs(pdfData.pdfs || []);
    } catch (err) {
      handleApiFailure(err, "Could not refresh PDF list.", { type: "load" });
    }
  }

  async function refreshConversations() {
    try {
      const convData = await fetchConversations();
      setConversations(convData.conversations || []);
    } catch (err) {
      handleApiFailure(err, "Could not refresh conversation history.", {
        type: "load",
      });
    }
  }

  async function handleUploadPdf(file) {
    if (!file || isUploading || isUploadingRef.current) return;

    setError("");
    setRetryAction(null);
    setStatusMessage("");

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only .pdf files are allowed. Please choose a valid PDF document.");
      return;
    }

    if (file.size === 0) {
      setError("The selected PDF file is empty.");
      return;
    }

    if (file.size > MAX_CLIENT_PDF_SIZE_BYTES) {
      setError("PDF exceeds the maximum allowed size of 10 MB.");
      return;
    }

    isUploadingRef.current = true;
    setIsUploading(true);
    setUploadProgress(0);
    setUploadingFilename(file.name);

    try {
      const result = await uploadPdf(file, (percent) => {
        setUploadProgress(percent);
      });
      await refreshPdfs();

      const keptSelection = Boolean(selectedPdf);
      setSelectedPdf((prev) => prev || result.filename);
      setStatusMessage(
        keptSelection
          ? `Uploaded "${result.filename}" to your library.`
          : `Uploaded "${result.filename}" and selected it for chat.`
      );
    } catch (err) {
      handleApiFailure(err, "Failed to upload PDF.", { type: "upload", file });
    } finally {
      isUploadingRef.current = false;
      setIsUploading(false);
      setUploadProgress(0);
      setUploadingFilename("");
    }
  }

  async function handleSelectConversation(conversationId) {
    if (isLoadingConversation || isSending) return;

    setLoadingConversationId(conversationId);
    setError("");
    setRetryAction(null);
    setStatusMessage("");
    setSidebarOpen(false);

    try {
      const detail = await fetchConversationById(conversationId);
      const restoredPdfs = detail.pdf_files || [];
      setActiveConversationId(detail.conversation_id);
      setActiveConversationTitle(detail.title || "");
      setActiveConversationPinned(Boolean(detail.pinned));
      setConversationPdfs(restoredPdfs);
      setMessages(detail.messages || []);
      setSelectedPdf(
        restoredPdfs.length > 0 ? restoredPdfs[restoredPdfs.length - 1] : null
      );
    } catch (err) {
      handleApiFailure(err, "Could not load the selected conversation.", {
        type: "conversation",
        conversationId,
      });
    } finally {
      setLoadingConversationId(null);
    }
  }

  function handleNewChat() {
    if (isSending || isLoadingConversation) return;
    setActiveConversationId(null);
    setActiveConversationTitle("");
    setActiveConversationPinned(false);
    setConversationPdfs([]);
    setSelectedPdf(null);
    setMessages([]);
    setError("");
    setRetryAction(null);
    setStatusMessage("");
    setSidebarOpen(false);
  }

  function handleSelectPdf(filename) {
    const nextPdf = filename || null;
    setSelectedPdf(nextPdf);
    setStatusMessage(
      nextPdf
        ? `Selected "${nextPdf}". Your next question will focus on this PDF.`
        : "Switched to Auto-discover mode."
    );
    setSidebarOpen(false);
  }

  function handleRequestDeletePdf(filename) {
    if (isDeleting || isUploading || isSending || isLoadingConversation) return;
    setPendingDelete({ type: "pdf", filename });
  }

  function handleRequestDeleteConversation(conv) {
    if (isDeleting || isSending || isLoadingConversation) return;
    setPendingDelete({
      type: "conversation",
      conversationId: conv.conversation_id,
      preview: conv.preview,
    });
  }

  async function handleConfirmDelete() {
    if (!pendingDelete || isDeleting) return;

    setIsDeleting(true);
    setError("");
    setRetryAction(null);
    setStatusMessage("");

    try {
      if (pendingDelete.type === "pdf") {
        const targetFilename = pendingDelete.filename;
        await deletePdf(targetFilename);
        await refreshPdfs();
        if (selectedPdf === targetFilename) {
          setSelectedPdf(null);
        }
        setStatusMessage(`Deleted PDF "${targetFilename}".`);
      } else if (pendingDelete.type === "conversation") {
        const targetId = pendingDelete.conversationId;
        await deleteConversation(targetId);
        await refreshConversations();
        if (activeConversationId === targetId) {
          setActiveConversationId(null);
          setActiveConversationTitle("");
          setActiveConversationPinned(false);
          setConversationPdfs([]);
          setMessages([]);
          setSelectedPdf(null);
        }
        setStatusMessage(`Deleted conversation "${targetId}".`);
      }
      setPendingDelete(null);
    } catch (err) {
      const targetLabel =
        pendingDelete.type === "pdf"
          ? `PDF "${pendingDelete.filename}"`
          : `conversation "${pendingDelete.conversationId}"`;
      setPendingDelete(null);
      handleApiFailure(err, `Failed to delete ${targetLabel}.`, null);
    } finally {
      setIsDeleting(false);
    }
  }

  async function handleRenameConversation(conversationId, newTitle) {
    if (isRenaming || isDeleting) return false;

    setIsRenaming(true);
    setError("");
    setRetryAction(null);
    setStatusMessage("");

    try {
      const result = await renameConversation(conversationId, newTitle);
      if (activeConversationId === conversationId) {
        setActiveConversationTitle(result.title);
      }
      await refreshConversations();
      setStatusMessage(`Renamed conversation to "${result.title}".`);
      return true;
    } catch (err) {
      handleApiFailure(err, "Failed to rename conversation.", null);
      return false;
    } finally {
      setIsRenaming(false);
    }
  }

  async function handleTogglePinConversation(conv) {
    if (isPinning || isRenaming || isDeleting) return;

    const nextPinned = !conv.pinned;
    setIsPinning(true);
    setError("");
    setRetryAction(null);
    setStatusMessage("");

    try {
      const result = await pinConversation(conv.conversation_id, nextPinned);
      if (activeConversationId === conv.conversation_id) {
        setActiveConversationPinned(Boolean(result.pinned));
      }
      await refreshConversations();
      setStatusMessage(
        result.pinned
          ? `Pinned "${conv.title || conv.conversation_id}".`
          : `Unpinned "${conv.title || conv.conversation_id}".`
      );
    } catch (err) {
      handleApiFailure(err, "Failed to update pin status.", null);
    } finally {
      setIsPinning(false);
    }
  }

  async function handleSendMessage(rawQuestion, explicitPdf = null) {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isSending || isSendingRef.current || isLoadingConversation) return;

    const targetPdf = explicitPdf || selectedPdf || null;

    isSendingRef.current = true;
    setError("");
    setRetryAction(null);
    setStatusMessage("");
    setIsSending(true);
    setQuestion("");

    const optimisticUserMsg = {
      role: "user",
      content: trimmed,
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUserMsg]);

    try {
      const result = await sendChatMessage({
        question: trimmed,
        conversationId: activeConversationId,
        selectedPdf: targetPdf,
      });

      const updatedPdfs = result.pdf_files || [];
      setActiveConversationId(result.conversation_id);
      if (result.title) {
        setActiveConversationTitle(result.title);
      }
      if (typeof result.pinned === "boolean") {
        setActiveConversationPinned(result.pinned);
      }
      setConversationPdfs(updatedPdfs);

      if (updatedPdfs.length > 0) {
        setSelectedPdf(updatedPdfs[updatedPdfs.length - 1]);
      }

      const aiMsg = {
        role: "assistant",
        content: result.answer,
        timestamp: result.updated_at || new Date().toISOString(),
        toolsUsed: result.tools_used || [],
        sources: result.sources || [],
      };
      setMessages((prev) => [...prev, aiMsg]);

      await refreshConversations();
    } catch (err) {
      // Remove the unsent optimistic user message and restore the draft so user can retry.
      setMessages((prev) => prev.slice(0, -1));
      setQuestion(trimmed);
      handleApiFailure(err, "Failed to get a response from the assistant.", {
        type: "chat",
        question: trimmed,
        explicitPdf,
      });
    } finally {
      isSendingRef.current = false;
      setIsSending(false);
    }
  }

  function handlePageReferenceClick(pdfFilename, pageNumber) {
    if (isSending || isLoadingConversation) return;
    const targetFile = pdfFilename || selectedPdf || conversationPdfs[0];
    if (!targetFile) return;

    setSelectedPdf(targetFile);
    handleSendMessage(`Read page ${pageNumber} of ${targetFile}.`, targetFile);
  }

  function handleRetry() {
    if (!retryAction) {
      loadLibraryAndHistory();
      return;
    }

    if (retryAction.type === "load") {
      loadLibraryAndHistory();
    } else if (retryAction.type === "upload" && retryAction.file) {
      handleUploadPdf(retryAction.file);
    } else if (retryAction.type === "conversation" && retryAction.conversationId) {
      handleSelectConversation(retryAction.conversationId);
    } else if (retryAction.type === "chat" && retryAction.question) {
      handleSendMessage(retryAction.question, retryAction.explicitPdf || null);
    }
  }

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <div
          className="sidebar-backdrop mobile-only"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        health={health}
        pdfs={pdfs}
        pdfsLoading={pdfsLoading}
        selectedPdf={selectedPdf}
        isUploading={isUploading}
        uploadProgress={uploadProgress}
        uploadingFilename={uploadingFilename}
        onUploadPdf={handleUploadPdf}
        onSelectPdf={handleSelectPdf}
        onRequestDeletePdf={handleRequestDeletePdf}
        conversations={conversations}
        conversationsLoading={conversationsLoading}
        activeConversationId={activeConversationId}
        loadingConversationId={loadingConversationId}
        isBusy={isSending || isLoadingConversation || isDeleting}
        isRenaming={isRenaming}
        isPinning={isPinning}
        onSelectConversation={handleSelectConversation}
        onRenameConversation={handleRenameConversation}
        onTogglePinConversation={handleTogglePinConversation}
        onRequestDeleteConversation={handleRequestDeleteConversation}
        onNewChat={handleNewChat}
        onRefresh={loadLibraryAndHistory}
      />

      <ConfirmDialog
        isOpen={Boolean(pendingDelete)}
        title={
          pendingDelete?.type === "pdf"
            ? "Delete PDF?"
            : "Delete Conversation?"
        }
        message={
          pendingDelete?.type === "pdf"
            ? `Are you sure you want to delete "${pendingDelete.filename}"? This removes the file from your PDF library, while keeping your conversation history.`
            : `Are you sure you want to delete this conversation ("${pendingDelete?.preview || pendingDelete?.conversationId}")? Its saved chat history will be removed, while your PDF files remain untouched.`
        }
        confirmLabel={
          pendingDelete?.type === "pdf" ? "Delete PDF" : "Delete Conversation"
        }
        isProcessing={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => {
          if (!isDeleting) setPendingDelete(null);
        }}
      />

      <ChatArea
        messages={messages}
        conversationId={activeConversationId}
        conversationTitle={activeConversationTitle}
        conversationPinned={activeConversationPinned}
        conversationPdfs={conversationPdfs}
        availablePdfs={pdfs}
        selectedPdf={selectedPdf}
        onSelectPdf={handleSelectPdf}
        health={health}
        isBackendConnected={isBackendConnected}
        question={question}
        onQuestionChange={setQuestion}
        onSendMessage={handleSendMessage}
        onPageReferenceClick={handlePageReferenceClick}
        isSending={isSending}
        isLoadingConversation={isLoadingConversation}
        error={error}
        hasRetry={Boolean(retryAction)}
        onRetry={handleRetry}
        statusMessage={statusMessage}
        onDismissStatus={() => setStatusMessage("")}
        onDismissError={() => {
          setError("");
          setRetryAction(null);
        }}
        onOpenSidebar={() => setSidebarOpen(true)}
      />
    </div>
  );
}
