const API_BASE_URL = "http://127.0.0.1:8000";
const DEFAULT_TIMEOUT_MS = 15000;
const UPLOAD_TIMEOUT_MS = 60000;
const CHAT_TIMEOUT_MS = 180000;

function sanitizeClientError(rawMessage, status) {
  if (!rawMessage || typeof rawMessage !== "string") {
    return `Request failed with status ${status}.`;
  }

  const trimmed = rawMessage.trim();
  const looksInternal =
    trimmed.includes("Traceback (most recent call last)") ||
    /[A-Za-z]:\\/.test(trimmed) ||
    trimmed.includes("/backend/") ||
    trimmed.includes("/pdf-reader-mcp-server/");

  if (status >= 500 && looksInternal) {
    return "An unexpected server error occurred. Please try again.";
  }

  if (trimmed.length > 280) {
    return `${trimmed.slice(0, 277)}...`;
  }

  return trimmed;
}

function extractErrorMessage(data, status) {
  if (data && typeof data.detail === "string" && data.detail.trim()) {
    return sanitizeClientError(data.detail, status);
  }
  if (data && Array.isArray(data.detail) && data.detail.length > 0) {
    const combined = data.detail
      .map((item) => item?.msg || "Invalid request value.")
      .join("; ");
    return sanitizeClientError(combined, status);
  }
  return `Request failed with status ${status}.`;
}

async function handleResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const err = new Error(extractErrorMessage(data, response.status));
    err.status = response.status;
    if (data && typeof data.error_code === "string") {
      err.errorCode = data.error_code;
    }
    throw err;
  }

  return data;
}

async function request(path, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
    });
    return await handleResponse(response);
  } catch (error) {
    if (error?.name === "AbortError") {
      const timeoutError = new Error(
        "The request timed out. The backend or AI service took too long to respond."
      );
      timeoutError.isTimeoutError = true;
      throw timeoutError;
    }
    if (error instanceof TypeError) {
      const connError = new Error(
        "Could not reach the FastAPI backend at http://127.0.0.1:8000. Make sure the backend server is running."
      );
      connError.isConnectionError = true;
      throw connError;
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

export function fetchHealth() {
  return request("/health", {}, DEFAULT_TIMEOUT_MS);
}

export function fetchPdfs() {
  return request("/pdfs", {}, DEFAULT_TIMEOUT_MS);
}

export function uploadPdf(file, onProgress) {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/pdfs/upload`);
    xhr.timeout = UPLOAD_TIMEOUT_MS;

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === "function") {
        const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onProgress(percent);
      }
    };

    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        if (typeof onProgress === "function") {
          onProgress(100);
        }
        resolve(data);
        return;
      }

      const err = new Error(extractErrorMessage(data, xhr.status));
      err.status = xhr.status;
      if (data && typeof data.error_code === "string") {
        err.errorCode = data.error_code;
      }
      reject(err);
    };

    xhr.ontimeout = () => {
      const timeoutError = new Error(
        "The PDF upload timed out. Please check your connection and try again."
      );
      timeoutError.isTimeoutError = true;
      reject(timeoutError);
    };

    xhr.onerror = () => {
      const connError = new Error(
        "Could not reach the FastAPI backend at http://127.0.0.1:8000. Make sure the backend server is running."
      );
      connError.isConnectionError = true;
      reject(connError);
    };

    xhr.send(formData);
  });
}

export function sendChatMessage({ question, conversationId, selectedPdf }) {
  return request(
    "/chat",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        conversation_id: conversationId || null,
        selected_pdf: selectedPdf || null,
      }),
    },
    CHAT_TIMEOUT_MS
  );
}

export function fetchConversations() {
  return request("/conversations", {}, DEFAULT_TIMEOUT_MS);
}

export function fetchConversationById(conversationId) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {},
    DEFAULT_TIMEOUT_MS
  );
}

export function deletePdf(filename) {
  return request(
    `/pdfs/${encodeURIComponent(filename)}`,
    {
      method: "DELETE",
    },
    DEFAULT_TIMEOUT_MS
  );
}

export function deleteConversation(conversationId) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "DELETE",
    },
    DEFAULT_TIMEOUT_MS
  );
}

export function renameConversation(conversationId, title) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ title }),
    },
    DEFAULT_TIMEOUT_MS
  );
}

export function pinConversation(conversationId, pinned) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}/pin`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ pinned }),
    },
    DEFAULT_TIMEOUT_MS
  );
}
