/**
 * Purpose: Centralized API client for PageSage AI React frontend.
 *
 * Connects strictly to REAL FastAPI endpoints (zero mock data or fake metrics).
 * Provides readable errors extracted from FastAPI `detail` / `error` payloads.
 */

async function request(path, options = {}) {
  const res = await fetch(path, options);
  const contentType = res.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("application/json")) {
    data = await res.json();
  } else {
    const text = await res.text();
    data = { detail: text };
  }

  if (!res.ok) {
    const message = data?.detail || data?.message || data?.error || `Request failed (${res.status})`;
    const err = new Error(message);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export const api = {
  // System Health & Monitoring
  getHealth: () => request("/api/health"),
  getMonitoring: () => request("/api/monitoring"),
  getStorageStats: () => request("/api/storage/stats"),
  getSettings: () => request("/api/settings"),
  updateSettings: (payload) =>
    request("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // Documents & Ingestion (Phase 2 & 3)
  listDocuments: () => request("/api/documents"),
  getDocumentDetail: (docId) => request(`/api/documents/${encodeURIComponent(docId)}`),
  getDocumentPage: (docId, pageNum) =>
    request(`/api/documents/${encodeURIComponent(docId)}/pages/${pageNum}`),
  getPdfFileUrl: (docId) => `/api/documents/${encodeURIComponent(docId)}/file`,
  getEmbeddingStatus: (docId) =>
    request(`/api/documents/${encodeURIComponent(docId)}/embedding-status`),
  getDocumentChunks: (docId, includeVectors = false) =>
    request(`/api/documents/${encodeURIComponent(docId)}/chunks?include_vectors=${includeVectors ? "true" : "false"}`),
  embedDocument: (docId) =>
    request(`/api/documents/${encodeURIComponent(docId)}/embed`, { method: "POST" }),
  deleteDocument: (docId) =>
    request(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }),

  uploadPdfWithProgress: (file, onProgress, autoIndex = true) =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const form = new FormData();
      form.append("file", file);
      form.append("auto_index", autoIndex ? "true" : "false");
      xhr.open("POST", "/api/upload");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && typeof onProgress === "function") {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };
      xhr.onload = () => {
        let data = {};
        try {
          data = JSON.parse(xhr.responseText || "{}");
        } catch {
          data = { detail: xhr.responseText || "Upload failed" };
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          const err = new Error(data.detail || data.error || `Upload failed (${xhr.status})`);
          err.status = xhr.status;
          err.payload = data;
          reject(err);
        }
      };
      xhr.onerror = () => reject(new Error("Network error while uploading PDF."));
      xhr.send(form);
    }),

  // Hybrid Retrieval (Phase 4 & 6)
  getRetrievalHealth: () => request("/api/retrieval/health"),
  searchHybrid: (payload) =>
    request("/api/retrieval/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // Grounded Chat & Persistent Conversations (Phase 5 & 7)
  getChatHealth: () => request("/api/chat/health"),
  askQuestion: (payload) =>
    request("/api/chat/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listConversations: () => request("/api/conversations"),
  createConversation: (payload = {}) =>
    request("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getConversation: (convId) => request(`/api/conversations/${encodeURIComponent(convId)}`),
  deleteConversation: (convId) =>
    request(`/api/conversations/${encodeURIComponent(convId)}`, { method: "DELETE" }),
};
