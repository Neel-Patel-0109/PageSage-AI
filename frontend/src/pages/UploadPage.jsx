/**
 * Purpose: Multi-PDF upload screen supporting drag-and-drop, file browsing,
 * real XHR upload progress, duplicate detection notices, and one-click indexing.
 */

import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileUp, Loader2, Sparkles, UploadCloud } from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import { Badge, formatBytes } from "../components/UiPrimitives";

export default function UploadPage({ onNavigate, onOpenDoc }) {
  const inputRef = useRef(null);
  const toast = useToast();
  const [dragging, setDragging] = useState(false);
  const [items, setItems] = useState([]);
  const [busy, setBusy] = useState(false);
  const [autoIndex, setAutoIndex] = useState(true);
  const timersRef = useRef([]);

  useEffect(() => {
    return () => {
      timersRef.current.forEach((id) => window.clearInterval(id));
      timersRef.current = [];
    };
  }, []);

  const updateItem = (id, patch) => {
    setItems((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)));
  };

  const pollIndexingStatus = (itemId, docId, filename) => {
    const timer = window.setInterval(async () => {
      try {
        const st = await api.getEmbeddingStatus(docId);
        const status = st?.processing_status;
        if (status === "completed") {
          window.clearInterval(timer);
          updateItem(itemId, {
            state: "completed",
            message: `Ready for AI search! Stored ${st.stored_embedding_count ?? st.chunk_count ?? 0} chunks.`,
          });
          toast(`${filename} is now searchable!`, "ok");
        } else if (status === "failed" || status === "cleanup_failed") {
          window.clearInterval(timer);
          updateItem(itemId, {
            state: "error",
            message: st.error_message || "Background indexing failed. Retry from Document Library.",
          });
          toast(`Indexing failed for ${filename}`, "err");
        } else if (status) {
          updateItem(itemId, {
            state: "indexing",
            message: `Auto-indexing in background (${status})…`,
          });
        }
      } catch {
        // Keep polling gently if a transient request fails
      }
    }, 3000);
    timersRef.current.push(timer);
  };

  const handleFiles = async (fileList) => {
    const rawFiles = Array.from(fileList || []).filter((f) => f && f.name);
    if (!rawFiles.length || busy) return;

    // Client-side PDF-only filter (backend also validates %PDF- magic header & integrity)
    const files = [];
    const rejected = [];
    for (const f of rawFiles) {
      const isPdfExt = f.name.toLowerCase().endsWith(".pdf");
      const isPdfMime = !f.type || f.type === "application/pdf";
      if (isPdfExt && isPdfMime) {
        files.push(f);
      } else {
        rejected.push(f.name);
      }
    }
    if (rejected.length > 0) {
      const preview = rejected.slice(0, 2).join(", ");
      const extra = rejected.length > 2 ? ` (+${rejected.length - 2} more)` : "";
      toast(`Skipped non-PDF file(s): ${preview}${extra}. Only .pdf files are allowed.`, "warn", 5000);
    }
    if (!files.length) return;

    const queued = files.map((file, idx) => ({
      id: `${Date.now()}_${idx}_${file.name}`,
      file,
      name: file.name,
      size: file.size,
      progress: 0,
      state: "queued",
      message: "Waiting to upload…",
      docId: null,
      warnings: [],
      pages: null,
    }));
    setItems((prev) => [...queued, ...prev]);
    setBusy(true);

    // Upload sequentially to respect PROCESSING_CONCURRENCY=1 on 16 GB CPU laptops
    for (const q of queued) {
      updateItem(q.id, { state: "uploading", message: "Uploading & extracting PDF…" });
      try {
        const res = await api.uploadPdfWithProgress(q.file, (pct) => {
          updateItem(q.id, { progress: pct });
        }, autoIndex);
        if (res.auto_index_queued) {
          updateItem(q.id, {
            state: "indexing",
            progress: 100,
            docId: res.document_id,
            pages: res.total_pages,
            warnings: res.warnings || [],
            message: `Extracted ${res.total_pages} page(s). Auto-indexing queued in background…`,
          });
          pollIndexingStatus(q.id, res.document_id, q.name);
          toast(`Uploaded ${q.name} — auto-indexing started`, "ok");
        } else {
          updateItem(q.id, {
            state: "uploaded",
            progress: 100,
            docId: res.document_id,
            pages: res.total_pages,
            warnings: res.warnings || [],
            message: `Extracted ${res.total_pages} page(s). Ready to index manually.`,
          });
          toast(`Uploaded ${q.name}`, "ok");
        }
      } catch (err) {
        const isDup = err.status === 409;
        updateItem(q.id, {
          state: isDup ? "duplicate" : "error",
          progress: 0,
          docId: err.payload?.existing_document_id || null,
          message: err.message || "Upload failed.",
        });
        toast(isDup ? "Duplicate PDF skipped" : err.message || "Upload failed", isDup ? "warn" : "err");
      }
    }
    setBusy(false);
  };

  const handleIndex = async (item) => {
    if (!item.docId) return;
    updateItem(item.id, { state: "indexing", message: "Chunking & embedding on CPU (may take a moment)…" });
    try {
      const res = await api.embedDocument(item.docId);
      updateItem(item.id, {
        state: "completed",
        message: `Ready for AI search! Stored ${res.stored_embedding_count ?? res.chunk_count ?? 0} chunks.`,
      });
      toast(`${item.name} is now searchable!`, "ok");
    } catch (err) {
      updateItem(item.id, { state: "error", message: err.message || "Indexing failed." });
      toast(err.message || "Indexing failed", "err");
    }
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card__header">
          <div>
            <h2 className="card__title">Upload PDF Documents</h2>
            <p className="card__subtitle">
              Add one or multiple PDFs. Existing documents and embeddings are always preserved.
            </p>
          </div>
          <Badge tone="indigo">Max 25 MB · PDF only</Badge>
        </div>

        <label
          className="row-wrap"
          style={{
            marginBottom: "1rem",
            fontSize: "0.88rem",
            fontWeight: 500,
            cursor: "pointer",
            padding: "0.65rem 0.9rem",
            borderRadius: "var(--radius-sm)",
            background: "var(--bg-subtle)",
            border: "1px solid var(--border)",
          }}
        >
          <input
            type="checkbox"
            checked={autoIndex}
            onChange={(e) => setAutoIndex(e.target.checked)}
          />
          <span>
            <strong>Auto-index after upload</strong> — automatically chunks & embeds PDFs in the background (one at a time for 16 GB RAM safety)
          </span>
        </label>

        <div
          className={`dropzone ${dragging ? "dropzone--active" : ""}`}
          aria-label="Drop PDF files here"
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer?.files);
          }}
        >
          <div className="empty-state__icon" style={{ width: 60, height: 60 }}>
            <UploadCloud size={28} />
          </div>
          <h3 style={{ marginBottom: "0.35rem" }}>Drag & drop PDF files here</h3>
          <p style={{ color: "var(--text-muted)", fontSize: "0.9rem", marginBottom: "1rem" }}>
            or click to browse from your computer — duplicates are detected automatically via SHA-256
          </p>
          <button
            type="button"
            className="btn btn--primary"
            disabled={busy}
            onClick={(e) => {
              e.stopPropagation();
              inputRef.current?.click();
            }}
          >
            <FileUp size={16} /> Choose PDF(s)
          </button>
          <input
            ref={inputRef}
            type="file"
            accept=".pdf"
            multiple
            hidden
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {items.length > 0 && (
        <div className="card">
          <div className="card__header">
            <h3 className="card__title">Upload Queue ({items.length})</h3>
            <button type="button" className="btn btn--secondary btn--sm" onClick={() => onNavigate("library")}>
              Open Library
            </button>
          </div>
          <div className="stack-sm">
            {items.map((it) => (
              <div
                key={it.id}
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: "var(--radius-md)",
                  padding: "0.95rem",
                  background: "#fafbff",
                }}
              >
                <div className="row-wrap" style={{ justifyContent: "space-between", marginBottom: "0.45rem" }}>
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: "0.94rem" }}>{it.name}</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      {formatBytes(it.size)} {it.pages ? `· ${it.pages} page(s)` : ""}
                    </div>
                  </div>
                  <div className="row-wrap">
                    {it.state === "completed" && <Badge tone="ok"><CheckCircle2 size={13} /> Ready</Badge>}
                    {it.state === "uploaded" && <Badge tone="info">Extracted</Badge>}
                    {it.state === "duplicate" && <Badge tone="warn">Duplicate</Badge>}
                    {it.state === "error" && <Badge tone="err"><AlertCircle size={13} /> Failed</Badge>}
                    {(it.state === "uploading" || it.state === "indexing") && (
                      <Badge tone="warn"><Loader2 size={13} className="spin" /> {it.state}</Badge>
                    )}
                  </div>
                </div>

                {(it.state === "uploading" || it.state === "uploaded") && (
                  <div className="progress-bar" style={{ marginBottom: "0.5rem" }}>
                    <div className="progress-bar__fill" style={{ width: `${it.progress}%` }} />
                  </div>
                )}

                <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>{it.message}</p>

                {it.warnings?.length > 0 && (
                  <div className="callout callout--warn" style={{ marginTop: "0.55rem", fontSize: "0.8rem" }}>
                    {it.warnings.slice(0, 3).join(" · ")}
                  </div>
                )}

                {it.docId && (
                  <div className="row-wrap" style={{ marginTop: "0.65rem" }}>
                    {it.state === "uploaded" && (
                      <button type="button" className="btn btn--primary btn--sm" onClick={() => handleIndex(it)}>
                        <Sparkles size={14} /> Index for AI Search
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      onClick={() => onOpenDoc(it.docId, 1)}
                    >
                      Inspect PDF
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
