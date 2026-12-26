/**
 * Purpose: Complete multi-PDF Document Library with search, status filtering,
 * one-click indexing/retry, PDF viewer launch, and confirmed safe deletion.
 */

import React, { useEffect, useMemo, useState } from "react";
import {
  Eye,
  FileText,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import {
  ConfirmDialog,
  EmptyState,
  SkeletonRows,
  StatusPill,
  docStatusMeta,
  formatBytes,
  formatDate,
} from "../components/UiPrimitives";

const FILTER_TABS = [
  { id: "all", label: "All" },
  { id: "completed", label: "Ready" },
  { id: "extracted", label: "Needs Indexing" },
  { id: "processing", label: "Processing" },
  { id: "failed", label: "Failed" },
];

export default function LibraryPage({ onNavigate, onOpenDoc }) {
  const toast = useToast();
  const [docs, setDocs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [indexingId, setIndexingId] = useState(null);
  const [confirmDoc, setConfirmDoc] = useState(null);

  const loadDocs = async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const res = await api.listDocuments();
      setDocs(Array.isArray(res.documents) ? res.documents : []);
    } catch (err) {
      if (!silent) toast(err.message || "Failed to load documents.", "err");
    } finally {
      if (!silent) setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  // Automatically refresh every 4s while background auto-indexing is running
  useEffect(() => {
    const activeStates = new Set(["processing", "extracting", "chunking", "embedding", "storing", "deleting"]);
    const hasActive = docs.some((d) => activeStates.has(d.processing_status));
    if (!hasActive) return undefined;
    const timer = window.setInterval(() => loadDocs(true), 4000);
    return () => window.clearInterval(timer);
  }, [docs]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return docs.filter((d) => {
      if (q && !String(d.original_filename || "").toLowerCase().includes(q)) return false;
      if (filter === "all") return true;
      if (filter === "completed") return d.processing_status === "completed";
      if (filter === "extracted") {
        return ["extracted", "extracted_with_warnings"].includes(d.processing_status);
      }
      if (filter === "failed") {
        return d.processing_status === "failed" || d.processing_status === "cleanup_failed";
      }
      if (filter === "processing") {
        return ["processing", "extracting", "chunking", "embedding", "storing", "deleting"].includes(
          d.processing_status
        );
      }
      return true;
    });
  }, [docs, search, filter]);

  const handleIndex = async (doc) => {
    setIndexingId(doc.document_id);
    toast(`Indexing ${doc.original_filename} on CPU…`, "info");
    try {
      await api.embedDocument(doc.document_id);
      toast(`${doc.original_filename} is ready for AI search!`, "ok");
      await loadDocs();
    } catch (err) {
      toast(err.message || "Indexing failed.", "err", 5500);
      await loadDocs();
    } finally {
      setIndexingId(null);
    }
  };

  const handleDeleteConfirm = async () => {
    if (!confirmDoc) return;
    const target = confirmDoc;
    setConfirmDoc(null);
    try {
      await api.deleteDocument(target.document_id);
      toast(`Deleted ${target.original_filename}. Other PDFs preserved.`, "ok");
      await loadDocs();
    } catch (err) {
      toast(err.message || "Deletion failed.", "err", 5500);
      await loadDocs();
    }
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card__header">
          <div>
            <h2 className="card__title">Document Library</h2>
            <p className="card__subtitle">
              All PDFs live in one persistent ChromaDB collection — deleting one never affects others.
            </p>
          </div>
          <div className="row-wrap">
            <button type="button" className="btn btn--secondary btn--sm" onClick={loadDocs}>
              <RefreshCw size={14} /> Refresh
            </button>
            <button type="button" className="btn btn--primary btn--sm" onClick={() => onNavigate("upload")}>
              <UploadCloud size={14} /> Upload PDF
            </button>
          </div>
        </div>

        <div className="row-wrap" style={{ justifyContent: "space-between", marginBottom: "1rem" }}>
          <div className="row-wrap" style={{ gap: "0.35rem" }}>
            {FILTER_TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`btn btn--sm ${filter === t.id ? "btn--primary" : "btn--secondary"}`}
                onClick={() => setFilter(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>
          <div style={{ position: "relative", minWidth: 240, maxWidth: 320, flex: 1 }}>
            <Search
              size={15}
              style={{
                position: "absolute",
                left: "0.75rem",
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--text-muted)",
              }}
            />
            <input
              type="search"
              className="input"
              style={{ paddingLeft: "2.25rem" }}
              placeholder="Search by filename…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
        </div>

        {loading ? (
          <SkeletonRows count={4} />
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={FileText}
            title={docs.length === 0 ? "Your library is empty" : "No matching documents"}
            description={
              docs.length === 0
                ? "Upload one or more PDF documents to start building your local knowledge base."
                : "Try clearing the search query or switching status filters."
            }
            action={
              docs.length === 0 ? (
                <button type="button" className="btn btn--primary" onClick={() => onNavigate("upload")}>
                  Upload PDF
                </button>
              ) : null
            }
          />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Pages</th>
                  <th>Size</th>
                  <th>Status</th>
                  <th>Uploaded</th>
                  <th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((doc) => {
                  const st = docStatusMeta(doc.processing_status);
                  const canIndex = ["extracted", "extracted_with_warnings", "failed"].includes(doc.processing_status);
                  return (
                    <tr key={doc.document_id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{doc.original_filename}</div>
                        <div className="mono" style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                          {doc.stored_embedding_count || 0} indexed chunks
                          {doc.warning_count > 0 ? ` · ${doc.warning_count} warning(s)` : ""}
                        </div>
                        {doc.error_message && (
                          <div style={{ fontSize: "0.76rem", color: "var(--err-text)", marginTop: "0.2rem" }}>
                            {doc.error_message}
                          </div>
                        )}
                      </td>
                      <td>{doc.total_pages}</td>
                      <td>{formatBytes(doc.file_size_bytes)}</td>
                      <td><StatusPill label={st.label} tone={st.tone} /></td>
                      <td style={{ color: "var(--text-muted)", fontSize: "0.82rem" }}>
                        {formatDate(doc.created_at)}
                      </td>
                      <td>
                        <div className="row-wrap" style={{ justifyContent: "flex-end", gap: "0.4rem" }}>
                          {canIndex && (
                            <button
                              type="button"
                              className="btn btn--primary btn--sm"
                              disabled={indexingId === doc.document_id}
                              onClick={() => handleIndex(doc)}
                            >
                              <Sparkles size={13} />
                              {indexingId === doc.document_id ? "Indexing…" : "Index"}
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn btn--secondary btn--sm"
                            onClick={() => onOpenDoc(doc.document_id, 1)}
                          >
                            <Eye size={13} /> View
                          </button>
                          <button
                            type="button"
                            className="btn btn--danger btn--sm"
                            aria-label={`Delete ${doc.original_filename}`}
                            onClick={() => setConfirmDoc(doc)}
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {confirmDoc && (
        <ConfirmDialog
          title="Delete Document?"
          description={`Remove "${confirmDoc.original_filename}" along with its stored vectors, extracted JSON, and metadata. All other PDFs in your library will remain untouched.`}
          confirmLabel="Delete PDF"
          danger
          onConfirm={handleDeleteConfirm}
          onCancel={() => setConfirmDoc(null)}
        />
      )}
    </div>
  );
}
