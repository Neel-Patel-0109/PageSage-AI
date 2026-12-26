/**
 * Purpose: Main Dashboard view showing live document metrics, service readiness,
 * measured request latency averages, and quick actions (zero hardcoded stats).
 */

import React, { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  FileText,
  MessageSquare,
  RefreshCw,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import {
  EmptyState,
  SkeletonRows,
  StatusPill,
  docStatusMeta,
  formatDate,
  formatMs,
} from "../components/UiPrimitives";

export default function DashboardPage({ onNavigate, onOpenDoc }) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [monitoring, setMonitoring] = useState(null);
  const [health, setHealth] = useState(null);
  const [chatHealth, setChatHealth] = useState(null);
  const [retHealth, setRetHealth] = useState(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mon, sys, chat, ret] = await Promise.all([
        api.getMonitoring(),
        api.getHealth(),
        api.getChatHealth().catch(() => null),
        api.getRetrievalHealth().catch(() => null),
      ]);
      setMonitoring(mon);
      setHealth(sys);
      setChatHealth(chat);
      setRetHealth(ret);
    } catch (err) {
      setError(err.message || "Unable to reach backend services.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="stack">
        <div className="card">
          <SkeletonRows count={4} />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card">
        <div className="callout callout--err">{error}</div>
        <button type="button" className="btn btn--secondary" style={{ marginTop: "1rem" }} onClick={loadData}>
          <RefreshCw size={15} /> Retry
        </button>
      </div>
    );
  }

  const docs = monitoring?.documents || {};
  const convs = monitoring?.conversations || {};
  const lat = monitoring?.chat_latency || {};
  const recent = monitoring?.recent_documents || [];

  return (
    <div className="stack">
      <div className="card" style={{ background: "var(--accent-gradient-soft)", borderColor: "rgba(99,91,255,0.18)" }}>
        <div className="row-wrap" style={{ justifyContent: "space-between" }}>
          <div>
            <h2 style={{ fontSize: "1.45rem", marginBottom: "0.25rem" }}>Welcome to PageSage AI</h2>
            <p style={{ color: "var(--text-secondary)", fontSize: "0.94rem" }}>
              Upload your PDFs, index them once, and ask grounded questions with verified page citations.
            </p>
          </div>
          <div className="row-wrap">
            <button type="button" className="btn btn--primary" onClick={() => onNavigate("upload")}>
              <UploadCloud size={16} /> Upload PDF
            </button>
            <button type="button" className="btn btn--secondary" onClick={() => onNavigate("chat")}>
              <MessageSquare size={16} /> Start Chat
            </button>
            <button type="button" className="btn btn--ghost btn--icon" title="Refresh" onClick={loadData}>
              <RefreshCw size={16} />
            </button>
          </div>
        </div>
      </div>

      <div className="grid-4">
        <div className="stat-card">
          <div className="stat-card__label">Total Documents <FileText size={16} color="#635BFF" /></div>
          <div className="stat-card__value">{docs.total ?? 0}</div>
          <div className="stat-card__hint">{docs.total_pages ?? 0} total pages stored</div>
        </div>
        <div className="stat-card">
          <div className="stat-card__label">Ready for Search <CheckCircle2 size={16} color="#0F766E" /></div>
          <div className="stat-card__value" style={{ color: "var(--ok-text)" }}>{docs.completed ?? 0}</div>
          <div className="stat-card__hint">{docs.total_embeddings ?? 0} vectors in ChromaDB</div>
        </div>
        <div className="stat-card">
          <div className="stat-card__label">Processing / Failed <Activity size={16} color="#B45309" /></div>
          <div className="stat-card__value">
            {(docs.processing ?? 0)} <span style={{ fontSize: "1.1rem", color: "var(--err-text)" }}>/ {docs.failed ?? 0}</span>
          </div>
          <div className="stat-card__hint">{docs.extracted ?? 0} awaiting indexing</div>
        </div>
        <div className="stat-card">
          <div className="stat-card__label">Saved Conversations <Clock size={16} color="#398BFF" /></div>
          <div className="stat-card__value">{convs.total_conversations ?? 0}</div>
          <div className="stat-card__hint">
            Avg chat time: {lat.measured_requests ? formatMs(lat.avg_total_ms) : "No chats yet"}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card__header">
            <div>
              <h3 className="card__title">Live System Readiness</h3>
              <p className="card__subtitle">Real connectivity checks — no simulated statuses</p>
            </div>
            <button type="button" className="btn btn--secondary btn--sm" onClick={() => onNavigate("settings")}>
              Manage
            </button>
          </div>
          <div className="stack-sm">
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span style={{ fontWeight: 500 }}>FastAPI & SQLite</span>
              <StatusPill
                label={health?.database?.available ? "Available" : "Unavailable"}
                tone={health?.database?.available ? "ok" : "err"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span style={{ fontWeight: 500 }}>ChromaDB Vector Store</span>
              <StatusPill
                label={retHealth?.chroma_available ? `${retHealth.chroma_chunk_count} vectors` : "Unavailable"}
                tone={retHealth?.chroma_available ? "ok" : "err"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span style={{ fontWeight: 500 }}>Ollama Local LLM</span>
              <StatusPill
                label={
                  chatHealth?.ollama_available
                    ? chatHealth.model_installed
                      ? `${chatHealth.model_name} ready`
                      : `${chatHealth.model_name} missing`
                    : "Offline"
                }
                tone={
                  chatHealth?.ollama_available && chatHealth?.model_installed
                    ? "ok"
                    : chatHealth?.ollama_available
                    ? "warn"
                    : "err"
                }
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0" }}>
              <span style={{ fontWeight: 500 }}>Tesseract OCR</span>
              <StatusPill
                label={health?.tesseract?.available ? "Installed" : "Not Installed"}
                tone={health?.tesseract?.available ? "ok" : "warn"}
              />
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card__header">
            <div>
              <h3 className="card__title">Recent Documents</h3>
              <p className="card__subtitle">Click any document to open the PDF viewer</p>
            </div>
            <button type="button" className="btn btn--secondary btn--sm" onClick={() => onNavigate("library")}>
              View All
            </button>
          </div>
          {recent.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No PDFs uploaded yet"
              description="Upload your first PDF to extract text, tables, and build searchable local vectors."
              action={
                <button type="button" className="btn btn--primary btn--sm" onClick={() => onNavigate("upload")}>
                  Upload First PDF
                </button>
              }
            />
          ) : (
            <div className="stack-sm">
              {recent.map((doc) => {
                const st = docStatusMeta(doc.processing_status);
                return (
                  <button
                    key={doc.document_id}
                    type="button"
                    className="conv-item"
                    style={{ padding: "0.65rem 0.75rem", border: "1px solid var(--border)" }}
                    onClick={() => onOpenDoc(doc.document_id, 1)}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="conv-item__title">{doc.original_filename}</div>
                      <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                        {doc.total_pages} page(s) · {formatDate(doc.updated_at)}
                      </div>
                    </div>
                    <StatusPill label={st.label} tone={st.tone} />
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
