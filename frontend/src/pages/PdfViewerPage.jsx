/**
 * Purpose: Integrated PDF Viewer & Extracted Content Inspector (Stage 7.4).
 *
 * Displays the real original PDF via `/api/documents/{id}/file#page=N&zoom=Z`
 * alongside page-level extracted text, tables, OCR indicators, warnings, and
 * indexed chunks — enabling instant citation-based verification.
 */

import React, { useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileSearch,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import {
  Badge,
  EmptyState,
  SkeletonRows,
  StatusPill,
  docStatusMeta,
  formatBytes,
} from "../components/UiPrimitives";

export default function PdfViewerPage({ targetDocId, targetPage, onSelectDoc }) {
  const toast = useToast();
  const [docs, setDocs] = useState([]);
  const [docId, setDocId] = useState(targetDocId || "");
  const [detail, setDetail] = useState(null);
  const [pageNum, setPageNum] = useState(targetPage || 1);
  const [zoom, setZoom] = useState(100);
  const [pageData, setPageData] = useState(null);
  const [chunks, setChunks] = useState(null);
  const [activeTab, setActiveTab] = useState("text");
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [loadingPage, setLoadingPage] = useState(false);

  useEffect(() => {
    api
      .listDocuments()
      .then((res) => {
        const list = Array.isArray(res.documents) ? res.documents : [];
        setDocs(list);
        if (!targetDocId && !docId && list.length > 0) {
          setDocId(list[0].document_id);
        }
      })
      .catch((err) => toast(err.message || "Could not load document list.", "err"))
      .finally(() => setLoadingDocs(false));
  }, []);

  useEffect(() => {
    if (targetDocId) setDocId(targetDocId);
    if (targetPage && targetPage >= 1) setPageNum(targetPage);
  }, [targetDocId, targetPage]);

  useEffect(() => {
    if (!docId) {
      setDetail(null);
      setChunks(null);
      return;
    }
    let active = true;
    api
      .getDocumentDetail(docId)
      .then((res) => {
        if (!active) return;
        setDetail(res);
        const maxP = res?.document?.total_pages || 1;
        setPageNum((p) => Math.min(Math.max(1, targetPage && docId === targetDocId ? targetPage : p), maxP));
      })
      .catch((err) => toast(err.message || "Could not load PDF details.", "err"));
    api
      .getDocumentChunks(docId, false)
      .then((res) => {
        if (active) setChunks(res);
      })
      .catch(() => {
        if (active) setChunks(null);
      });
    return () => {
      active = false;
    };
  }, [docId]);

  useEffect(() => {
    if (!docId || pageNum < 1) return;
    let active = true;
    setLoadingPage(true);
    api
      .getDocumentPage(docId, pageNum)
      .then((res) => {
        if (active) setPageData(res?.page || null);
      })
      .catch(() => {
        if (active) setPageData(null);
      })
      .finally(() => {
        if (active) setLoadingPage(false);
      });
    return () => {
      active = false;
    };
  }, [docId, pageNum]);

  if (loadingDocs) {
    return (
      <div className="card">
        <SkeletonRows count={5} />
      </div>
    );
  }

  if (docs.length === 0) {
    return (
      <div className="card">
        <EmptyState
          icon={FileSearch}
          title="No PDFs to inspect yet"
          description="Upload a PDF document first to view its original pages and extracted content."
        />
      </div>
    );
  }

  const totalPages = detail?.document?.total_pages || 1;
  const st = docStatusMeta(detail?.document?.processing_status);
  const fileUrl = docId ? `${api.getPdfFileUrl(docId)}#page=${pageNum}&zoom=${zoom}` : "";
  const rawOpenUrl = docId ? `${api.getPdfFileUrl(docId)}#page=${pageNum}` : "#";
  const tables = pageData?.tables || [];
  const warnings = detail?.warnings || [];

  return (
    <div className="stack">
      <div className="card" style={{ padding: "1rem 1.25rem" }}>
        <div className="row-wrap" style={{ justifyContent: "space-between" }}>
          <div className="row-wrap" style={{ flex: 1, minWidth: 220 }}>
            <select
              className="select"
              style={{ maxWidth: 340 }}
              aria-label="Select PDF document"
              value={docId}
              onChange={(e) => {
                setDocId(e.target.value);
                setPageNum(1);
                if (onSelectDoc) onSelectDoc(e.target.value, 1);
              }}
            >
              {docs.map((d) => (
                <option key={d.document_id} value={d.document_id}>
                  {d.original_filename} ({d.total_pages}p)
                </option>
              ))}
            </select>
            {detail?.document && (
              <>
                <StatusPill label={st.label} tone={st.tone} />
                <Badge tone="neutral">{formatBytes(detail.document.file_size_bytes)}</Badge>
              </>
            )}
          </div>

          <div className="row-wrap">
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              disabled={pageNum <= 1}
              onClick={() => setPageNum((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft size={15} /> Prev
            </button>
            <div className="row-wrap" style={{ gap: "0.35rem" }}>
              <input
                type="number"
                className="input mono"
                style={{ width: 66, padding: "0.38rem 0.5rem", textAlign: "center" }}
                min={1}
                max={totalPages}
                value={pageNum}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 1 && v <= totalPages) setPageNum(v);
                }}
              />
              <span style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>/ {totalPages}</span>
            </div>
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              disabled={pageNum >= totalPages}
              onClick={() => setPageNum((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight size={15} />
            </button>
            <button
              type="button"
              className="btn btn--secondary btn--icon"
              title="Zoom out"
              onClick={() => setZoom((z) => Math.max(50, z - 25))}
            >
              <ZoomOut size={15} />
            </button>
            <span className="mono" style={{ fontSize: "0.78rem", minWidth: 42, textAlign: "center" }}>
              {zoom}%
            </span>
            <button
              type="button"
              className="btn btn--secondary btn--icon"
              title="Zoom in"
              onClick={() => setZoom((z) => Math.min(250, z + 25))}
            >
              <ZoomIn size={15} />
            </button>
            <a href={rawOpenUrl} target="_blank" rel="noreferrer" className="btn btn--secondary btn--sm">
              <ExternalLink size={14} /> Open
            </a>
          </div>
        </div>
      </div>

      <div className="viewer-grid">
        <div className="card" style={{ padding: "0.85rem" }}>
          <div className="pdf-frame-wrap">
            {fileUrl ? (
              <iframe
                key={`${docId}-${pageNum}-${zoom}`}
                src={fileUrl}
                title={detail?.document?.original_filename || "PDF Viewer"}
                className="pdf-frame"
              />
            ) : (
              <EmptyState icon={FileSearch} title="Select a document" description="Choose a PDF above." />
            )}
          </div>
        </div>

        <div className="card">
          <div className="tab-bar">
            <button
              type="button"
              className={`tab-btn ${activeTab === "text" ? "tab-btn--active" : ""}`}
              onClick={() => setActiveTab("text")}
            >
              Extracted Text
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "tables" ? "tab-btn--active" : ""}`}
              onClick={() => setActiveTab("tables")}
            >
              Tables ({tables.length})
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "chunks" ? "tab-btn--active" : ""}`}
              onClick={() => setActiveTab("chunks")}
            >
              Chunks ({chunks?.chunks?.length || 0})
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "warnings" ? "tab-btn--active" : ""}`}
              onClick={() => setActiveTab("warnings")}
            >
              Warnings ({warnings.length})
            </button>
          </div>

          {activeTab === "text" && (
            <div className="stack-sm">
              <div className="row-wrap">
                <Badge tone="indigo">Page {pageNum}</Badge>
                {pageData?.extraction_method && (
                  <Badge tone={pageData.extraction_method.includes("ocr") ? "warn" : "ok"}>
                    Method: {pageData.extraction_method}
                  </Badge>
                )}
              </div>
              <div className="callout callout--info" style={{ fontSize: "0.78rem" }}>
                Extracted text (and OCR on scans) may differ from the original visual PDF layout.
              </div>
              {loadingPage ? (
                <SkeletonRows count={4} />
              ) : (
                <pre className="extract-pre">
                  {pageData?.cleaned_content || pageData?.raw_content || "No text extracted for this page."}
                </pre>
              )}
            </div>
          )}

          {activeTab === "tables" && (
            <div className="stack-sm">
              {tables.length === 0 ? (
                <p style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>
                  No structured tables detected on page {pageNum}.
                </p>
              ) : (
                tables.map((t, idx) => (
                  <div key={idx}>
                    <div style={{ fontWeight: 600, fontSize: "0.84rem", marginBottom: "0.35rem" }}>
                      Table {idx + 1}
                    </div>
                    <pre className="extract-pre">{t.markdown || JSON.stringify(t, null, 2)}</pre>
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "chunks" && (
            <div className="stack-sm" style={{ maxHeight: 490, overflowY: "auto" }}>
              {!chunks?.chunks?.length ? (
                <p style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>
                  No chunk preview available yet.
                </p>
              ) : (
                chunks.chunks.map((c) => (
                  <div
                    key={c.chunk_id}
                    style={{
                      border: "1px solid var(--border)",
                      borderRadius: "var(--radius-sm)",
                      padding: "0.7rem",
                      background: "#fafbff",
                    }}
                  >
                    <div className="row-wrap" style={{ marginBottom: "0.35rem" }}>
                      <Badge tone="neutral" className="mono">{c.chunk_id}</Badge>
                      <Badge tone="info">p.{c.page_number}</Badge>
                    </div>
                    <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", whiteSpace: "pre-wrap" }}>
                      {c.text}
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "warnings" && (
            <div className="stack-sm" style={{ maxHeight: 490, overflowY: "auto" }}>
              {warnings.length === 0 ? (
                <p style={{ color: "var(--ok-text)", fontSize: "0.9rem" }}>No extraction warnings.</p>
              ) : (
                warnings.map((w, i) => (
                  <div key={i} className="callout callout--warn" style={{ fontSize: "0.82rem" }}>
                    <strong>{w.page_number ? `p.${w.page_number}` : w.stage}:</strong> {w.message}
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
