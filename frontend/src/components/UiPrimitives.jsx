/**
 * Purpose: Reusable accessible UI primitives and safe Markdown renderer.
 *
 * Security rule: `SafeMarkdown` converts headings, bold text, inline code,
 * fenced code blocks, and lists strictly into React JSX elements — NEVER
 * `dangerouslySetInnerHTML`, eliminating XSS from LLM or PDF text.
 */

import React from "react";

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatDate(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function formatMs(val) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
  const num = Number(val);
  return num >= 1000 ? `${(num / 1000).toFixed(2)} s` : `${num.toFixed(0)} ms`;
}

export function docStatusMeta(status) {
  switch (status) {
    case "completed":
      return { label: "Ready", tone: "ok" };
    case "extracted":
      return { label: "Needs Indexing", tone: "info" };
    case "extracted_with_warnings":
      return { label: "Needs Indexing (Warnings)", tone: "warn" };
    case "failed":
    case "cleanup_failed":
      return { label: status === "cleanup_failed" ? "Cleanup Failed" : "Failed", tone: "err" };
    case "processing":
    case "extracting":
    case "chunking":
    case "embedding":
    case "storing":
    case "deleting":
      return { label: status.charAt(0).toUpperCase() + status.slice(1), tone: "warn" };
    default:
      return { label: status || "Unknown", tone: "neutral" };
  }
}

export function StatusPill({ label, tone = "neutral" }) {
  return (
    <span className={`pill tone-${tone}`}>
      <span className="pill__dot" />
      {label}
    </span>
  );
}

export function Badge({ children, tone = "neutral", className = "" }) {
  return <span className={`badge tone-${tone} ${className}`}>{children}</span>;
}

export function SkeletonRows({ count = 3 }) {
  return (
    <div className="stack-sm" aria-busy="true">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="skeleton" style={{ height: 42, width: "100%" }} />
      ))}
    </div>
  );
}

export function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="empty-state">
      {Icon && (
        <div className="empty-state__icon">
          <Icon size={24} />
        </div>
      )}
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}

export function ConfirmDialog({ title, description, confirmLabel = "Confirm", danger = false, onConfirm, onCancel }) {
  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal-box">
        <h3 style={{ marginBottom: "0.5rem" }}>{title}</h3>
        <p style={{ color: "var(--text-muted)", fontSize: "0.92rem", marginBottom: "1.35rem" }}>
          {description}
        </p>
        <div className="row-wrap" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn btn--secondary" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className={`btn ${danger ? "btn--danger" : "btn--primary"}`}
            onClick={onConfirm}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

function renderInline(text, keyPrefix) {
  // Split safely on **bold** and `code` tokens only
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={key}>{part.slice(1, -1)}</code>;
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export function SafeMarkdown({ text }) {
  const raw = String(text || "");
  if (!raw.trim()) return null;

  const blocks = [];
  const fenceSplit = raw.split(/```/);

  fenceSplit.forEach((segment, segIdx) => {
    if (segIdx % 2 === 1) {
      // Fenced code block
      const lines = segment.split("\n");
      const codeBody = lines.length > 1 && /^[a-zA-Z0-9_+-]+$/.test(lines[0].trim())
        ? lines.slice(1).join("\n")
        : segment;
      blocks.push(
        <pre key={`code-${segIdx}`}>
          <code>{codeBody.trim()}</code>
        </pre>
      );
      return;
    }

    const lines = segment.split("\n");
    let listItems = [];
    let listType = null;

    const flushList = (keyTag) => {
      if (!listItems.length) return;
      if (listType === "ol") {
        blocks.push(
          <ol key={`ol-${segIdx}-${keyTag}`}>
            {listItems.map((it, i) => (
              <li key={i}>{renderInline(it, `oli-${segIdx}-${keyTag}-${i}`)}</li>
            ))}
          </ol>
        );
      } else {
        blocks.push(
          <ul key={`ul-${segIdx}-${keyTag}`}>
            {listItems.map((it, i) => (
              <li key={i}>{renderInline(it, `uli-${segIdx}-${keyTag}-${i}`)}</li>
            ))}
          </ul>
        );
      }
      listItems = [];
      listType = null;
    };

    lines.forEach((line, i) => {
      const trimmed = line.trim();
      if (!trimmed) {
        flushList(i);
        return;
      }
      if (/^#{1,3}\s+/.test(trimmed)) {
        flushList(i);
        blocks.push(
          <h4 key={`h-${segIdx}-${i}`} style={{ marginTop: "0.55rem", fontSize: "0.98rem" }}>
            {renderInline(trimmed.replace(/^#{1,3}\s+/, ""), `hi-${segIdx}-${i}`)}
          </h4>
        );
        return;
      }
      if (/^[-*•]\s+/.test(trimmed)) {
        if (listType && listType !== "ul") flushList(i);
        listType = "ul";
        listItems.push(trimmed.replace(/^[-*•]\s+/, ""));
        return;
      }
      if (/^\d+\.\s+/.test(trimmed)) {
        if (listType && listType !== "ol") flushList(i);
        listType = "ol";
        listItems.push(trimmed.replace(/^\d+\.\s+/, ""));
        return;
      }
      flushList(i);
      blocks.push(<p key={`p-${segIdx}-${i}`}>{renderInline(trimmed, `pi-${segIdx}-${i}`)}</p>);
    });
    flushList("end");
  });

  return <div className="msg__prose">{blocks}</div>;
}
