/**
 * Purpose: Complete user-facing AI Chat Workspace backed by the real Phase 6
 * AnswerPipeline and persistent SQLite conversations (Stage 7.3).
 *
 * Features:
 * - Persistent conversation list (create, open, delete — never mixed)
 * - Document scope selector: All PDFs, One PDF, or Multiple PDFs
 * - Enter to send, Shift+Enter newline, empty-query & double-submit guards
 * - Safe React JSX Markdown rendering (zero dangerouslySetInnerHTML)
 * - Clickable backend-validated [S#] citations jumping straight to the PDF page
 * - Honest insufficient-evidence styling, Copy Answer, real latency & tok/s
 */

import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpenCheck,
  Check,
  Cloud,
  Copy,
  Cpu,
  FileText,
  Loader2,
  MessageSquarePlus,
  Send,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import {
  Badge,
  ConfirmDialog,
  EmptyState,
  SafeMarkdown,
  StatusPill,
  formatDate,
  formatMs,
} from "../components/UiPrimitives";

export default function ChatPage({ onOpenDoc }) {
  const toast = useToast();
  const feedEndRef = useRef(null);

  const [chatHealth, setChatHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [completedDocs, setCompletedDocs] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [selectedModelId, setSelectedModelId] = useState(() => {
    try {
      return window.localStorage.getItem("pagesage_chat_model_id") || "";
    } catch {
      return "";
    }
  });

  const providerOptions = Array.isArray(chatHealth?.providers) ? chatHealth.providers : [];
  const activeOption =
    providerOptions.find((p) => p.id === selectedModelId && p.available) ||
    providerOptions.find((p) => p.provider === "ollama") ||
    providerOptions[0] ||
    null;
  const isCloudSelected = Boolean(activeOption?.is_cloud);

  const handleModelChange = (nextId) => {
    setSelectedModelId(nextId);
    try {
      window.localStorage.setItem("pagesage_chat_model_id", nextId);
    } catch {
      // Ignore storage failures in private browsing
    }
  };

  const refreshSidebar = async () => {
    const [convRes, docsRes, healthRes] = await Promise.all([
      api.listConversations().catch(() => ({ conversations: [] })),
      api.listDocuments().catch(() => ({ documents: [] })),
      api.getChatHealth().catch(() => null),
    ]);
    setConversations(Array.isArray(convRes.conversations) ? convRes.conversations : []);
    const allDocs = Array.isArray(docsRes.documents) ? docsRes.documents : [];
    setCompletedDocs(allDocs.filter((d) => d.processing_status === "completed"));
    setChatHealth(healthRes);
    setHealthLoading(false);
  };

  useEffect(() => {
    refreshSidebar();
  }, []);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const openConversation = async (convId) => {
    try {
      const data = await api.getConversation(convId);
      setActiveConvId(convId);
      setMessages(Array.isArray(data.messages) ? data.messages : []);
      setSelectedDocIds(Array.isArray(data.document_ids) ? data.document_ids : []);
    } catch (err) {
      toast(err.message || "Could not load conversation.", "err");
    }
  };

  const handleNewChat = () => {
    setActiveConvId(null);
    setMessages([]);
    setInput("");
  };

  const toggleDoc = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSend = async (e) => {
    if (e) e.preventDefault();
    const query = input.trim();
    if (!query || sending) return;

    setSending(true);
    setInput("");

    // Ensure a persistent conversation exists so reloads preserve every message
    let convId = activeConvId;
    try {
      if (!convId) {
        const created = await api.createConversation({
          title: query.slice(0, 56),
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        });
        convId = created.conversation_id;
        setActiveConvId(convId);
      }
    } catch (err) {
      toast(err.message || "Could not start conversation.", "err");
      setInput(query);
      setSending(false);
      return;
    }

    const tempUserMsg = {
      message_id: `tmp-u-${Date.now()}`,
      role: "user",
      content: query,
      status: "success",
      citations: [],
    };
    setMessages((prev) => [...prev, tempUserMsg]);

    try {
      const res = await api.askQuestion({
        query,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        conversation_id: convId,
        provider: activeOption?.provider || "ollama",
        model: activeOption?.model || null,
      });
      const assistantMsg = {
        message_id: res.message_id || `tmp-a-${Date.now()}`,
        role: "assistant",
        content: res.answer,
        status: res.status,
        insufficient_evidence: res.insufficient_evidence,
        citations: res.citations || [],
        invalid_citation_labels: res.invalid_citation_labels || [],
        timings: res.timings || null,
        generation: res.generation || null,
        warnings: res.warnings || [],
      };
      setMessages((prev) => [...prev, assistantMsg]);
      await refreshSidebar();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          message_id: `tmp-e-${Date.now()}`,
          role: "assistant",
          content:
            err.message ||
            "Failed to generate an answer. Please check your selected model provider and server logs.",
          status: "error",
          insufficient_evidence: false,
          citations: [],
        },
      ]);
      toast(err.message || "Answer request failed.", "err", 5500);
    } finally {
      setSending(false);
    }
  };

  const handleCopy = async (msg) => {
    try {
      await navigator.clipboard.writeText(msg.content || "");
      setCopiedId(msg.message_id);
      setTimeout(() => setCopiedId(null), 1600);
      toast("Answer copied to clipboard", "ok", 2000);
    } catch {
      toast("Copy failed — select text manually.", "warn");
    }
  };

  const handleDeleteConv = async () => {
    if (!deleteTarget) return;
    const id = deleteTarget.conversation_id;
    setDeleteTarget(null);
    try {
      await api.deleteConversation(id);
      if (activeConvId === id) {
        handleNewChat();
      }
      await refreshSidebar();
      toast("Conversation deleted.", "ok");
    } catch (err) {
      toast(err.message || "Delete failed.", "err");
    }
  };

  return (
    <div className="chat-layout">
      <aside className="chat-history" aria-label="Conversation history">
        <button type="button" className="btn btn--primary" style={{ width: "100%" }} onClick={handleNewChat}>
          <MessageSquarePlus size={16} /> New Chat
        </button>

        <div className="chat-history__list">
          {conversations.length === 0 ? (
            <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", padding: "0.75rem 0.25rem", textAlign: "center" }}>
              Your saved conversations will appear here.
            </p>
          ) : (
            conversations.map((c) => (
              <div
                key={c.conversation_id}
                className={`conv-item ${activeConvId === c.conversation_id ? "conv-item--active" : ""}`}
                onClick={() => openConversation(c.conversation_id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter") openConversation(c.conversation_id);
                }}
              >
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div className="conv-item__title">{c.title}</div>
                  <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                    {c.message_count} msg · {formatDate(c.updated_at)}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn--ghost btn--icon"
                  style={{ width: 28, height: 28 }}
                  aria-label="Delete conversation"
                  onClick={(e) => {
                    e.stopPropagation();
                    setDeleteTarget(c);
                  }}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      <section className="chat-panel">
        <div className="chat-panel__header">
          <div className="row-wrap" style={{ justifyContent: "space-between" }}>
            <div className="row-wrap">
              <StatusPill
                label={
                  healthLoading
                    ? "Checking Ollama…"
                    : chatHealth?.ollama_available
                    ? "Ollama Online"
                    : "Ollama Offline"
                }
                tone={
                  healthLoading
                    ? "neutral"
                    : chatHealth?.ollama_available
                    ? "ok"
                    : "err"
                }
              />
              {chatHealth && (
                <StatusPill
                  label={
                    chatHealth.groq_configured
                      ? `Groq Ready`
                      : `Groq Key Not Set`
                  }
                  tone={chatHealth.groq_configured ? "ok" : "neutral"}
                />
              )}
            </div>
            <div className="row-wrap" style={{ gap: "0.45rem" }}>
              {providerOptions.length > 0 && (
                <select
                  className="select"
                  aria-label="Select AI model"
                  value={activeOption?.id || ""}
                  disabled={sending}
                  onChange={(e) => handleModelChange(e.target.value)}
                  style={{
                    width: "auto",
                    minWidth: 210,
                    maxWidth: "100%",
                    padding: "0.34rem 0.65rem",
                    fontSize: "0.79rem",
                    fontWeight: 600,
                  }}
                >
                  {providerOptions.map((opt) => (
                    <option key={opt.id} value={opt.id} disabled={!opt.available && opt.provider === "groq"}>
                      {opt.label}{!opt.available && opt.note ? ` — ${opt.note}` : ""}
                    </option>
                  ))}
                </select>
              )}
              {isCloudSelected ? (
                <Badge tone="warn">
                  <Cloud size={12} /> Cloud · Excerpts sent to Groq
                </Badge>
              ) : (
                <Badge tone="neutral">
                  <Cpu size={12} /> Local · Private
                </Badge>
              )}
              <Badge tone="neutral">
                Scope: {selectedDocIds.length === 0 ? "All Ready PDFs" : `${selectedDocIds.length} selected`}
              </Badge>
            </div>
          </div>

          <div className="row-wrap" style={{ gap: "0.4rem" }}>
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600 }}>
              Search in:
            </span>
            {completedDocs.length === 0 ? (
              <span style={{ fontSize: "0.8rem", color: "var(--warn-text)" }}>
                No indexed PDFs yet — upload & index a PDF first.
              </span>
            ) : (
              <>
                <button
                  type="button"
                  className={`btn btn--sm ${selectedDocIds.length === 0 ? "btn--primary" : "btn--secondary"}`}
                  style={{ padding: "0.26rem 0.6rem", fontSize: "0.76rem" }}
                  onClick={() => setSelectedDocIds([])}
                >
                  All ({completedDocs.length})
                </button>
                {completedDocs.map((d) => {
                  const active = selectedDocIds.includes(d.document_id);
                  return (
                    <button
                      key={d.document_id}
                      type="button"
                      className={`btn btn--sm ${active ? "btn--primary" : "btn--secondary"}`}
                      style={{ padding: "0.26rem 0.6rem", fontSize: "0.76rem" }}
                      onClick={() => toggleDoc(d.document_id)}
                    >
                      <FileText size={12} /> {d.original_filename}
                    </button>
                  );
                })}
              </>
            )}
          </div>
        </div>

        <div className="chat-feed">
          {messages.length === 0 ? (
            <EmptyState
              icon={BookOpenCheck}
              title="Ask grounded questions about your PDFs"
              description="Every answer uses your indexed documents via Hybrid Search with clickable citations linked directly to source pages. Switch between Local Ollama (private) and Cloud Groq (fast) anytime above."
            />
          ) : (
            messages.map((m) => {
              const isUser = m.role === "user";
              const isErr = m.status === "error";
              const isInsuff = !isUser && m.insufficient_evidence;
              const cls = isUser
                ? "msg msg--user"
                : isErr
                ? "msg msg--assistant msg--error"
                : isInsuff
                ? "msg msg--assistant msg--insufficient"
                : "msg msg--assistant";

              return (
                <article key={m.message_id} className={cls}>
                  {isInsuff && (
                    <div className="row-wrap" style={{ fontSize: "0.76rem", fontWeight: 700, marginBottom: "0.35rem" }}>
                      <AlertTriangle size={14} /> Insufficient evidence in uploaded PDFs
                    </div>
                  )}

                  {isUser ? <div>{m.content}</div> : <SafeMarkdown text={m.content} />}

                  {!isUser && m.citations?.length > 0 && (
                    <div className="msg__citations">
                      {m.citations.map((c) => (
                        <button
                          key={`${m.message_id}-${c.source_label}-${c.chunk_id}`}
                          type="button"
                          className="cite-pill"
                          onClick={() => onOpenDoc(c.document_id, c.page_number)}
                        >
                          <FileText size={12} /> [{c.source_label}] {c.filename} · p.{c.page_number}
                        </button>
                      ))}
                    </div>
                  )}

                  {!isUser && m.warnings?.length > 0 && (
                    <div style={{ fontSize: "0.74rem", color: "var(--warn-text)", marginTop: "0.5rem" }}>
                      {m.warnings.join(" · ")}
                    </div>
                  )}

                  {!isUser && !isErr && (
                    <div
                      className="row-wrap"
                      style={{
                        justifyContent: "space-between",
                        marginTop: "0.55rem",
                        fontSize: "0.72rem",
                        color: "var(--text-muted)",
                      }}
                    >
                      <div className="row-wrap" style={{ gap: "0.45rem" }}>
                        {m.generation?.model && (
                          <Badge tone={m.generation.provider === "groq" ? "info" : "neutral"}>
                            {m.generation.provider === "groq" ? <Cloud size={11} /> : <Cpu size={11} />}
                            {m.generation.provider === "groq" ? "Cloud" : "Local"} · {m.generation.model}
                          </Badge>
                        )}
                        {m.timings && <span>Total: {formatMs(m.timings.total_ms)}</span>}
                        {m.timings?.retrieval_ms != null && <span>Ret: {formatMs(m.timings.retrieval_ms)}</span>}
                        {m.generation?.ollama_metrics?.tokens_per_sec && (
                          <span>{m.generation.ollama_metrics.tokens_per_sec} tok/s</span>
                        )}
                      </div>
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        style={{ padding: "0.2rem 0.5rem", fontSize: "0.74rem" }}
                        onClick={() => handleCopy(m)}
                      >
                        {copiedId === m.message_id ? <Check size={12} /> : <Copy size={12} />}
                        {copiedId === m.message_id ? "Copied" : "Copy"}
                      </button>
                    </div>
                  )}
                </article>
              );
            })
          )}

          {sending && (
            <div className="msg msg--assistant" style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem" }}>
              <Loader2 size={16} className="spin" />{" "}
              {isCloudSelected
                ? `Searching PDFs & generating via Groq (${activeOption?.model || "cloud"})…`
                : "Searching PDFs & generating via local Ollama…"}
            </div>
          )}
          <div ref={feedEndRef} />
        </div>

        <form className="chat-composer" onSubmit={handleSend}>
          <textarea
            className="textarea"
            rows={1}
            placeholder="Ask a question about your PDFs…"
            value={input}
            disabled={sending}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
          />
          <button
            type="submit"
            className="btn btn--primary"
            disabled={sending || !input.trim()}
            aria-label="Send question"
          >
            <Send size={16} /> Send
          </button>
        </form>
      </section>

      {deleteTarget && (
        <ConfirmDialog
          title="Delete Conversation?"
          description={`Permanently delete "${deleteTarget.title}" and all of its messages? Your PDFs will not be affected.`}
          confirmLabel="Delete"
          danger
          onConfirm={handleDeleteConv}
          onCancel={() => setDeleteTarget(null)}
        />
      )}
    </div>
  );
}
