/**
 * Purpose: Settings & Real System Monitoring view (Stage 7.5).
 *
 * Displays genuine health checks for Ollama, models, ChromaDB, SQLite, and
 * Tesseract OCR (never secrets), provides validated runtime settings persisted
 * to SQLite, and reports real measured request timings from `/api/monitoring`.
 */

import React, { useEffect, useState } from "react";
import { RefreshCw, Save } from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import { Badge, SkeletonRows, StatusPill, formatDate, formatMs } from "../components/UiPrimitives";

export default function SettingsPage() {
  const toast = useToast();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [form, setForm] = useState(null);
  const [models, setModels] = useState(null);
  const [health, setHealth] = useState(null);
  const [chatHealth, setChatHealth] = useState(null);
  const [retHealth, setRetHealth] = useState(null);
  const [monitoring, setMonitoring] = useState(null);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [cfg, sys, chat, ret, mon] = await Promise.all([
        api.getSettings(),
        api.getHealth(),
        api.getChatHealth().catch(() => null),
        api.getRetrievalHealth().catch(() => null),
        api.getMonitoring(),
      ]);
      setForm(cfg.settings);
      setModels(cfg.models);
      setHealth(sys);
      setChatHealth(chat);
      setRetHealth(ret);
      setMonitoring(mon);
    } catch (err) {
      toast(err.message || "Could not load system settings.", "err");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    if (!form) return;
    setSaving(true);
    try {
      const payload = {
        dense_candidate_k: Number(form.dense_candidate_k),
        bm25_candidate_k: Number(form.bm25_candidate_k),
        retrieval_top_k: Number(form.retrieval_top_k),
        rrf_k: Number(form.rrf_k),
        context_window: Number(form.context_window),
        generation_temperature: Number(form.generation_temperature),
        max_output_tokens: Number(form.max_output_tokens),
        reranker_enabled: Boolean(form.reranker_enabled),
        reranker_candidate_k: Number(form.reranker_candidate_k),
      };
      const res = await api.updateSettings(payload);
      setForm(res.settings);
      toast("Settings saved and applied immediately.", "ok");
    } catch (err) {
      toast(err.message || "Failed to save settings.", "err", 5500);
    } finally {
      setSaving(false);
    }
  };

  if (loading || !form) {
    return (
      <div className="card">
        <SkeletonRows count={6} />
      </div>
    );
  }

  const lat = monitoring?.chat_latency || {};
  const recentReqs = monitoring?.recent_requests || [];

  return (
    <div className="stack">
      <div className="card">
        <div className="card__header">
          <div>
            <h2 className="card__title">Component Health & Model Availability</h2>
            <p className="card__subtitle">Live backend checks — configured models are verified against runtime</p>
          </div>
          <button type="button" className="btn btn--secondary btn--sm" onClick={loadAll}>
            <RefreshCw size={14} /> Recheck
          </button>
        </div>

        <div className="grid-2">
          <div className="stack-sm">
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span>Ollama Service</span>
              <StatusPill
                label={chatHealth?.ollama_available ? "Available" : "Unavailable"}
                tone={chatHealth?.ollama_available ? "ok" : "err"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span>Generation Model (<code className="mono">{models?.generation_model}</code>)</span>
              <StatusPill
                label={
                  chatHealth?.ollama_available
                    ? chatHealth.model_installed
                      ? "Available"
                      : "Not Installed"
                    : "Unavailable"
                }
                tone={chatHealth?.model_installed ? "ok" : "warn"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0" }}>
              <span>Embedding Model (<code className="mono">{models?.embedding_model}</code>)</span>
              <StatusPill
                label={retHealth?.embedding_model_loaded ? "Loaded in RAM" : "Configured (Lazy)"}
                tone={retHealth?.embedding_model_loaded ? "ok" : "info"}
              />
            </div>
          </div>

          <div className="stack-sm">
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span>SQLite Metadata DB</span>
              <StatusPill
                label={health?.database?.available ? "Available" : "Error"}
                tone={health?.database?.available ? "ok" : "err"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0", borderBottom: "1px solid var(--border)" }}>
              <span>ChromaDB (<code className="mono">{models?.chroma_collection}</code>)</span>
              <StatusPill
                label={retHealth?.chroma_available ? `${retHealth.chroma_chunk_count} vectors` : "Unavailable"}
                tone={retHealth?.chroma_available ? "ok" : "err"}
              />
            </div>
            <div className="row-wrap" style={{ justifyContent: "space-between", padding: "0.45rem 0" }}>
              <span>Tesseract OCR</span>
              <StatusPill
                label={health?.tesseract?.available ? "Available" : "Unavailable"}
                tone={health?.tesseract?.available ? "ok" : "warn"}
              />
            </div>
          </div>
        </div>
      </div>

      <form className="card" onSubmit={handleSave}>
        <div className="card__header">
          <div>
            <h2 className="card__title">Retrieval & Generation Settings</h2>
            <p className="card__subtitle">Validated bounds persisted in SQLite — changes take effect immediately</p>
          </div>
          <button type="submit" className="btn btn--primary" disabled={saving}>
            <Save size={15} /> {saving ? "Saving…" : "Save Settings"}
          </button>
        </div>

        <div className="grid-4">
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            Dense Candidate K (1–100)
            <input
              type="number"
              className="input mono"
              min={1}
              max={100}
              value={form.dense_candidate_k}
              onChange={(e) => setForm({ ...form, dense_candidate_k: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            BM25 Candidate K (1–100)
            <input
              type="number"
              className="input mono"
              min={1}
              max={100}
              value={form.bm25_candidate_k}
              onChange={(e) => setForm({ ...form, bm25_candidate_k: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            Final Top-K Chunks (1–50)
            <input
              type="number"
              className="input mono"
              min={1}
              max={50}
              value={form.retrieval_top_k}
              onChange={(e) => setForm({ ...form, retrieval_top_k: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            RRF Constant k (1–200)
            <input
              type="number"
              className="input mono"
              min={1}
              max={200}
              value={form.rrf_k}
              onChange={(e) => setForm({ ...form, rrf_k: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            Context Window (512–16384)
            <input
              type="number"
              className="input mono"
              min={512}
              max={16384}
              value={form.context_window}
              onChange={(e) => setForm({ ...form, context_window: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            Max Output Tokens (64–4096)
            <input
              type="number"
              className="input mono"
              min={64}
              max={4096}
              value={form.max_output_tokens}
              onChange={(e) => setForm({ ...form, max_output_tokens: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            LLM Temperature (0.0–2.0)
            <input
              type="number"
              step="0.05"
              className="input mono"
              min={0}
              max={2}
              value={form.generation_temperature}
              onChange={(e) => setForm({ ...form, generation_temperature: e.target.value })}
            />
          </label>
          <label className="stack-sm" style={{ gap: "0.3rem", fontSize: "0.84rem", fontWeight: 600 }}>
            Reranker Candidate K (1–50)
            <input
              type="number"
              className="input mono"
              min={1}
              max={50}
              value={form.reranker_candidate_k}
              onChange={(e) => setForm({ ...form, reranker_candidate_k: e.target.value })}
            />
          </label>
        </div>

        <div className="callout callout--warn" style={{ marginTop: "1.1rem", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" }}>
          <label className="row-wrap" style={{ cursor: "pointer", fontWeight: 600 }}>
            <input
              type="checkbox"
              checked={Boolean(form.reranker_enabled)}
              onChange={(e) => setForm({ ...form, reranker_enabled: e.target.checked })}
            />
            Enable Optional Qwen3-Reranker-0.6B
          </label>
          <span style={{ fontSize: "0.8rem" }}>
            Measured on CPU: ~18.8× slower & +2.3 GB RAM before Ollama. Recommended: OFF by default.
          </span>
        </div>
      </form>

      <div className="card">
        <div className="card__header">
          <div>
            <h2 className="card__title">Performance Monitoring (Real Measured Data)</h2>
            <p className="card__subtitle">
              Averages across {lat.measured_requests ?? 0} real chat request(s)
            </p>
          </div>
          <div className="row-wrap">
            <Badge tone="indigo">Retrieval: {formatMs(lat.avg_retrieval_ms)}</Badge>
            <Badge tone="info">Context: {formatMs(lat.avg_context_ms)}</Badge>
            <Badge tone="neutral">Generation: {formatMs(lat.avg_generation_ms)}</Badge>
            <Badge tone="ok">Total: {formatMs(lat.avg_total_ms)}</Badge>
          </div>
        </div>

        {recentReqs.length === 0 ? (
          <p style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>
            No measured retrieval or chat requests recorded yet. Run a search or ask a question to populate live timings.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Endpoint</th>
                  <th>Mode</th>
                  <th>Retrieval</th>
                  <th>Context</th>
                  <th>Generation</th>
                  <th>Total</th>
                  <th>When</th>
                </tr>
              </thead>
              <tbody>
                {recentReqs.map((r, i) => (
                  <tr key={i}>
                    <td className="mono" style={{ fontSize: "0.8rem" }}>{r.endpoint}</td>
                    <td><Badge tone={r.status === "success" ? "ok" : "warn"}>{r.retrieval_mode || r.status}</Badge></td>
                    <td className="mono">{formatMs(r.retrieval_ms)}</td>
                    <td className="mono">{formatMs(r.context_ms)}</td>
                    <td className="mono">{formatMs(r.generation_ms)}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>{formatMs(r.total_ms)}</td>
                    <td style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>{formatDate(r.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
