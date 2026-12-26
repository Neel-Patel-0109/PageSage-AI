/**
 * Purpose: Optional advanced Retrieval Lab for power users & learners to inspect
 * Dense cosine distance, BM25Plus keyword score, RRF rank, and optional reranker logits.
 */

import React, { useEffect, useState } from "react";
import { FlaskConical, Search } from "lucide-react";
import { api } from "../api/client";
import { useToast } from "../components/Toast";
import { Badge, EmptyState, StatusPill, formatMs } from "../components/UiPrimitives";

export default function PlaygroundPage({ onOpenDoc }) {
  const toast = useToast();
  const [health, setHealth] = useState(null);
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(8);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  useEffect(() => {
    api.getRetrievalHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim() || loading) return;
    setLoading(true);
    try {
      const res = await api.searchHybrid({ query: query.trim(), top_k: Number(topK) || 8 });
      setResult(res);
      api.getRetrievalHealth().then(setHealth).catch(() => {});
    } catch (err) {
      toast(err.message || "Search failed.", "err");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card__header">
          <div>
            <h2 className="card__title">Retrieval Lab (Advanced)</h2>
            <p className="card__subtitle">Compare real Dense, BM25Plus, RRF, and optional Reranker outputs</p>
          </div>
          <div className="row-wrap">
            <StatusPill
              label={health?.chroma_available ? `Chroma: ${health.chroma_chunk_count}` : "Chroma Offline"}
              tone={health?.chroma_available ? "ok" : "err"}
            />
            <StatusPill
              label={health?.bm25_ready ? `BM25: ${health.bm25_chunk_count}` : "BM25 Pending"}
              tone={health?.bm25_ready ? "ok" : "warn"}
            />
            <Badge tone={health?.reranker_enabled ? "indigo" : "neutral"}>
              Reranker: {health?.reranker_enabled ? "ON" : "OFF"}
            </Badge>
          </div>
        </div>

        <form className="row-wrap" onSubmit={handleSearch}>
          <input
            type="text"
            className="input"
            style={{ flex: 1, minWidth: 220 }}
            placeholder="Enter a test query to inspect retrieval ranks…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <select className="select" style={{ width: 96 }} value={topK} onChange={(e) => setTopK(e.target.value)}>
            <option value={3}>Top 3</option>
            <option value={5}>Top 5</option>
            <option value={8}>Top 8</option>
            <option value={12}>Top 12</option>
          </select>
          <button type="submit" className="btn btn--primary" disabled={loading || !query.trim()}>
            <Search size={15} /> {loading ? "Searching…" : "Run Search"}
          </button>
        </form>
      </div>

      {!result ? (
        <div className="card">
          <EmptyState
            icon={FlaskConical}
            title="Run a hybrid retrieval test"
            description="Inspect how semantic meaning (Dense) and exact keywords (BM25Plus) fuse into final RRF rankings."
          />
        </div>
      ) : (
        <div className="card stack-sm">
          <div className="row-wrap" style={{ justifyContent: "space-between" }}>
            <div className="row-wrap">
              <StatusPill label={result.retrieval_mode.toUpperCase()} tone={result.degraded ? "warn" : "ok"} />
              <Badge tone="info">Dense: {result.result_counts.dense}</Badge>
              <Badge tone="indigo">BM25: {result.result_counts.bm25}</Badge>
              <Badge tone="neutral">Fused: {result.result_counts.fused}</Badge>
            </div>
            <div className="row-wrap">
              <Badge tone="neutral">Embed: {formatMs(result.timings_ms.query_embedding)}</Badge>
              <Badge tone="neutral">BM25: {formatMs(result.timings_ms.bm25_search)}</Badge>
              {result.timings_ms.reranking != null && (
                <Badge tone="indigo">Rerank: {formatMs(result.timings_ms.reranking)}</Badge>
              )}
              <Badge tone="ok">Total: {formatMs(result.timings_ms.total)}</Badge>
            </div>
          </div>

          {result.warnings?.length > 0 && (
            <div className="callout callout--warn">{result.warnings.join(" · ")}</div>
          )}

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Final</th>
                  <th>Source PDF</th>
                  <th>Page</th>
                  <th>Dense Rank / Dist</th>
                  <th>BM25 Rank / Score</th>
                  <th>RRF Score</th>
                  {result.reranked && <th>Rerank / Logit</th>}
                </tr>
              </thead>
              <tbody>
                {result.results.map((r) => (
                  <tr key={r.chunk_id}>
                    <td><Badge tone="ok">#{r.final_rank}</Badge></td>
                    <td>
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        style={{ padding: 0, textDecoration: "underline" }}
                        onClick={() => onOpenDoc(r.document_id, r.page_number)}
                      >
                        {r.filename}
                      </button>
                    </td>
                    <td>p.{r.page_number}</td>
                    <td className="mono">{r.dense_rank ? `#${r.dense_rank} (${r.dense_distance})` : "—"}</td>
                    <td className="mono">{r.bm25_rank ? `#${r.bm25_rank} (${r.bm25_score})` : "—"}</td>
                    <td className="mono">{r.rrf_score}</td>
                    {result.reranked && (
                      <td className="mono">{r.reranker_rank ? `#${r.reranker_rank} (${r.reranker_score})` : "—"}</td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
