/**
 * Purpose: Full-screen animated Hero Section and scroll-based homepage for PageSage AI.
 *
 * Uses Framer Motion for staggered entrance, floating document/citation cards,
 * and scroll-triggered section reveals (automatically respecting `prefers-reduced-motion`).
 * All displayed statistics come strictly from the live `/api/monitoring` endpoint.
 */

import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowRight,
  BookOpenCheck,
  CheckCircle2,
  Cpu,
  FileSearch,
  FileText,
  Layers,
  Lock,
  MessageSquareText,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";

const FEATURES = [
  {
    icon: UploadCloud,
    title: "Multi-PDF Ingestion & OCR",
    desc: "Upload text-based, table-heavy, or scanned PDFs with SHA-256 duplicate protection and safe page-by-page extraction.",
  },
  {
    icon: Layers,
    title: "Hybrid Search (Dense + BM25)",
    desc: "Combines Qwen3 semantic vectors in ChromaDB with exact BM25Plus keyword matching via Reciprocal Rank Fusion.",
  },
  {
    icon: MessageSquareText,
    title: "Grounded Local Answers",
    desc: "Powered by Ollama & Qwen3-1.7B locally on your laptop — refuses to guess when evidence is missing.",
  },
  {
    icon: BookOpenCheck,
    title: "Clickable Verified Citations",
    desc: "Every [S#] citation is verified against backend metadata and jumps straight to the exact source PDF page.",
  },
  {
    icon: FileSearch,
    title: "Built-in PDF Viewer",
    desc: "Inspect original pages alongside extracted text, tables, OCR indicators, and processing warnings.",
  },
  {
    icon: Lock,
    title: "100% Private & Local",
    desc: "Zero paid APIs, zero cloud uploads. Your documents, embeddings, and conversations stay on your Windows machine.",
  },
];

export default function LandingPage({ onEnterApp }) {
  const [liveStats, setLiveStats] = useState(null);

  useEffect(() => {
    let active = true;
    api
      .getMonitoring()
      .then((data) => {
        if (active) setLiveStats(data);
      })
      .catch(() => {
        if (active) setLiveStats(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const statCards = [
    { label: "Uploaded PDFs", value: liveStats ? liveStats.documents.total : "—" },
    { label: "Ready for AI Search", value: liveStats ? liveStats.documents.completed : "—" },
    { label: "Indexed Pages", value: liveStats ? liveStats.documents.total_pages : "—" },
    { label: "Saved Conversations", value: liveStats ? liveStats.conversations.total_conversations : "—" },
  ];

  return (
    <div className="landing">
      <header className="landing-nav">
        <a href="#top" className="brand">
          <img src="/logo.svg" alt="PageSage AI" className="brand__logo" />
          <span>
            PageSage AI
            <span className="brand__sub">Local PDF Knowledge Assistant</span>
          </span>
        </a>
        <nav className="landing-nav__links">
          <a href="#features" className="landing-nav__link">Features</a>
          <a href="#workflow" className="landing-nav__link">How it Works</a>
          <button
            type="button"
            className="btn btn--primary btn--sm"
            onClick={() => onEnterApp("dashboard")}
          >
            Open Workspace <ArrowRight size={15} />
          </button>
        </nav>
      </header>

      <section id="top" className="hero">
        <div className="hero-blob hero-blob--one" aria-hidden="true" />
        <div className="hero-blob hero-blob--two" aria-hidden="true" />

        <div className="hero__content">
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
            className="hero__eyebrow"
          >
            <Sparkles size={14} /> Private Local RAG · Zero Cloud APIs
          </motion.div>

          <motion.h1
            className="hero__title"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, delay: 0.08 }}
          >
            Ask your PDFs.{" "}
            <span className="text-gradient">Trust every citation.</span>
          </motion.h1>

          <motion.p
            className="hero__subtitle"
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, delay: 0.16 }}
          >
            Upload multiple PDFs, search across meaning and exact keywords, and get grounded
            answers from a local Qwen3 assistant — complete with clickable page references
            that jump straight to the original document.
          </motion.p>

          <motion.div
            className="hero__actions"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, delay: 0.24 }}
          >
            <button
              type="button"
              className="btn btn--primary btn--lg"
              onClick={() => onEnterApp("chat")}
            >
              Start Exploring <ArrowRight size={18} />
            </button>
            <a href="#features" className="btn btn--secondary btn--lg">
              Learn More
            </a>
          </motion.div>

          <motion.div
            className="hero__trust"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.6, delay: 0.34 }}
          >
            <span className="hero__trust-item">
              <ShieldCheck size={16} color="#635BFF" /> Backend-validated citations
            </span>
            <span className="hero__trust-item">
              <Cpu size={16} color="#398BFF" /> Local CPU + Ollama
            </span>
            <span className="hero__trust-item">
              <CheckCircle2 size={16} color="#0F766E" /> Persistent ChromaDB + SQLite
            </span>
          </motion.div>
        </div>

        <motion.div
          className="hero__visual"
          initial={{ opacity: 0, scale: 0.94 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.65, delay: 0.15 }}
          aria-hidden="true"
        >
          <div className="hero-stage">
            <div className="hero-card hero-card--main">
              <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                <span className="badge tone-indigo">PageSage Assistant</span>
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Hybrid RRF · Local
                </span>
              </div>

              <div style={{ margin: "1.1rem 0" }}>
                <div
                  style={{
                    fontSize: "0.86rem",
                    fontWeight: 600,
                    color: "var(--text-primary)",
                    marginBottom: "0.7rem",
                  }}
                >
                  “How are employee annual leave days calculated?”
                </div>
                <div className="hero-answer-line hero-answer-line--accent" />
                <div className="hero-answer-line" style={{ width: "95%" }} />
                <div className="hero-answer-line" style={{ width: "86%" }} />
                <div className="hero-answer-line" style={{ width: "62%" }} />
              </div>

              <div className="row-wrap" style={{ gap: "0.45rem" }}>
                <span className="badge tone-info">[S1] Policy.pdf · p.2</span>
                <span className="badge tone-ok">Verified Source</span>
              </div>
            </div>

            <motion.div
              className="hero-card hero-card--doc-a"
              animate={{ y: [0, -8, 0] }}
              transition={{ duration: 5.5, repeat: Infinity, ease: "easeInOut" }}
            >
              <div className="hero-icon-box">
                <FileText size={18} />
              </div>
              <div>
                <div style={{ fontSize: "0.82rem", fontWeight: 700 }}>Multi-PDF Vault</div>
                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  SQLite + ChromaDB
                </div>
              </div>
            </motion.div>

            <motion.div
              className="hero-card hero-card--badge"
              animate={{ y: [0, 6, 0] }}
              transition={{ duration: 4.5, repeat: Infinity, ease: "easeInOut", delay: 0.6 }}
            >
              <CheckCircle2 size={14} /> Evidence-grounded
            </motion.div>

            <motion.div
              className="hero-card hero-card--cite"
              animate={{ y: [0, 7, 0] }}
              transition={{ duration: 6, repeat: Infinity, ease: "easeInOut", delay: 0.4 }}
            >
              <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--accent-indigo)", marginBottom: "0.2rem" }}>
                Direct Page Jump
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                Click any source pill to open the original PDF page instantly.
              </div>
            </motion.div>
          </div>
        </motion.div>
      </section>

      <section className="landing-section" style={{ paddingTop: "1rem" }}>
        <div className="stats-strip">
          {statCards.map((s, idx) => (
            <motion.div
              key={s.label}
              className="stat-card"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: "some" }}
              transition={{ duration: 0.4, delay: idx * 0.06 }}
            >
              <div className="stat-card__label">{s.label}</div>
              <div className="stat-card__value">{s.value}</div>
              <div className="stat-card__hint">Live from local SQLite</div>
            </motion.div>
          ))}
        </div>
      </section>

      <section id="features" className="landing-section">
        <div className="section-header">
          <div className="section-header__eyebrow">Built for clarity & trust</div>
          <h2>Everything you need in a local PDF assistant</h2>
          <p>
            No technical RAG setup required in the UI — upload, organize, search, and verify
            every answer inside one clean workspace.
          </p>
        </div>

        <div className="feature-grid">
          {FEATURES.map((f, idx) => {
            const Icon = f.icon;
            return (
              <motion.article
                key={f.title}
                className="feature-card"
                initial={{ opacity: 0, y: 22 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: "some" }}
                transition={{ duration: 0.42, delay: idx * 0.05 }}
              >
                <div className="hero-icon-box">
                  <Icon size={20} />
                </div>
                <h3>{f.title}</h3>
                <p>{f.desc}</p>
              </motion.article>
            );
          })}
        </div>
      </section>

      <section id="workflow" className="landing-section">
        <motion.div
          className="cta-banner"
          initial={{ opacity: 0, y: 24 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.5 }}
        >
          <h2>Ready to explore your documents?</h2>
          <p>
            Jump into your workspace to upload PDFs, open the built-in PDF viewer, or start
            a grounded conversation with saved history.
          </p>
          <div className="row-wrap" style={{ justifyContent: "center" }}>
            <button
              type="button"
              className="btn btn--white btn--lg"
              onClick={() => onEnterApp("upload")}
            >
              Upload a PDF <UploadCloud size={18} />
            </button>
            <button
              type="button"
              className="btn btn--secondary btn--lg"
              style={{
                background: "rgba(255,255,255,0.16)",
                color: "#ffffff",
                borderColor: "rgba(255,255,255,0.35)",
              }}
              onClick={() => onEnterApp("dashboard")}
            >
              Go to Dashboard
            </button>
          </div>
        </motion.div>
      </section>
    </div>
  );
}
