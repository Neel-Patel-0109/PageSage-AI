/**
 * Purpose: Root React application component managing Landing Hero -> Workspace
 * routing, responsive mobile sidebar drawer, citation-to-PDF navigation, and
 * smooth Framer Motion page transitions respecting `prefers-reduced-motion`.
 */

import React, { useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import {
  FileSearch,
  FlaskConical,
  FolderOpen,
  Home,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Settings,
  UploadCloud,
  X,
} from "lucide-react";
import { ToastProvider } from "./components/Toast";
import ChatPage from "./pages/ChatPage";
import DashboardPage from "./pages/DashboardPage";
import LandingPage from "./pages/LandingPage";
import LibraryPage from "./pages/LibraryPage";
import PdfViewerPage from "./pages/PdfViewerPage";
import PlaygroundPage from "./pages/PlaygroundPage";
import SettingsPage from "./pages/SettingsPage";
import UploadPage from "./pages/UploadPage";

const NAV_MAIN = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "chat", label: "AI Chat", icon: MessageSquareText },
  { id: "library", label: "Document Library", icon: FolderOpen },
  { id: "upload", label: "Upload PDFs", icon: UploadCloud },
  { id: "viewer", label: "PDF Viewer", icon: FileSearch },
];

const NAV_SYSTEM = [
  { id: "playground", label: "Retrieval Lab", icon: FlaskConical },
  { id: "settings", label: "Settings & Status", icon: Settings },
];

const VIEW_TITLES = {
  dashboard: "Dashboard",
  chat: "AI Chat Workspace",
  library: "Document Library",
  upload: "Upload PDFs",
  viewer: "PDF Viewer & Inspector",
  playground: "Retrieval Lab",
  settings: "Settings & System Status",
};

export default function App() {
  const [view, setView] = useState(() => {
    const h = window.location.hash.replace("#", "").trim();
    return VIEW_TITLES[h] ? h : "landing";
  });
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [viewerTarget, setViewerTarget] = useState({ docId: null, page: 1 });

  const navigate = (nextView) => {
    setView(nextView);
    setDrawerOpen(false);
    window.history.replaceState(null, "", nextView === "landing" ? "#top" : `#${nextView}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const openDocument = (docId, page = 1) => {
    setViewerTarget({ docId, page });
    navigate("viewer");
  };

  return (
    <MotionConfig reducedMotion="user">
      <ToastProvider>
        {view === "landing" ? (
          <LandingPage onEnterApp={navigate} />
        ) : (
          <div className="app-shell">
            <div
              className={`drawer-backdrop ${drawerOpen ? "drawer-backdrop--open" : ""}`}
              onClick={() => setDrawerOpen(false)}
            />

            <aside className={`sidebar ${drawerOpen ? "sidebar--open" : ""}`}>
              <div className="sidebar__top">
                <button
                  type="button"
                  className="brand"
                  style={{ border: "none", background: "transparent", cursor: "pointer", padding: 0 }}
                  onClick={() => navigate("landing")}
                >
                  <img src="/logo.svg" alt="PageSage AI" className="brand__logo" />
                  <span style={{ textAlign: "left" }}>
                    PageSage AI
                    <span className="brand__sub">Local RAG Assistant</span>
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--icon mobile-menu-btn"
                  aria-label="Close navigation"
                  onClick={() => setDrawerOpen(false)}
                >
                  <X size={18} />
                </button>
              </div>

              <nav className="sidebar__nav" aria-label="Main navigation">
                <div className="sidebar__section-label">Workspace</div>
                {NAV_MAIN.map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`nav-item ${view === item.id ? "nav-item--active" : ""}`}
                      onClick={() => navigate(item.id)}
                    >
                      <Icon size={18} /> {item.label}
                    </button>
                  );
                })}

                <div className="sidebar__section-label">System</div>
                {NAV_SYSTEM.map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`nav-item ${view === item.id ? "nav-item--active" : ""}`}
                      onClick={() => navigate(item.id)}
                    >
                      <Icon size={18} /> {item.label}
                    </button>
                  );
                })}
              </nav>

              <div className="sidebar__footer">
                <button type="button" className="nav-item" onClick={() => navigate("landing")}>
                  <Home size={16} /> Back to Home
                </button>
              </div>
            </aside>

            <div className="main-area">
              <header className="topbar">
                <div className="topbar__left">
                  <button
                    type="button"
                    className="btn btn--secondary btn--icon mobile-menu-btn"
                    aria-label="Open menu"
                    onClick={() => setDrawerOpen(true)}
                  >
                    <Menu size={18} />
                  </button>
                  <h1 className="topbar__title">{VIEW_TITLES[view] || "PageSage AI"}</h1>
                </div>
                <div className="topbar__right">
                  {view !== "upload" && (
                    <button type="button" className="btn btn--primary btn--sm" onClick={() => navigate("upload")}>
                      <UploadCloud size={15} /> Upload PDF
                    </button>
                  )}
                </div>
              </header>

              <main className="workspace">
                <AnimatePresence mode="wait">
                  <motion.div
                    key={view}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.2 }}
                  >
                    {view === "dashboard" && (
                      <DashboardPage onNavigate={navigate} onOpenDoc={openDocument} />
                    )}
                    {view === "chat" && <ChatPage onOpenDoc={openDocument} />}
                    {view === "library" && (
                      <LibraryPage onNavigate={navigate} onOpenDoc={openDocument} />
                    )}
                    {view === "upload" && (
                      <UploadPage onNavigate={navigate} onOpenDoc={openDocument} />
                    )}
                    {view === "viewer" && (
                      <PdfViewerPage
                        targetDocId={viewerTarget.docId}
                        targetPage={viewerTarget.page}
                        onSelectDoc={(id, pg) => setViewerTarget({ docId: id, page: pg })}
                      />
                    )}
                    {view === "playground" && <PlaygroundPage onOpenDoc={openDocument} />}
                    {view === "settings" && <SettingsPage />}
                  </motion.div>
                </AnimatePresence>
              </main>
            </div>
          </div>
        )}
      </ToastProvider>
    </MotionConfig>
  );
}
