import {
  BarChart3,
  Bookmark,
  Compass,
  Hash,
  Home,
  Info,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { Brand } from "./Brand.jsx";
import { formatNumber } from "../lib/format.js";

export const NAV_ITEMS = [
  { id: "home", label: "Home", icon: Home, hint: "Overview" },
  { id: "rag", label: "RAG Assistant", icon: Sparkles, hint: "Evidence & answers" },
  { id: "search", label: "Research Search", icon: Search, hint: "TF-IDF retrieval" },
  { id: "topics", label: "Topic Explorer", icon: Compass, hint: "LDA themes" },
  { id: "keywords", label: "Keyword Explorer", icon: Hash, hint: "Concept lens" },
  { id: "analytics", label: "Research Analytics", icon: BarChart3, hint: "Corpus diagnostics" },
  { id: "saved", label: "Saved Papers", icon: Bookmark, hint: "Reading list", badge: true },
  { id: "about", label: "About", icon: Info, hint: "Methodology" },
];

export default function Sidebar({ route, onNavigate, overview, savedCount, open, onClose }) {
  return (
    <>
      <div
        className={`sidebar-scrim ${open ? "is-visible" : ""}`}
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className={`sidebar ${open ? "is-open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar-head">
          <Brand />
          <button
            type="button"
            className="icon-button sidebar-close"
            onClick={onClose}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <div className="corpus-card">
          <div className="corpus-card-title">
            <span className="status-dot" />
            Local corpus
          </div>
          <div className="corpus-row">
            <span>Dataset</span>
            <strong>ML-ArXiv-Papers</strong>
          </div>
          <div className="corpus-row">
            <span>Papers indexed</span>
            <strong>{overview ? formatNumber(overview.paper_count) : "—"}</strong>
          </div>
          <div className="corpus-row">
            <span>Search features</span>
            <strong>{overview ? formatNumber(overview.feature_count) : "—"}</strong>
          </div>
          <div className="corpus-row">
            <span>Discovered topics</span>
            <strong>{overview ? formatNumber(overview.topic_count) : "—"}</strong>
          </div>
        </div>

        <div className="nav-label">Workspace</div>
        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = route === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${active ? "is-active" : ""}`}
                onClick={() => onNavigate(item.id)}
                aria-current={active ? "page" : undefined}
                title={item.hint}
              >
                <span className="nav-icon">
                  <Icon size={17} strokeWidth={active ? 2.3 : 1.9} />
                </span>
                <span className="nav-text">{item.label}</span>
                {item.badge && savedCount > 0 && <span className="nav-badge">{savedCount}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="footer-signal">
            <span className="status-dot" />
            Local-first &amp; offline
          </div>
          <p>TF-IDF · LDA · Extractive RAG</p>
          <p className="footer-muted">No API keys. No generated claims.</p>
        </div>
      </aside>
    </>
  );
}
