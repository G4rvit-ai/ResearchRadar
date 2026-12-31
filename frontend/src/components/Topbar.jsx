import { Bookmark, Command, Menu, Search } from "lucide-react";
import { NAV_ITEMS } from "./Sidebar.jsx";
import { formatNumber } from "../lib/format.js";

export default function Topbar({
  route,
  overview,
  savedCount,
  onOpenSidebar,
  onQuickSearch,
  onNavigate,
}) {
  const current = NAV_ITEMS.find((item) => item.id === route);
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-button menu-button"
          onClick={onOpenSidebar}
          aria-label="Open navigation"
        >
          <Menu size={19} />
        </button>
        <div className="topbar-crumb">
          <span>Workspace</span>
          <span className="crumb-sep">/</span>
          <strong>{current?.label || "Home"}</strong>
        </div>
      </div>

      <div className="topbar-right">
        <div className="topbar-stat">
          <span className="status-dot" />
          {overview ? `${formatNumber(overview.paper_count)} papers` : "Connecting…"}
        </div>
        <button type="button" className="quick-search" onClick={onQuickSearch}>
          <Search size={14} />
          <span>Quick search</span>
          <kbd>
            <Command size={10} />K
          </kbd>
        </button>
        <button
          type="button"
          className="icon-button saved-shortcut"
          onClick={() => onNavigate("saved")}
          aria-label={`Saved papers (${savedCount})`}
          title="Saved papers"
        >
          <Bookmark size={17} />
          {savedCount > 0 && <span className="saved-count">{savedCount}</span>}
        </button>
      </div>
    </header>
  );
}
