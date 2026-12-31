import { useCallback, useEffect, useRef, useState } from "react";
import { CheckCircle2 } from "lucide-react";
import Sidebar from "./components/Sidebar.jsx";
import Topbar from "./components/Topbar.jsx";
import { LoadingScreen, SetupScreen } from "./components/States.jsx";
import { api } from "./lib/api.js";
import { useHashRoute, useStorageState } from "./lib/hooks.js";
import Home from "./pages/Home.jsx";
import Rag from "./pages/Rag.jsx";
import Search from "./pages/Search.jsx";
import Topics from "./pages/Topics.jsx";
import Keywords from "./pages/Keywords.jsx";
import Analytics from "./pages/Analytics.jsx";
import Saved from "./pages/Saved.jsx";
import About from "./pages/About.jsx";

const ROUTE_IDS = ["home", "rag", "search", "topics", "keywords", "analytics", "saved", "about"];

export default function App() {
  const [route, navigate] = useHashRoute(ROUTE_IDS, "home");
  const [status, setStatus] = useState("loading");
  const [overview, setOverview] = useState(null);
  const [setup, setSetup] = useState({ message: "", detail: "" });
  const [savedPapers, setSavedPapers] = useStorageState("researchradar.saved.v1", [], "local");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [toast, setToast] = useState(null);
  const toastTimer = useRef(null);

  const notify = useCallback((message) => {
    setToast({ id: Date.now(), message });
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 2800);
  }, []);

  useEffect(() => () => window.clearTimeout(toastTimer.current), []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const health = await api.health();
        if (cancelled) return;
        if (!health.artifacts_ready) {
          setSetup({
            message: "No local model artifacts found.",
            detail: health.error || "",
          });
          setStatus("setup");
          return;
        }
        const payload = await api.overview();
        if (cancelled) return;
        setOverview(payload);
        setStatus("ready");
      } catch (error) {
        if (cancelled) return;
        setSetup({
          message: "The local API is unavailable.",
          detail: error.message || "Start the FastAPI backend and reload this page.",
        });
        setStatus("setup");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    setSidebarOpen(false);
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [route]);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key === "Escape") setSidebarOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const quickSearch = useCallback(() => {
    window.sessionStorage.setItem("rr.search.focus", "1");
    if (route === "search") {
      const input = document.querySelector(".search-input");
      if (input) input.focus();
    } else {
      navigate("search");
    }
  }, [navigate, route]);

  useEffect(() => {
    const onKeyDown = (event) => {
      const target = event.target;
      const typing =
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        quickSearch();
      } else if (event.key === "/" && !typing) {
        event.preventDefault();
        quickSearch();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [quickSearch]);

  const toggleSaved = useCallback(
    (paper) => {
      setSavedPapers((current) => {
        const exists = current.some((item) => item.paper_id === paper.paper_id);
        if (exists) {
          notify("Removed from saved papers");
          return current.filter((item) => item.paper_id !== paper.paper_id);
        }
        notify("Saved to your reading list");
        return [paper, ...current];
      });
    },
    [notify, setSavedPapers],
  );

  const clearSaved = useCallback(() => {
    setSavedPapers([]);
  }, [setSavedPapers]);

  if (status === "loading") return <LoadingScreen />;
  if (status === "setup") return <SetupScreen message={setup.message} detail={setup.detail} />;

  return (
    <div className="app-shell">
      <Sidebar
        route={route}
        onNavigate={navigate}
        overview={overview}
        savedCount={savedPapers.length}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="app-main">
        <Topbar
          route={route}
          overview={overview}
          savedCount={savedPapers.length}
          onOpenSidebar={() => setSidebarOpen(true)}
          onQuickSearch={quickSearch}
          onNavigate={navigate}
        />
        <main className="page-container" key={route}>
          {route === "home" && <Home overview={overview} onNavigate={navigate} />}
          {route === "rag" && <Rag />}
          {route === "search" && (
            <Search
              overview={overview}
              savedPapers={savedPapers}
              onToggleSave={toggleSaved}
            />
          )}
          {route === "topics" && (
            <Topics
              overview={overview}
              savedPapers={savedPapers}
              onToggleSave={toggleSaved}
            />
          )}
          {route === "keywords" && (
            <Keywords savedPapers={savedPapers} onToggleSave={toggleSaved} />
          )}
          {route === "analytics" && <Analytics overview={overview} onNavigate={navigate} />}
          {route === "saved" && (
            <Saved
              savedPapers={savedPapers}
              onToggleSave={toggleSaved}
              onClear={clearSaved}
              onNotify={notify}
              onNavigate={navigate}
            />
          )}
          {route === "about" && <About onNavigate={navigate} />}
        </main>
      </div>

      {toast && (
        <div className="toast" role="status" key={toast.id}>
          <CheckCircle2 size={17} />
          {toast.message}
        </div>
      )}
    </div>
  );
}
