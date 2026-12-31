import { Bookmark, Download, FileText, Search, Trash2 } from "lucide-react";
import PageHeader from "../components/PageHeader.jsx";
import ResultCard from "../components/ResultCard.jsx";
import { EmptyState } from "../components/States.jsx";
import {
  downloadFile,
  savedPapersCsv,
  savedPapersMarkdown,
} from "../lib/format.js";

export default function Saved({ savedPapers, onToggleSave, onClear, onNotify, onNavigate }) {
  const exportCsv = () => {
    downloadFile(
      "researchradar_saved_papers.csv",
      savedPapersCsv(savedPapers),
      "text/csv;charset=utf-8",
    );
    onNotify(`Exported ${savedPapers.length} paper${savedPapers.length === 1 ? "" : "s"} as CSV`);
  };

  const exportMarkdown = () => {
    downloadFile(
      "researchradar_saved_papers.md",
      savedPapersMarkdown(savedPapers),
      "text/markdown;charset=utf-8",
    );
    onNotify(
      `Exported ${savedPapers.length} paper${savedPapers.length === 1 ? "" : "s"} as Markdown`,
    );
  };

  const clearAll = () => {
    if (window.confirm("Clear every paper from your saved reading list?")) {
      onClear();
      onNotify("Cleared saved papers");
    }
  };

  return (
    <div className="page-stack">
      <PageHeader
        icon={Bookmark}
        eyebrow="Your session reading list"
        title="Saved Papers"
        description="A private reading list stored in this browser for papers you want to revisit. Export it as CSV or Markdown before you clear it."
      />

      {savedPapers.length === 0 ? (
        <EmptyState
          icon={Bookmark}
          title="No saved papers yet"
          copy="Use the bookmark button on any search result, topic paper, or keyword result to build your reading list."
        >
          <button type="button" className="btn btn-primary" onClick={() => onNavigate("search")}>
            <Search size={16} /> Find papers to save
          </button>
        </EmptyState>
      ) : (
        <>
          <section className="toolbar-panel">
            <div className="toolbar-info">
              <span className="toolbar-count">{savedPapers.length}</span>
              <div>
                <strong>
                  Saved paper{savedPapers.length === 1 ? "" : "s"}
                </strong>
                <p>Stored locally in this browser.</p>
              </div>
            </div>
            <div className="toolbar-actions">
              <button type="button" className="btn btn-secondary" onClick={exportCsv}>
                <Download size={15} /> Download CSV
              </button>
              <button type="button" className="btn btn-secondary" onClick={exportMarkdown}>
                <FileText size={15} /> Download Markdown
              </button>
              <button type="button" className="btn btn-danger-ghost" onClick={clearAll}>
                <Trash2 size={15} /> Clear saved papers
              </button>
            </div>
          </section>

          <div className="result-list">
            {savedPapers.map((paper) => (
              <ResultCard
                key={paper.paper_id}
                result={paper}
                saved
                onToggleSave={onToggleSave}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
