import { useEffect, useRef, useState } from "react";
import { ChevronRight, Compass, Layers, LoaderCircle } from "lucide-react";
import PageHeader, { SectionHeader } from "../components/PageHeader.jsx";
import { HorizontalBarChart } from "../components/Charts.jsx";
import ResultCard, { KeywordChips } from "../components/ResultCard.jsx";
import { EmptyState, ErrorBanner } from "../components/States.jsx";
import { api } from "../lib/api.js";
import { formatNumber, formatPercent } from "../lib/format.js";
import { useStorageState } from "../lib/hooks.js";

export default function Topics({ overview, savedPapers, onToggleSave }) {
  const topics = overview?.topics || [];
  const [selected, setSelected] = useStorageState("rr.topics.selected", 0);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [showAll, setShowAll] = useState(false);
  const requestId = useRef(0);
  const savedIds = savedPapers.map((paper) => paper.paper_id);

  const selectedId =
    Number.isInteger(Number(selected)) && Number(selected) >= 0 && Number(selected) < topics.length
      ? Number(selected)
      : 0;

  useEffect(() => {
    if (!topics.length) return;
    const currentRequest = ++requestId.current;
    setLoading(true);
    setError("");
    setShowAll(false);
    api
      .topic(selectedId)
      .then((payload) => {
        if (currentRequest === requestId.current) setDetail(payload);
      })
      .catch((err) => {
        if (currentRequest === requestId.current) {
          setError(err.message || "Unable to load this topic.");
        }
      })
      .finally(() => {
        if (currentRequest === requestId.current) setLoading(false);
      });
  }, [selectedId, topics.length]);

  if (!topics.length) {
    return (
      <div className="page-stack">
        <PageHeader
          icon={Compass}
          eyebrow="Latent Dirichlet Allocation"
          title="Topic Explorer"
          description="Inspect the vocabulary behind each discovered theme and browse representative papers assigned to it."
        />
        <EmptyState
          icon={Layers}
          title="Topic artifacts were not generated"
          copy="Build the LDA artifacts with scripts/build_models.py, then reload this page."
        />
      </div>
    );
  }

  const assignments = overview?.topic_assignments || 0;
  const detailTopic = detail?.topic;
  const keywords = detail?.keywords || [];
  const papers = detail?.papers || [];
  const visiblePapers = showAll ? papers : papers.slice(0, 6);
  const share = detailTopic && assignments ? detailTopic.paper_count / assignments : 0;

  return (
    <div className="page-stack">
      <PageHeader
        icon={Compass}
        eyebrow="Latent Dirichlet Allocation"
        title="Topic Explorer"
        description="Inspect the vocabulary behind each discovered theme and browse representative papers assigned to it."
      />

      <div className="topic-layout">
        <aside className="panel topic-nav" aria-label="Topics">
          <div className="panel-heading">
            <div>
              <h3>Themes</h3>
              <p>{topics.length} topics discovered by LDA</p>
            </div>
          </div>
          <div className="topic-nav-list">
            {topics.map((topic) => {
              const active = topic.topic_id === selectedId;
              return (
                <button
                  type="button"
                  key={topic.topic_id}
                  className={`topic-nav-item ${active ? "is-active" : ""}`}
                  onClick={() => setSelected(topic.topic_id)}
                  aria-current={active ? "true" : undefined}
                >
                  <span className="topic-nav-num">{String(topic.topic_id).padStart(2, "0")}</span>
                  <span className="topic-nav-text">
                    <strong>{topic.keywords.slice(0, 2).join(" · ")}</strong>
                    <span>{formatNumber(topic.paper_count)} papers</span>
                  </span>
                  <ChevronRight size={15} className="topic-nav-arrow" />
                </button>
              );
            })}
          </div>
        </aside>

        <div className="topic-detail">
          {error && <ErrorBanner message={error} />}
          {loading && !detail && (
            <div className="panel loading-panel">
              <LoaderCircle size={20} className="spin" /> Loading topic…
            </div>
          )}
          {detail && (
            <>
              <section className="panel topic-hero">
                <div className="topic-hero-top">
                  <div className="topic-hero-title">
                    <div className="topic-number-badge">
                      <Compass size={20} />
                      <span>T{String(detailTopic.topic_id).padStart(2, "0")}</span>
                    </div>
                    <div>
                      <div className="eyebrow">Latent theme</div>
                      <h2>Topic {String(detailTopic.topic_id).padStart(2, "0")}</h2>
                      <p>{detailTopic.keywords.slice(0, 4).join(" · ")}</p>
                    </div>
                  </div>
                  <div className="topic-hero-metrics">
                    <div className="mini-stat">
                      <strong>{formatNumber(detailTopic.paper_count)}</strong>
                      <span>Papers in topic</span>
                    </div>
                    <div className="mini-stat">
                      <strong>{formatPercent(share, 1)}</strong>
                      <span>Share of assigned papers</span>
                    </div>
                  </div>
                </div>
                <KeywordChips keywords={detailTopic.keywords} label="Topic keywords" />
                {assignments > 0 && assignments < (overview?.paper_count || 0) && (
                  <p className="topic-caption">
                    This topic&apos;s paper list is limited to the {formatNumber(assignments)}-paper
                    LDA training subset.
                  </p>
                )}
              </section>

              {keywords.length > 0 && (
                <section className="panel chart-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Keyword weights</h3>
                      <p>
                        Top {keywords.length} terms in Topic {String(detailTopic.topic_id).padStart(2, "0")}{" "}
                        by LDA component weight
                      </p>
                    </div>
                    <span className="panel-tag">LDA</span>
                  </div>
                  <HorizontalBarChart
                    data={keywords.map((keyword) => ({
                      label: keyword.term,
                      value: keyword.weight,
                    }))}
                    formatValue={(value) => formatNumber(Math.round(value))}
                    ariaLabel={`Topic ${detailTopic.topic_id} keywords`}
                  />
                </section>
              )}

              <section>
                <SectionHeader
                  eyebrow="Representative papers"
                  title={`First ${visiblePapers.length} papers in Topic ${String(
                    detailTopic.topic_id,
                  ).padStart(2, "0")}`}
                  description="Assigned during LDA inference on the topic subset. Expand any card for its full abstract and nearby papers."
                />
                <div className="result-list">
                  {visiblePapers.map((paper) => (
                    <ResultCard
                      key={paper.paper_id}
                      result={paper}
                      saved={savedIds.includes(paper.paper_id)}
                      onToggleSave={onToggleSave}
                    />
                  ))}
                </div>
                {!showAll && papers.length > 6 && (
                  <div className="center-action">
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setShowAll(true)}
                    >
                      Show all {papers.length} representative papers
                    </button>
                  </div>
                )}
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
