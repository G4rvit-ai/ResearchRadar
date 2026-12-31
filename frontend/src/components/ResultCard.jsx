import { useCallback, useEffect, useRef, useState } from "react";
import { Bookmark, ChevronDown, LoaderCircle, Star } from "lucide-react";
import { api } from "../lib/api.js";
import { formatScore, truncate } from "../lib/format.js";
import Highlight from "./Highlight.jsx";

export function KeywordChips({ keywords = [], label = "Keywords" }) {
  return (
    <div className="keyword-row">
      <span className="keyword-label">{label}</span>
      <div className="keyword-chips">
        {keywords.length ? (
          keywords.map((term) => (
            <span className="keyword-chip" key={term}>
              {term}
            </span>
          ))
        ) : (
          <span className="keyword-chip">—</span>
        )}
      </div>
    </div>
  );
}

export function TopicBadge({ topicId }) {
  if (topicId === null || topicId === undefined) return null;
  return <span className="badge badge-topic">Topic {String(topicId).padStart(2, "0")}</span>;
}

export function ScoreBadge({ score }) {
  return (
    <span className="badge badge-score">
      <span className="badge-dot" />
      {formatScore(score)} relevance
    </span>
  );
}

export default function ResultCard({
  result,
  saved,
  onToggleSave,
  highlightTerms = [],
  defaultExpanded = false,
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);
  const [recommendations, setRecommendations] = useState(null);
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [recError, setRecError] = useState("");
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const loadRecommendations = useCallback(async () => {
    if (recommendations || loadingRecs) return;
    setLoadingRecs(true);
    setRecError("");
    try {
      const payload = await api.recommendations(result.row_index, 5);
      if (mounted.current) setRecommendations(payload.results || []);
    } catch (error) {
      if (mounted.current) setRecError(error.message || "Unable to load similar papers.");
    } finally {
      if (mounted.current) setLoadingRecs(false);
    }
  }, [loadingRecs, recommendations, result.row_index]);

  const toggleExpanded = () => {
    const next = !expanded;
    setExpanded(next);
    if (next) loadRecommendations();
  };

  const score = Number(result.score || 0);
  const hasTopic = result.topic_id !== null && result.topic_id !== undefined;

  return (
    <article className="result-card">
      <div className="result-head">
        <div className="result-head-main">
          <h3 className="result-title">
            <Highlight text={result.title} terms={highlightTerms} />
          </h3>
          <div className="badge-row">
            {score > 0 ? <ScoreBadge score={score} /> : <span className="badge">Indexed paper</span>}
            <TopicBadge topicId={result.topic_id} />
            {hasTopic && <span className="badge badge-muted">LDA theme</span>}
          </div>
        </div>
        <button
          type="button"
          className={`save-button ${saved ? "is-saved" : ""}`}
          onClick={() => onToggleSave(result)}
          aria-pressed={saved}
          aria-label={saved ? "Remove from saved papers" : "Save this paper"}
          title={saved ? "Remove from saved papers" : "Save this paper"}
        >
          {saved ? <Star size={17} fill="currentColor" /> : <Bookmark size={17} />}
        </button>
      </div>

      <p className="result-abstract">
        <Highlight text={truncate(result.abstract, 430)} terms={highlightTerms} />
      </p>

      <KeywordChips keywords={result.keywords || []} />

      <div className="result-footer">
        <button
          type="button"
          className={`text-button ${expanded ? "is-open" : ""}`}
          onClick={toggleExpanded}
          aria-expanded={expanded}
        >
          <ChevronDown size={15} />
          {expanded ? "Hide details" : "Full abstract & similar papers"}
        </button>
        {score > 0 && (
          <div className="score-track" aria-hidden="true">
            <div
              className="score-track-fill"
              style={{ width: `${Math.min(100, Math.max(4, score * 100))}%` }}
            />
          </div>
        )}
      </div>

      {expanded && (
        <div className="result-details">
          <div className="detail-block">
            <div className="detail-label">Full abstract</div>
            <p className="detail-abstract">{result.abstract}</p>
          </div>
          <div className="detail-block">
            <div className="detail-label">Similar papers</div>
            {loadingRecs && (
              <div className="rec-loading">
                <LoaderCircle size={15} className="spin" /> Finding nearby papers…
              </div>
            )}
            {recError && <p className="rec-error">{recError}</p>}
            {!loadingRecs && !recError && recommendations && recommendations.length === 0 && (
              <p className="rec-empty">No sufficiently similar papers were found.</p>
            )}
            {recommendations && recommendations.length > 0 && (
              <div className="rec-list">
                {recommendations.map((item) => (
                  <div className="rec-item" key={item.paper_id}>
                    <div className="rec-title">{item.title}</div>
                    <div className="rec-meta">
                      <span>{formatScore(item.score)}</span>
                      {item.topic_id !== null && item.topic_id !== undefined && (
                        <span>Topic {String(item.topic_id).padStart(2, "0")}</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </article>
  );
}
