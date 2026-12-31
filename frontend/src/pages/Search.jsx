import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Search as SearchIcon, SlidersHorizontal, Sparkles } from "lucide-react";
import PageHeader from "../components/PageHeader.jsx";
import ResultCard from "../components/ResultCard.jsx";
import { EmptyState, ErrorBanner, Notice, SkeletonCards } from "../components/States.jsx";
import { api } from "../lib/api.js";
import { formatNumber } from "../lib/format.js";
import { useStorageState } from "../lib/hooks.js";

const EXAMPLES = [
  "deep learning for medical image classification",
  "transformer attention mechanisms",
  "reinforcement learning",
  "anomaly detection",
];

const EMPTY_SEARCH = {
  query: "",
  results: null,
  expandedTerms: [],
  highlightTerms: [],
  total: 0,
};

export default function Search({ overview, savedPapers, onToggleSave }) {
  const topics = overview?.topics || [];
  const [query, setQuery] = useStorageState("rr.search.query", "");
  const [topK, setTopK] = useStorageState("rr.search.topK", 10);
  const [minScore, setMinScore] = useStorageState("rr.search.minScore", 0);
  const [topicId, setTopicId] = useStorageState("rr.search.topicId", "");
  const [expand, setExpand] = useStorageState("rr.search.expand", false);
  const [searchState, setSearchState] = useStorageState("rr.search.state", EMPTY_SEARCH);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestId = useRef(0);
  const inputRef = useRef(null);
  const firstControlRender = useRef(true);

  const savedIds = savedPapers.map((paper) => paper.paper_id);

  useEffect(() => {
    if (window.sessionStorage.getItem("rr.search.focus") === "1") {
      window.sessionStorage.removeItem("rr.search.focus");
      inputRef.current?.focus();
    }
  }, []);

  const runSearch = async (searchQuery, options) => {
    const trimmed = String(searchQuery || "").trim();
    if (!trimmed) {
      setSearchState(EMPTY_SEARCH);
      setError("");
      return;
    }
    const currentRequest = ++requestId.current;
    setLoading(true);
    setError("");
    try {
      const payload = await api.search({
        q: trimmed,
        topK: options.topK,
        minScore: options.minScore,
        topicId: options.topicId,
        expand: options.expand,
      });
      if (currentRequest !== requestId.current) return;
      setSearchState({
        query: trimmed,
        results: payload.results,
        expandedTerms: payload.expanded_terms || [],
        highlightTerms: payload.highlight_terms || [],
        total: payload.total,
      });
    } catch (err) {
      if (currentRequest !== requestId.current) return;
      setError(err.message || "Search failed.");
    } finally {
      if (currentRequest === requestId.current) setLoading(false);
    }
  };

  useEffect(() => {
    if (firstControlRender.current) {
      firstControlRender.current = false;
      return;
    }
    if (searchState.query) {
      runSearch(searchState.query, { topK, minScore, topicId, expand });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topK, minScore, topicId, expand]);

  const submit = (event) => {
    event.preventDefault();
    runSearch(query, { topK, minScore, topicId, expand });
  };

  const chooseExample = (example) => {
    setQuery(example);
    runSearch(example, { topK, minScore, topicId, expand });
    inputRef.current?.focus();
  };

  const topicAssignments = overview?.topic_assignments || 0;
  const partialTopics = overview && topicAssignments > 0 && topicAssignments < overview.paper_count;
  const results = searchState.results;
  const hasSearch = Boolean(searchState.query) || loading;

  return (
    <div className="page-stack">
      <PageHeader
        icon={SearchIcon}
        eyebrow="Transparent retrieval"
        title="Research Paper Search"
        description="Search by research question, method, application area, or technical concept. Every result shows its relevance score, topic, and corpus-weighted keywords."
      />

      <form className="search-hero" onSubmit={submit}>
        <div className="search-input-wrap">
          <SearchIcon size={19} className="search-input-icon" />
          <input
            ref={inputRef}
            type="search"
            className="search-input"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="e.g. deep learning for medical image classification"
            aria-label="Describe a research question or enter keywords"
            autoComplete="off"
          />
          <button type="submit" className="btn btn-primary search-submit" disabled={loading}>
            {loading ? "Searching…" : "Search"}
            <ArrowUpRight size={16} />
          </button>
        </div>
        <div className="example-row">
          <span>Try</span>
          {EXAMPLES.map((example) => (
            <button
              type="button"
              className="example-chip"
              key={example}
              onClick={() => chooseExample(example)}
            >
              {example}
            </button>
          ))}
        </div>
      </form>

      <section className="controls-panel" aria-label="Search controls">
        <div className="control-group">
          <label htmlFor="search-results-count">Results</label>
          <select
            id="search-results-count"
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
          >
            <option value={5}>Top 5</option>
            <option value={10}>Top 10</option>
            <option value={20}>Top 20</option>
          </select>
        </div>

        <div className="control-group control-range">
          <label htmlFor="search-min-score">
            Minimum relevance
            <strong>{minScore === 0 ? "Any" : `${Math.round(minScore * 100)}%`}</strong>
          </label>
          <input
            id="search-min-score"
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={minScore}
            onChange={(event) => setMinScore(Number(event.target.value))}
          />
        </div>

        {topics.length > 0 && (
          <div className="control-group">
            <label htmlFor="search-topic-filter">Topic filter</label>
            <select
              id="search-topic-filter"
              value={topicId}
              onChange={(event) =>
                setTopicId(event.target.value === "" ? "" : Number(event.target.value))
              }
            >
              <option value="">All topics</option>
              {topics.map((topic) => (
                <option key={topic.topic_id} value={topic.topic_id}>
                  Topic {String(topic.topic_id).padStart(2, "0")} · {topic.keywords.slice(0, 3).join(", ")}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="control-group control-toggle">
          <div>
            <label htmlFor="search-expand">Expand query</label>
            <p>Add strong terms from top results, then re-rank.</p>
          </div>
          <label className="switch">
            <input
              id="search-expand"
              type="checkbox"
              checked={expand}
              onChange={(event) => setExpand(event.target.checked)}
            />
            <span className="switch-track">
              <span className="switch-thumb" />
            </span>
          </label>
        </div>
      </section>

      {partialTopics && (
        <Notice icon={SlidersHorizontal}>
          Topic filtering applies to the {formatNumber(topicAssignments)} papers with LDA assignments.
          Leave it on <strong>All topics</strong> to search all {formatNumber(overview.paper_count)}{" "}
          processed papers.
        </Notice>
      )}

      {error && (
        <ErrorBanner
          message={error}
          onRetry={() => runSearch(query, { topK, minScore, topicId, expand })}
        />
      )}

      {hasSearch && !error && (
        <>
          {searchState.query && (
            <div className="results-bar">
              <div>
                Found <strong>{formatNumber(searchState.total)}</strong> ranked result
                {searchState.total === 1 ? "" : "s"}
                {searchState.query && (
                  <>
                    {" "}
                    for <span className="results-query">“{searchState.query}”</span>
                  </>
                )}
              </div>
              {minScore > 0 && (
                <span className="filter-pill">min relevance {Math.round(minScore * 100)}%</span>
              )}
              {topicId !== "" && (
                <span className="filter-pill">
                  Topic {String(topicId).padStart(2, "0")}
                </span>
              )}
            </div>
          )}

          {searchState.expandedTerms?.length > 0 && (
            <Notice icon={Sparkles} tone="accent">
              Query expansion added related terms:{" "}
              <strong>{searchState.expandedTerms.join(", ")}</strong>
            </Notice>
          )}

          {loading ? (
            <SkeletonCards count={3} />
          ) : results && results.length === 0 ? (
            <EmptyState
              icon={SearchIcon}
              title="No lexical matches were found"
              copy="Try broader terms, lower the minimum relevance filter, switch the topic filter back to All topics, or rephrase the query."
            >
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => chooseExample(EXAMPLES[0])}
              >
                Try an example query
              </button>
            </EmptyState>
          ) : results ? (
            <div className="result-list">
              {results.map((result) => (
                <ResultCard
                  key={result.paper_id}
                  result={result}
                  saved={savedIds.includes(result.paper_id)}
                  onToggleSave={onToggleSave}
                  highlightTerms={searchState.highlightTerms}
                />
              ))}
            </div>
          ) : null}
        </>
      )}

      {!hasSearch && !error && (
        <EmptyState
          icon={SearchIcon}
          title="Start with a research question"
          copy="Try a method, an application area, or a technical concept. Results are ranked by sparse TF-IDF cosine similarity and highlighted in place."
        >
          <button type="button" className="btn btn-primary" onClick={() => chooseExample(EXAMPLES[0])}>
            <Sparkles size={16} />
            Run example search
          </button>
        </EmptyState>
      )}
    </div>
  );
}
