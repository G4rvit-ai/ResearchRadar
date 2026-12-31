import { useRef, useState } from "react";
import { ArrowUpRight, Hash, Sparkles, Tag } from "lucide-react";
import PageHeader from "../components/PageHeader.jsx";
import { HorizontalBarChart } from "../components/Charts.jsx";
import ResultCard from "../components/ResultCard.jsx";
import { EmptyState, ErrorBanner, SkeletonCards } from "../components/States.jsx";
import { api } from "../lib/api.js";
import { formatNumber } from "../lib/format.js";
import { useStorageState } from "../lib/hooks.js";

const EXAMPLES = ["transformer", "reinforcement learning", "anomaly detection", "diffusion"];

const EMPTY_KEYWORDS = {
  keyword: "",
  results: null,
  associations: [],
  highlight_terms: [],
};

export default function Keywords({ savedPapers, onToggleSave }) {
  const [keyword, setKeyword] = useStorageState("rr.keywords.query", "");
  const [state, setState] = useStorageState("rr.keywords.state", EMPTY_KEYWORDS);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestId = useRef(0);
  const inputRef = useRef(null);
  const savedIds = savedPapers.map((paper) => paper.paper_id);

  const explore = async (rawKeyword) => {
    const term = String(rawKeyword || "").trim();
    if (!term) {
      setState(EMPTY_KEYWORDS);
      setError("");
      return;
    }
    const currentRequest = ++requestId.current;
    setLoading(true);
    setError("");
    try {
      const payload = await api.keywords(term, 10);
      if (currentRequest !== requestId.current) return;
      setState({
        keyword: payload.keyword,
        results: payload.results,
        associations: payload.associations || [],
        highlight_terms: payload.highlight_terms || [],
      });
    } catch (err) {
      if (currentRequest !== requestId.current) return;
      setError(err.message || "Keyword exploration failed.");
    } finally {
      if (currentRequest === requestId.current) setLoading(false);
    }
  };

  const submit = (event) => {
    event.preventDefault();
    explore(keyword);
  };

  const chooseExample = (example) => {
    setKeyword(example);
    explore(example);
    inputRef.current?.focus();
  };

  const hasResult = Boolean(state.keyword) || loading;

  return (
    <div className="page-stack">
      <PageHeader
        icon={Hash}
        eyebrow="Concept lens"
        title="Keyword Explorer"
        description="Trace how a term connects to papers and nearby concepts, then dive into the highest-signal results."
      />

      <form className="search-hero" onSubmit={submit}>
        <div className="search-input-wrap">
          <Tag size={19} className="search-input-icon" />
          <input
            ref={inputRef}
            type="search"
            className="search-input"
            value={keyword}
            onChange={(event) => setKeyword(event.target.value)}
            placeholder="Try transformer, reinforcement learning, or anomaly detection"
            aria-label="Keyword"
            autoComplete="off"
          />
          <button type="submit" className="btn btn-primary search-submit" disabled={loading}>
            {loading ? "Exploring…" : "Explore"}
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

      {error && (
        <ErrorBanner
          message={error}
          onRetry={() => explore(state.keyword || keyword)}
        />
      )}

      {hasResult && !error && (
        <>
          <div className="results-bar">
            <div>
              Top papers associated with{" "}
              <span className="results-query">“{state.keyword || keyword}”</span>
            </div>
            {state.results && (
              <span className="filter-pill">{formatNumber(state.results.length)} papers</span>
            )}
          </div>

          {loading ? (
            <SkeletonCards count={3} />
          ) : state.results && state.results.length === 0 ? (
            <EmptyState
              icon={Hash}
              title="No papers matched that keyword"
              copy="Try a shorter term or a related technical phrase. Keyword search is lexical, so exact wording matters."
            >
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => chooseExample(EXAMPLES[0])}
              >
                Try “transformer”
              </button>
            </EmptyState>
          ) : (
            <>
              {state.associations.length > 0 && (
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Keyword associations in top results</h3>
                      <p>Corpus-weighted keywords that travel with this concept</p>
                    </div>
                    <span className="panel-tag">Top {state.associations.length}</span>
                  </div>
                  <HorizontalBarChart
                    data={state.associations.slice(0, 10).map((item) => ({
                      label: item.term,
                      value: item.count,
                    }))}
                    formatValue={(value) => `${value} paper${value === 1 ? "" : "s"}`}
                    ariaLabel="Keyword associations in top results"
                  />
                </section>
              )}

              <section>
                <div className="subhead-with-icon">
                  <Sparkles size={16} />
                  <h2>Papers using “{state.keyword}”</h2>
                </div>
                <div className="result-list">
                  {state.results.map((result) => (
                    <ResultCard
                      key={result.paper_id}
                      result={result}
                      saved={savedIds.includes(result.paper_id)}
                      onToggleSave={onToggleSave}
                      highlightTerms={state.highlight_terms}
                    />
                  ))}
                </div>
              </section>
            </>
          )}
        </>
      )}

      {!hasResult && !error && (
        <EmptyState
          icon={Hash}
          title="Explore a concept"
          copy="Enter a keyword above to see the papers that use it and the terms that travel with it across the corpus."
        >
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => chooseExample(EXAMPLES[0])}
          >
            <Sparkles size={16} /> Explore “transformer”
          </button>
        </EmptyState>
      )}
    </div>
  );
}
