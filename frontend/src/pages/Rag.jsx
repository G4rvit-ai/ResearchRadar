import { useRef, useState } from "react";
import {
  BookOpen,
  ChevronDown,
  FileText,
  LoaderCircle,
  Quote,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import PageHeader, { SectionHeader } from "../components/PageHeader.jsx";
import { CoverageRing } from "../components/Charts.jsx";
import Highlight from "../components/Highlight.jsx";
import { EmptyState, ErrorBanner, Notice, SkeletonCards } from "../components/States.jsx";
import { api } from "../lib/api.js";
import { formatPercent, formatScore, truncate } from "../lib/format.js";
import { useStorageState } from "../lib/hooks.js";

const SAMPLE_QUESTIONS = [
  "What approaches use transformers for medical image classification?",
  "How do graph neural networks detect anomalies?",
  "What methods improve reinforcement learning sample efficiency?",
];

const EMPTY_RAG = {
  question: "",
  evidence: [],
  sources: [],
  query_terms: [],
  matched_terms: [],
  coverage: 0,
  highlight_terms: [],
};

export default function Rag() {
  const [question, setQuestion] = useStorageState("rr.rag.question", "");
  const [topPapers, setTopPapers] = useStorageState("rr.rag.topPapers", 5);
  const [topSentences, setTopSentences] = useStorageState("rr.rag.topSentences", 5);
  const [maxPerPaper, setMaxPerPaper] = useStorageState("rr.rag.maxPerPaper", 2);
  const [result, setResult] = useStorageState("rr.rag.result", EMPTY_RAG);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestId = useRef(0);

  const ask = async (rawQuestion = question) => {
    const q = String(rawQuestion || "").trim();
    if (!q) {
      setError("Enter a research question to retrieve evidence.");
      return;
    }
    const currentRequest = ++requestId.current;
    setLoading(true);
    setError("");
    try {
      const payload = await api.rag({ q, topPapers, topSentences, maxPerPaper });
      if (currentRequest !== requestId.current) return;
      setResult(payload);
    } catch (err) {
      if (currentRequest !== requestId.current) return;
      setError(err.message || "Evidence retrieval failed.");
    } finally {
      if (currentRequest === requestId.current) setLoading(false);
    }
  };

  const submit = (event) => {
    event.preventDefault();
    ask(question);
  };

  const chooseSample = (sample) => {
    setQuestion(sample);
    ask(sample);
  };

  const jumpToSource = (citation) => {
    const element = document.getElementById(`rag-source-${citation}`);
    if (element) {
      element.open = true;
      element.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const hasResult = Boolean(result.question) && !loading;

  return (
    <div className="page-stack">
      <PageHeader
        icon={Sparkles}
        eyebrow="Retrieval-augmented generation"
        title="Research RAG Assistant"
        description="Ask a research question. ResearchRadar retrieves relevant papers, ranks abstract sentences as evidence, and cites each excerpt back to its source paper."
      />

      <Notice icon={ShieldCheck}>
        This is <strong>extractive RAG</strong>: answers quote source sentences and do not invent a
        generated summary. Relevance scores are cosine-similarity signals, not probabilities.
      </Notice>

      <form className="rag-form" onSubmit={submit}>
        <label className="field-label" htmlFor="rag-question">
          Research question
        </label>
        <textarea
          id="rag-question"
          className="rag-textarea"
          rows={2}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="What approaches use transformers for medical image classification?"
        />
        <div className="rag-controls">
          <div className="control-group">
            <label htmlFor="rag-papers">Papers to retrieve</label>
            <select
              id="rag-papers"
              value={topPapers}
              onChange={(event) => setTopPapers(Number(event.target.value))}
            >
              <option value={3}>3 papers</option>
              <option value={5}>5 papers</option>
              <option value={8}>8 papers</option>
            </select>
          </div>
          <div className="control-group">
            <label htmlFor="rag-sentences">Evidence sentences</label>
            <select
              id="rag-sentences"
              value={topSentences}
              onChange={(event) => setTopSentences(Number(event.target.value))}
            >
              <option value={3}>3 sentences</option>
              <option value={5}>5 sentences</option>
              <option value={8}>8 sentences</option>
            </select>
          </div>
          <div className="control-group">
            <label htmlFor="rag-max">Max sentences per paper</label>
            <select
              id="rag-max"
              value={maxPerPaper}
              onChange={(event) => setMaxPerPaper(Number(event.target.value))}
            >
              <option value={1}>1 sentence</option>
              <option value={2}>2 sentences</option>
              <option value={3}>3 sentences</option>
            </select>
          </div>
          <button type="submit" className="btn btn-primary rag-submit" disabled={loading}>
            {loading ? (
              <>
                <LoaderCircle size={16} className="spin" /> Retrieving…
              </>
            ) : (
              <>
                <Sparkles size={16} /> Retrieve evidence
              </>
            )}
          </button>
        </div>
        <div className="example-row rag-examples">
          <span>Try</span>
          {SAMPLE_QUESTIONS.map((sample) => (
            <button
              type="button"
              className="example-chip"
              key={sample}
              onClick={() => chooseSample(sample)}
            >
              {truncate(sample, 46)}
            </button>
          ))}
        </div>
      </form>

      {error && <ErrorBanner message={error} />}

      {loading && <SkeletonCards count={2} />}

      {hasResult && result.evidence.length === 0 && (
        <EmptyState
          icon={FileText}
          title="No matching evidence was found"
          copy="Try a broader question, rephrase with different technical terms, or retrieve more papers."
        />
      )}

      {hasResult && result.evidence.length > 0 && (
        <>
          <section className="rag-summary">
            <CoverageRing value={result.coverage} label="term coverage" />
            <div className="rag-summary-body">
              <div className="eyebrow">Evidence coverage</div>
              <h2>
                {formatPercent(result.coverage)} of the question&apos;s content terms appear in the
                selected evidence
              </h2>
              <div className="term-status-row">
                <div className="term-status">
                  <span className="term-status-label">Matched terms</span>
                  <div className="term-pills">
                    {result.query_terms.length ? (
                      result.query_terms.map((term) => {
                        const matched = result.matched_terms.includes(term);
                        return (
                          <span
                            className={`term-pill ${matched ? "is-matched" : "is-missing"}`}
                            key={term}
                            title={matched ? "Present in selected evidence" : "Not in selected evidence"}
                          >
                            {matched ? "✓" : "·"} {term}
                          </span>
                        );
                      })
                    ) : (
                      <span className="term-pill">No content terms</span>
                    )}
                  </div>
                </div>
              </div>
            </div>
            <div className="rag-summary-stats">
              <div className="mini-stat">
                <strong>{result.evidence.length}</strong>
                <span>Evidence excerpts</span>
              </div>
              <div className="mini-stat">
                <strong>{result.sources.length}</strong>
                <span>Retrieved papers</span>
              </div>
              <div className="mini-stat">
                <strong>
                  {result.matched_terms.length}/{result.query_terms.length}
                </strong>
                <span>Query terms matched</span>
              </div>
            </div>
          </section>

          <section>
            <SectionHeader
              eyebrow="Extractive answer"
              title="Evidence-based answer"
              description="Each excerpt is an original abstract sentence. Select a citation to jump to its source."
            />
            <div className="evidence-list">
              {result.evidence.map((item, index) => (
                <article className="evidence-card" key={`${item.paper_id}-${index}`}>
                  <Quote size={18} className="evidence-quote" />
                  <p className="evidence-text">
                    <Highlight text={item.text} terms={result.highlight_terms} />
                  </p>
                  <div className="evidence-meta">
                    <button
                      type="button"
                      className="citation-chip"
                      onClick={() => jumpToSource(item.citation)}
                      title={`Jump to source ${item.citation}`}
                    >
                      [{item.citation}]
                    </button>
                    <span className="evidence-score">
                      match {formatScore(item.evidence_score)}
                    </span>
                    <span className="evidence-source-title">{item.title}</span>
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section>
            <SectionHeader
              eyebrow="Citations"
              title="Retrieved sources"
              description={`${result.sources.length} paper${result.sources.length === 1 ? "" : "s"} backed the excerpts above.`}
            />
            <div className="source-list">
              {result.sources.map((source, index) => {
                const number = index + 1;
                return (
                  <details className="source-item" id={`rag-source-${number}`} key={source.paper_id}>
                    <summary>
                      <span className="source-number">[{number}]</span>
                      <span className="source-title">{source.title}</span>
                      <span className="source-score">
                        <span className="source-score-label">relevance</span>
                        {formatScore(source.score)}
                      </span>
                      <ChevronDown size={16} className="source-chevron" />
                    </summary>
                    <div className="source-body">
                      <div className="source-meta-row">
                        <span className="badge badge-score">
                          <span className="badge-dot" />
                          {formatScore(source.score)} cosine similarity
                        </span>
                        {source.topic_id !== null && source.topic_id !== undefined && (
                          <span className="badge badge-topic">
                            Topic {String(source.topic_id).padStart(2, "0")}
                          </span>
                        )}
                        <span className="badge">
                          <BookOpen size={12} /> Abstract
                        </span>
                      </div>
                      <p className="source-abstract">{source.abstract}</p>
                    </div>
                  </details>
                );
              })}
            </div>
          </section>
        </>
      )}

      {!result.question && !loading && !error && (
        <EmptyState
          icon={Sparkles}
          title="Ask a question, get cited evidence"
          copy="ResearchRadar searches the local paper index, splits abstracts into sentences, and ranks the most relevant excerpts against your question. Nothing leaves your machine."
        >
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => chooseSample(SAMPLE_QUESTIONS[0])}
          >
            <Sparkles size={16} /> Ask an example question
          </button>
        </EmptyState>
      )}
    </div>
  );
}
