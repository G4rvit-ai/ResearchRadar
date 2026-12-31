import {
  ArrowUpRight,
  Braces,
  Code2,
  Database,
  Expand,
  FileSearch,
  Hash,
  Info,
  Layers,
  Network,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import PageHeader, { SectionHeader } from "../components/PageHeader.jsx";

const METHODS = [
  {
    icon: Braces,
    title: "TF-IDF",
    kicker: "Term weighting",
    copy: "Measures how important a term is to one document relative to the corpus, with sparse unigram/bigram features and configurable title boosting.",
  },
  {
    icon: Network,
    title: "Cosine similarity",
    kicker: "Ranking signal",
    copy: "Compares the direction of sparse document and query vectors without constructing a corpus-wide pairwise matrix.",
  },
  {
    icon: Layers,
    title: "LDA topics",
    kicker: "Theme discovery",
    copy: "Discovers probabilistic groups of co-occurring terms. Topic fitting is bounded to a configurable subset for laptop-friendly builds.",
  },
  {
    icon: Hash,
    title: "Corpus-aware keywords",
    kicker: "Paper signals",
    copy: "Each paper's strongest weighted unigram TF-IDF terms from its saved index row, filtered for stopwords and generic research verbs.",
  },
  {
    icon: Expand,
    title: "Query expansion",
    kicker: "Pseudo-relevance feedback",
    copy: "Adds strong terms from the highest-scoring papers to the query, then re-ranks and lists the added terms so expansion stays inspectable.",
  },
  {
    icon: Sparkles,
    title: "Extractive RAG",
    kicker: "Cited evidence",
    copy: "Retrieves papers, ranks their original abstract sentences as evidence, diversifies sources, and reports query-term coverage. No LLM, API key, or external text transmission.",
  },
];

const DEMO_QUERIES = [
  "deep learning for medical image classification",
  "natural language processing in education",
  "sentiment analysis using machine learning",
  "neural networks for anomaly detection",
];

export default function About({ onNavigate }) {
  const runDemo = (query) => {
    window.sessionStorage.setItem("rr.search.query", JSON.stringify(query));
    window.sessionStorage.removeItem("rr.search.state");
    window.sessionStorage.setItem("rr.search.focus", "1");
    onNavigate("search");
  };

  return (
    <div className="page-stack">
      <PageHeader
        icon={Info}
        eyebrow="Methodology and attribution"
        title="About ResearchRadar"
        description="A reproducible, local-first tour of traditional NLP techniques for discovering academic literature."
      />

      <section>
        <SectionHeader
          eyebrow="Under the hood"
          title="Six transparent techniques, one search workspace"
          description="Every ranking signal and excerpt can be traced back to a simple, inspectable method."
        />
        <div className="method-grid">
          {METHODS.map((method, index) => {
            const Icon = method.icon;
            return (
              <article className="method-card" key={method.title} style={{ "--i": index }}>
                <div className="method-icon">
                  <Icon size={19} />
                </div>
                <div className="method-kicker">{method.kicker}</div>
                <h3>{method.title}</h3>
                <p>{method.copy}</p>
              </article>
            );
          })}
        </div>
      </section>

      <section className="panel-grid">
        <div className="panel about-panel">
          <div className="panel-heading">
            <div>
              <h3>Architecture</h3>
              <p>Standard web front end, local Python backend</p>
            </div>
            <span className="panel-tag">Local-first</span>
          </div>
          <div className="stack-diagram">
            <div className="stack-node">
              <span className="stack-icon blue">
                <Code2 size={17} />
              </span>
              <div>
                <strong>React + Vite</strong>
                <span>Modern component front end</span>
              </div>
            </div>
            <div className="stack-connector" />
            <div className="stack-node">
              <span className="stack-icon violet">
                <Braces size={17} />
              </span>
              <div>
                <strong>FastAPI</strong>
                <span>JSON endpoints over the local engine</span>
              </div>
            </div>
            <div className="stack-connector" />
            <div className="stack-node">
              <span className="stack-icon teal">
                <Database size={17} />
              </span>
              <div>
                <strong>TF-IDF + LDA + RAG</strong>
                <span>NumPy, pandas, scikit-learn artifacts</span>
              </div>
            </div>
          </div>
          <p className="about-note">
            The original Streamlit dashboard is still available at <code>app.py</code> for
            compatibility, but the primary experience is now this React front end served by
            FastAPI.
          </p>
        </div>

        <div className="panel about-panel">
          <div className="panel-heading">
            <div>
              <h3>Privacy by design</h3>
              <p>What leaves your machine? Nothing.</p>
            </div>
            <span className="panel-tag">Offline</span>
          </div>
          <ul className="check-list">
            <li>
              <ShieldCheck size={16} />
              Search, topic inference, and RAG run against local artifacts.
            </li>
            <li>
              <ShieldCheck size={16} />
              No hosted LLM, no API keys, and no generated claims.
            </li>
            <li>
              <ShieldCheck size={16} />
              Saved papers live only in your browser&apos;s local storage.
            </li>
            <li>
              <ShieldCheck size={16} />
              Fonts are the only optional network request; system fallbacks apply offline.
            </li>
          </ul>
          <div className="attribution-card">
            <FileSearch size={18} />
            <div>
              <strong>Dataset attribution</strong>
              <p>
                Source:{" "}
                <a
                  href="https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers"
                  target="_blank"
                  rel="noreferrer"
                >
                  CShorten/ML-ArXiv-Papers <ArrowUpRight size={12} />
                </a>
                . Documented fields are title and abstract only.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="panel about-limitations">
        <div className="limitations-head">
          <span className="limitations-icon">
            <TriangleAlert size={19} />
          </span>
          <div>
            <h3>Attribution and limitations</h3>
            <p>Honest boundaries make the results easier to interpret.</p>
          </div>
        </div>
        <div className="limitations-grid">
          <p>
            The documented dataset fields are title and abstract, so this app intentionally does
            not invent authors, dates, citations, or paper links.
          </p>
          <p>
            Search is lexical and may miss semantically related wording that uses a different
            vocabulary. No search accuracy is claimed because the corpus has no relevance labels.
          </p>
          <p>
            LDA topics and their representative paper lists are fitted on a bounded training subset
            by default; TF-IDF search still covers every processed paper.
          </p>
        </div>
      </section>

      <section>
        <SectionHeader
          eyebrow="Demonstration queries"
          title="Try a starting point"
          description="Each query opens the search workspace and runs against the local index."
        />
        <div className="demo-query-grid">
          {DEMO_QUERIES.map((query) => (
            <button
              type="button"
              className="demo-query"
              key={query}
              onClick={() => runDemo(query)}
            >
              <span>{query}</span>
              <ArrowUpRight size={16} />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
