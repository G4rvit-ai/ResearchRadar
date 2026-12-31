import {
  ArrowRight,
  BookOpen,
  Compass,
  FileSearch,
  Hash,
  Layers,
  Search,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { SectionHeader } from "../components/PageHeader.jsx";
import { HorizontalBarChart, VerticalBarChart } from "../components/Charts.jsx";
import { formatNumber } from "../lib/format.js";

function RadarVisual() {
  return (
    <div className="radar-visual" aria-hidden="true">
      <div className="radar-glow" />
      <svg viewBox="0 0 320 320" className="radar-svg">
        <defs>
          <linearGradient id="radar-sweep-gradient" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#7cb8ff" stopOpacity=".55" />
            <stop offset="100%" stopColor="#7cb8ff" stopOpacity="0" />
          </linearGradient>
          <radialGradient id="radar-core" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#b9dcff" stopOpacity=".9" />
            <stop offset="100%" stopColor="#60a5fa" stopOpacity="0" />
          </radialGradient>
        </defs>
        {[130, 96, 62, 30].map((r) => (
          <circle
            key={r}
            cx="160"
            cy="160"
            r={r}
            fill="none"
            stroke="rgba(160, 198, 255, .17)"
            strokeWidth="1"
            strokeDasharray={r === 96 ? "3 6" : undefined}
          />
        ))}
        <line x1="30" y1="160" x2="290" y2="160" stroke="rgba(160,198,255,.12)" strokeWidth="1" />
        <line x1="160" y1="30" x2="160" y2="290" stroke="rgba(160,198,255,.12)" strokeWidth="1" />
        <line x1="68" y1="68" x2="252" y2="252" stroke="rgba(160,198,255,.06)" strokeWidth="1" />
        <line x1="252" y1="68" x2="68" y2="252" stroke="rgba(160,198,255,.06)" strokeWidth="1" />
        <g className="radar-sweep">
          <path d="M160 160 L160 30 A130 130 0 0 1 272.6 95 Z" fill="url(#radar-sweep-gradient)" />
          <line x1="160" y1="160" x2="160" y2="30" stroke="#9fd0ff" strokeWidth="1.6" opacity=".8" />
        </g>
        <circle cx="160" cy="160" r="34" fill="url(#radar-core)" opacity=".45" />
        <circle cx="160" cy="160" r="5" fill="#d7ebff" />
        <circle cx="160" cy="160" r="11" fill="none" stroke="#7cb8ff" strokeWidth="1.4" opacity=".6" />
        <g className="radar-blip radar-blip-1">
          <circle cx="214" cy="104" r="4.5" fill="#5eead4" />
          <circle cx="214" cy="104" r="10" fill="none" stroke="#5eead4" strokeWidth="1" opacity=".5" />
        </g>
        <g className="radar-blip radar-blip-2">
          <circle cx="104" cy="198" r="4" fill="#a78bfa" />
          <circle cx="104" cy="198" r="9" fill="none" stroke="#a78bfa" strokeWidth="1" opacity=".5" />
        </g>
        <g className="radar-blip radar-blip-3">
          <circle cx="198" cy="222" r="3.5" fill="#fbbf24" />
          <circle cx="198" cy="222" r="8" fill="none" stroke="#fbbf24" strokeWidth="1" opacity=".45" />
        </g>
      </svg>
      <div className="radar-tag radar-tag-a">
        <span className="tag-dot blue" /> TF-IDF retrieval
      </div>
      <div className="radar-tag radar-tag-b">
        <span className="tag-dot violet" /> LDA topics
      </div>
      <div className="radar-tag radar-tag-c">
        <span className="tag-dot teal" /> Extractive evidence
      </div>
    </div>
  );
}

export default function Home({ overview, onNavigate }) {
  const topics = overview?.topics || [];
  const commonTerms = overview?.common_terms || [];
  const topicChart = topics.map((topic) => ({
    label: `T${String(topic.topic_id).padStart(2, "0")}`,
    value: topic.paper_count,
    title: `Topic ${topic.topic_id}: ${topic.keywords.slice(0, 4).join(", ")} · ${formatNumber(
      topic.paper_count,
    )} papers`,
  }));
  const topTopics = [...topics].sort((a, b) => b.paper_count - a.paper_count).slice(0, 4);
  const maxTerm = Math.max(...commonTerms.map((term) => term.count), 1);
  const minTerm = Math.min(...commonTerms.map((term) => term.count), 0);

  const openTopic = (topicId) => {
    window.sessionStorage.setItem("rr.topics.selected", String(topicId));
    onNavigate("topics");
  };

  const metricCards = [
    {
      label: "Processed papers",
      value: formatNumber(overview?.paper_count),
      icon: BookOpen,
      tone: "blue",
      hint: "Cleaned, deduplicated ML-ArXiv abstracts",
    },
    {
      label: "Discovered topics",
      value: formatNumber(overview?.topic_count),
      icon: Layers,
      tone: "violet",
      hint: "Latent themes surfaced by LDA",
    },
    {
      label: "TF-IDF features",
      value: formatNumber(overview?.feature_count),
      icon: TrendingUp,
      tone: "teal",
      hint: "Sparse unigram and bigram signals",
    },
  ];
  if (overview?.topic_assignments) {
    metricCards.push({
      label: "Topic assignments",
      value: formatNumber(overview.topic_assignments),
      icon: Compass,
      tone: "amber",
      hint: "Papers mapped to LDA themes",
    });
  }

  return (
    <div className="page-stack">
      <section className="hero">
        <div className="hero-copy">
          <div className="hero-eyebrow">
            <span className="live-dot" />
            Research discovery · powered by transparent NLP
          </div>
          <h1>
            Find the <span className="gradient-text">ideas</span>
            <br />
            behind the papers.
          </h1>
          <p>
            ResearchRadar helps you navigate machine-learning literature with transparent,
            traditional NLP methods you can understand, inspect, and reproduce.
          </p>
          <div className="hero-actions">
            <button type="button" className="btn btn-primary btn-lg" onClick={() => onNavigate("search")}>
              <Search size={17} />
              Start searching
              <ArrowRight size={16} />
            </button>
            <button type="button" className="btn btn-secondary btn-lg" onClick={() => onNavigate("rag")}>
              <Sparkles size={17} />
              Ask the RAG assistant
            </button>
          </div>
          <div className="hero-chips">
            <span>TF-IDF retrieval</span>
            <span>Cosine similarity</span>
            <span>LDA topic modelling</span>
            <span>Keyword intelligence</span>
            <span>Extractive RAG</span>
          </div>
        </div>
        <div className="hero-visual">
          <RadarVisual />
        </div>
      </section>

      <section className="metric-grid">
        {metricCards.map((card, index) => {
          const Icon = card.icon;
          return (
            <div className={`metric-card tone-${card.tone}`} key={card.label} style={{ "--i": index }}>
              <div className="metric-top">
                <span className="metric-label">{card.label}</span>
                <span className="metric-icon">
                  <Icon size={17} />
                </span>
              </div>
              <div className="metric-value">{card.value}</div>
              <div className="metric-hint">{card.hint}</div>
            </div>
          );
        })}
      </section>

      <section>
        <SectionHeader
          eyebrow="How it works"
          title="From question to evidence in three steps"
        />
        <div className="workflow-grid">
          {[
            {
              step: "01",
              title: "Search",
              icon: Search,
              copy: "Your query is normalized and compared against sparse, title-boosted paper vectors. No embeddings, no black box.",
              action: () => onNavigate("search"),
              actionLabel: "Open search",
            },
            {
              step: "02",
              title: "Understand",
              icon: Compass,
              copy: "LDA surfaces recurring topic vocabulary across the collection, while corpus-aware keywords reveal each paper's signal.",
              action: () => onNavigate("topics"),
              actionLabel: "Explore topics",
            },
            {
              step: "03",
              title: "Explore",
              icon: FileSearch,
              copy: "Open a paper to inspect keyword signals, discover cosine-similar publications, or pull cited evidence with the RAG assistant.",
              action: () => onNavigate("rag"),
              actionLabel: "Try RAG",
            },
          ].map((item, index) => {
            const Icon = item.icon;
            return (
              <article className="workflow-card" key={item.step} style={{ "--i": index }}>
                <div className="workflow-top">
                  <span className="workflow-icon">
                    <Icon size={19} />
                  </span>
                  <span className="workflow-step">{item.step}</span>
                </div>
                <h3>{item.title}</h3>
                <p>{item.copy}</p>
                <button type="button" className="text-button" onClick={item.action}>
                  {item.actionLabel} <ArrowRight size={14} />
                </button>
              </article>
            );
          })}
        </div>
      </section>

      {topics.length > 0 && (
        <section>
          <SectionHeader
            eyebrow="Topic landscape"
            title="How the collection clusters into research themes"
            description="Click any bar to inspect the theme, its keyword weights, and representative papers."
          />
          <div className="panel-grid panel-grid-wide">
            <div className="panel chart-panel">
              <div className="panel-heading">
                <div>
                  <h3>Papers assigned to each LDA topic</h3>
                  <p>{formatNumber(overview.topic_assignments || 0)} assignments across {topics.length} themes</p>
                </div>
                <span className="panel-tag">Clickable</span>
              </div>
              <VerticalBarChart
                data={topicChart}
                ariaLabel="Papers assigned to each LDA topic"
                onBarClick={(index) => openTopic(topics[index].topic_id)}
              />
            </div>
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Largest themes</h3>
                  <p>By assigned paper count</p>
                </div>
              </div>
              <div className="theme-list">
                {topTopics.map((topic, index) => (
                  <button
                    type="button"
                    className="theme-row"
                    key={topic.topic_id}
                    onClick={() => openTopic(topic.topic_id)}
                  >
                    <span className="theme-rank">{String(index + 1).padStart(2, "0")}</span>
                    <span className="theme-body">
                      <span className="theme-title">
                        Topic {String(topic.topic_id).padStart(2, "0")}
                        <strong>{formatNumber(topic.paper_count)}</strong>
                      </span>
                      <span className="theme-keywords">{topic.keywords.slice(0, 3).join(" · ")}</span>
                    </span>
                    <ArrowRight size={14} className="theme-arrow" />
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {commonTerms.length > 0 && (
        <section>
          <SectionHeader
            eyebrow="Corpus signals"
            title="The vocabulary that anchors the corpus"
            description="Frequent, meaningful terms across all abstracts — a quick read on what the literature talks about."
          />
          <div className="panel-grid panel-grid-wide">
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Term cloud</h3>
                  <p>Larger terms appear in more abstracts</p>
                </div>
              </div>
              <div className="term-cloud">
                {commonTerms.map((term) => {
                  const span = maxTerm - minTerm || 1;
                  const scale = (term.count - minTerm) / span;
                  return (
                    <span
                      className="cloud-term"
                      key={term.term}
                      style={{
                        fontSize: `${0.78 + scale * 0.55}rem`,
                        opacity: 0.72 + scale * 0.28,
                      }}
                      title={`${formatNumber(term.count)} documents`}
                    >
                      {term.term}
                    </span>
                  );
                })}
              </div>
              <div className="cloud-legend">
                <Hash size={13} /> Hover a term to see its document count
              </div>
            </div>
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Most common terms</h3>
                  <p>Top 10 by document frequency</p>
                </div>
              </div>
              <HorizontalBarChart
                data={commonTerms.slice(0, 10).map((term) => ({
                  label: term.term,
                  value: term.count,
                }))}
                ariaLabel="Most common terms across the corpus"
              />
            </div>
          </div>
        </section>
      )}

      <section className="cta-band">
        <div>
          <div className="eyebrow">Pick a lens</div>
          <h2>Three ways to explore the literature</h2>
          <p>Every path is inspectable and runs entirely on your machine.</p>
        </div>
        <div className="cta-actions">
          <button type="button" className="cta-link" onClick={() => onNavigate("search")}>
            <Search size={18} /> Search papers <ArrowRight size={15} />
          </button>
          <button type="button" className="cta-link" onClick={() => onNavigate("keywords")}>
            <Hash size={18} /> Trace a keyword <ArrowRight size={15} />
          </button>
          <button type="button" className="cta-link" onClick={() => onNavigate("analytics")}>
            <TrendingUp size={18} /> View analytics <ArrowRight size={15} />
          </button>
        </div>
      </section>
    </div>
  );
}
