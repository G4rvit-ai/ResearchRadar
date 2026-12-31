import {
  ArrowUpRight,
  BarChart3,
  BookOpen,
  Boxes,
  Database,
  Layers,
  TrendingUp,
} from "lucide-react";
import PageHeader, { SectionHeader } from "../components/PageHeader.jsx";
import { HorizontalBarChart, VerticalBarChart } from "../components/Charts.jsx";
import { formatNumber, formatPercent } from "../lib/format.js";

export default function Analytics({ overview, onNavigate }) {
  const topics = overview?.topics || [];
  const commonTerms = overview?.common_terms || [];
  const clusters = overview?.cluster_distribution || [];
  const assignments = overview?.topic_assignments || 0;

  const openTopic = (topicId) => {
    window.sessionStorage.setItem("rr.topics.selected", String(topicId));
    onNavigate("topics");
  };

  const topicChart = topics.map((topic) => ({
    label: `T${String(topic.topic_id).padStart(2, "0")}`,
    value: topic.paper_count,
    title: `Topic ${topic.topic_id}: ${formatNumber(topic.paper_count)} papers`,
  }));

  const clusterChart = clusters.map((cluster) => ({
    label: `C${cluster.cluster}`,
    value: cluster.paper_count,
    title: `Cluster ${cluster.cluster}: ${formatNumber(cluster.paper_count)} papers`,
  }));

  const cards = [
    {
      label: "Processed papers",
      value: formatNumber(overview?.paper_count),
      hint: "Indexed abstracts",
      icon: BookOpen,
      tone: "blue",
    },
    {
      label: "LDA topics",
      value: formatNumber(overview?.topic_count),
      hint: `${formatNumber(assignments)} assigned papers`,
      icon: Layers,
      tone: "violet",
    },
    {
      label: "TF-IDF features",
      value: formatNumber(overview?.feature_count),
      hint: "Sparse unigram + bigram vocabulary",
      icon: TrendingUp,
      tone: "teal",
    },
    clusters.length > 0
      ? {
          label: "K-Means clusters",
          value: formatNumber(clusters.length),
          hint: "Optional clustering experiment",
          icon: Boxes,
          tone: "amber",
        }
      : {
          label: "Topic coverage",
          value: overview?.paper_count
            ? formatPercent(assignments / overview.paper_count, 0)
            : "—",
          hint: "Papers with an LDA theme",
          icon: Database,
          tone: "amber",
        },
  ];

  return (
    <div className="page-stack">
      <PageHeader
        icon={BarChart3}
        eyebrow="Corpus diagnostics"
        title="Research Analytics"
        description="Compare topic sizes, inspect the most frequent corpus terms, and review the optional MiniBatch K-Means experiment."
      />

      <section className="metric-grid">
        {cards.map((card, index) => {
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

      {topics.length > 0 && (
        <>
          <section className="panel chart-panel">
            <div className="panel-heading">
              <div>
                <h3>Topic distribution</h3>
                <p>
                  Papers assigned to each LDA topic
                  {assignments > 0 && assignments < (overview?.paper_count || 0)
                    ? ` (${formatNumber(assignments)}-paper training subset)`
                    : ""}
                </p>
              </div>
              <span className="panel-tag">Click a bar to inspect</span>
            </div>
            <VerticalBarChart
              data={topicChart}
              height={250}
              ariaLabel="Topic distribution"
              onBarClick={(index) => openTopic(topics[index].topic_id)}
            />
          </section>

          <section className="panel-grid">
            <div className="panel chart-panel">
              <div className="panel-heading">
                <div>
                  <h3>Most frequent corpus terms</h3>
                  <p>Document frequency across all abstracts</p>
                </div>
              </div>
              <HorizontalBarChart
                data={commonTerms.slice(0, 12).map((term) => ({
                  label: term.term,
                  value: term.count,
                }))}
                ariaLabel="Most frequent terms across the corpus"
              />
            </div>

            <div className="panel chart-panel">
              {clusterChart.length > 0 ? (
                <>
                  <div className="panel-heading">
                    <div>
                      <h3>K-Means clusters</h3>
                      <p>Optional MiniBatch K-Means experiment</p>
                    </div>
                    <span className="panel-tag">Optional</span>
                  </div>
                  <VerticalBarChart
                    data={clusterChart}
                    height={250}
                    ariaLabel="MiniBatch K-Means cluster distribution"
                  />
                </>
              ) : (
                <div className="empty-state empty-state-compact">
                  <div className="empty-icon">
                    <Boxes size={22} />
                  </div>
                  <h3>No clustering artifact</h3>
                  <p>
                    Run <code>python scripts/build_clusters.py --clusters 10</code> to add the
                    optional cluster experiment.
                  </p>
                </div>
              )}
            </div>
          </section>

          <section>
            <SectionHeader
              eyebrow="Topic catalogue"
              title="Every theme at a glance"
              description="Paper counts, share of assigned papers, and top keywords for each LDA topic."
            />
            <div className="panel table-panel">
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Topic</th>
                      <th>Papers</th>
                      <th>Share</th>
                      <th>Top keywords</th>
                      <th aria-label="Open" />
                    </tr>
                  </thead>
                  <tbody>
                    {topics.map((topic) => {
                      const share = assignments ? topic.paper_count / assignments : 0;
                      return (
                        <tr key={topic.topic_id}>
                          <td>
                            <span className="topic-chip">
                              T{String(topic.topic_id).padStart(2, "0")}
                            </span>
                          </td>
                          <td className="table-number">{formatNumber(topic.paper_count)}</td>
                          <td>
                            <div className="share-cell">
                              <div className="share-track">
                                <div
                                  className="share-fill"
                                  style={{ width: `${Math.max(3, share * 100)}%` }}
                                />
                              </div>
                              <span>{formatPercent(share, 1)}</span>
                            </div>
                          </td>
                          <td>
                            <div className="table-keywords">
                              {topic.keywords.slice(0, 8).map((keyword) => (
                                <span className="keyword-chip" key={keyword}>
                                  {keyword}
                                </span>
                              ))}
                            </div>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="icon-button table-action"
                              onClick={() => openTopic(topic.topic_id)}
                              aria-label={`Open Topic ${topic.topic_id}`}
                            >
                              <ArrowUpRight size={15} />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
