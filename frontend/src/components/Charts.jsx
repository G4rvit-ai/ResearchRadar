import { formatNumber } from "../lib/format.js";

const TONES = [
  ["#60a5fa", "#3b82f6"],
  ["#a78bfa", "#7c3aed"],
  ["#5eead4", "#14b8a6"],
  ["#fbbf24", "#f59e0b"],
  ["#f472b6", "#db2777"],
  ["#38bdf8", "#0284c7"],
  ["#34d399", "#059669"],
  ["#fb923c", "#ea580c"],
];

export function VerticalBarChart({
  data,
  height = 240,
  formatValue = formatNumber,
  ariaLabel = "Bar chart",
  onBarClick,
  highlightIndex = null,
}) {
  const max = Math.max(...data.map((item) => Number(item.value) || 0), 1);
  return (
    <div
      className="vchart"
      style={{ "--chart-height": `${height}px` }}
      role="img"
      aria-label={ariaLabel}
    >
      {data.map((item, index) => {
        const value = Number(item.value) || 0;
        const pct = Math.max(2.5, (value / max) * 100);
        const [from, to] = item.color ? [item.color, item.color] : TONES[index % TONES.length];
        const clickable = typeof onBarClick === "function";
        const Tag = clickable ? "button" : "div";
        return (
          <Tag
            key={item.label ?? index}
            type={clickable ? "button" : undefined}
            className={`vbar-col ${clickable ? "is-clickable" : ""} ${
              highlightIndex === index ? "is-highlighted" : ""
            }`}
            onClick={clickable ? () => onBarClick(index, item) : undefined}
            title={item.title || `${item.label}: ${formatValue(value)}`}
          >
            <div className="vbar-track">
              <div
                className="vbar-fill"
                style={{
                  height: `${pct}%`,
                  background: `linear-gradient(180deg, ${from}, ${to})`,
                  boxShadow: `0 8px 22px ${from}26`,
                }}
              >
                <span className="vbar-value">{formatValue(value)}</span>
              </div>
            </div>
            <div className="vbar-label">{item.label}</div>
          </Tag>
        );
      })}
    </div>
  );
}

export function HorizontalBarChart({
  data,
  formatValue = formatNumber,
  colorful = true,
  ariaLabel = "Horizontal bar chart",
}) {
  const max = Math.max(...data.map((item) => Number(item.value) || 0), 1);
  return (
    <div className="hchart" role="img" aria-label={ariaLabel}>
      {data.map((item, index) => {
        const value = Number(item.value) || 0;
        const pct = Math.max(2, (value / max) * 100);
        const [from, to] = TONES[index % TONES.length];
        const gradient = colorful
          ? `linear-gradient(90deg, ${from}, ${to})`
          : "linear-gradient(90deg, #3b82f6, #8b5cf6)";
        return (
          <div className="hbar-row" key={item.label ?? index}>
            <div className="hbar-label" title={item.label}>
              {item.label}
            </div>
            <div className="hbar-track">
              <div
                className="hbar-fill"
                style={{ width: `${pct}%`, background: gradient }}
              />
            </div>
            <div className="hbar-value">{formatValue(value)}</div>
          </div>
        );
      })}
    </div>
  );
}

export function CoverageRing({ value, label = "Coverage", size = 118 }) {
  const pct = Math.max(0, Math.min(1, Number(value) || 0));
  const radius = 46;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - pct);
  return (
    <div className="coverage-ring" style={{ width: size, height: size }}>
      <svg viewBox="0 0 112 112" width={size} height={size} aria-hidden="true">
        <defs>
          <linearGradient id="ring-gradient" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#60a5fa" />
            <stop offset="55%" stopColor="#a78bfa" />
            <stop offset="100%" stopColor="#5eead4" />
          </linearGradient>
        </defs>
        <circle
          cx="56"
          cy="56"
          r={radius}
          fill="none"
          stroke="rgba(148,163,184,.14)"
          strokeWidth="8"
        />
        <circle
          cx="56"
          cy="56"
          r={radius}
          fill="none"
          stroke="url(#ring-gradient)"
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 56 56)"
          className="coverage-arc"
        />
      </svg>
      <div className="coverage-ring-label">
        <strong>{Math.round(pct * 100)}%</strong>
        <span>{label}</span>
      </div>
    </div>
  );
}
