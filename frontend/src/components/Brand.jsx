export function RadarMark({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="8.4" stroke="white" strokeWidth="1.5" opacity=".45" />
      <circle cx="12" cy="12" r="4.4" stroke="white" strokeWidth="1.6" opacity=".85" />
      <path d="M12 12L18.4 5.6" stroke="white" strokeWidth="1.9" strokeLinecap="round" />
      <circle cx="12" cy="12" r="1.55" fill="white" />
      <circle cx="17.4" cy="8.1" r="1.35" fill="#5eead4" />
    </svg>
  );
}

export function Brand({ compact = false }) {
  return (
    <div className={`brand ${compact ? "brand-compact" : ""}`}>
      <div className="brand-mark">
        <RadarMark size={compact ? 20 : 22} />
      </div>
      <div>
        <div className="brand-name">ResearchRadar</div>
        {!compact && <div className="brand-subtitle">Topic intelligence platform</div>}
      </div>
    </div>
  );
}
