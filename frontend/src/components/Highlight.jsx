function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export default function Highlight({ text, terms = [] }) {
  const raw = String(text ?? "");
  const cleanTerms = [...new Set(terms.map((term) => String(term).trim()).filter(Boolean))].sort(
    (a, b) => b.length - a.length,
  );
  if (!cleanTerms.length) return raw;

  let pattern;
  try {
    pattern = new RegExp(
      `(?<![A-Za-z0-9])(${cleanTerms.map(escapeRegExp).join("|")})(?![A-Za-z0-9])`,
      "gi",
    );
  } catch {
    return raw;
  }
  const lookup = new Set(cleanTerms.map((term) => term.toLowerCase()));
  const parts = raw.split(pattern);
  return parts.map((part, index) =>
    lookup.has(part.toLowerCase()) ? (
      <mark className="rr-highlight" key={`${part}-${index}`}>
        {part}
      </mark>
    ) : (
      <span key={`${part}-${index}`}>{part}</span>
    ),
  );
}
