export function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString("en-US");
}

export function formatScore(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

export function formatPercent(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function truncate(text, maxLength = 460) {
  const raw = String(text || "");
  if (raw.length <= maxLength) return raw;
  const clipped = raw.slice(0, maxLength);
  const safe = clipped.replace(/\s+\S*$/, "");
  return `${safe || clipped}…`;
}

export function csvEscape(value) {
  const text = value === null || value === undefined ? "" : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function savedPapersCsv(papers) {
  const header = ["paper_id", "title", "abstract", "keywords", "topic_id"];
  const lines = [header.join(",")];
  for (const paper of papers) {
    lines.push(
      [
        csvEscape(paper.paper_id),
        csvEscape(paper.title),
        csvEscape(paper.abstract),
        csvEscape((paper.keywords || []).join("; ")),
        csvEscape(paper.topic_id ?? ""),
      ].join(","),
    );
  }
  return lines.join("\n");
}

export function savedPapersMarkdown(papers) {
  if (!papers || papers.length === 0) return "# Saved papers\n\nNo saved papers yet.\n";
  const sections = papers.map((paper) => {
    const keywords = (paper.keywords || []).length
      ? `*Keywords: ${(paper.keywords || []).join(", ")}*\n\n`
      : "";
    return `## ${String(paper.title).trim()}\n\n*Paper ID: \`${paper.paper_id}\`*\n\n${keywords}${String(
      paper.abstract,
    ).trim()}\n`;
  });
  return `# Saved papers\n\n${sections.join("\n---\n\n")}`;
}

export function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
