"""Safe HTML highlighting of query terms inside result text."""
import html
import re

from .preprocessing import preprocess_text


def query_highlight_terms(query: object) -> list[str]:
    """Return unique, searchable query tokens suitable for highlighting."""
    if not isinstance(query, str):
        return []
    terms = []
    seen = set()
    for token in preprocess_text(query).split():
        if token and token not in seen:
            seen.add(token)
            terms.append(token)
    return terms


def highlight_html(text: object, terms, max_length: int | None = None) -> str:
    """Escape text and wrap matching query terms in safe highlight markup."""
    if max_length is not None and (isinstance(max_length, bool) or not isinstance(max_length, int)
                                   or max_length < 1):
        raise ValueError("max_length must be a positive integer.")
    raw = "" if text is None else str(text)
    truncated = max_length is not None and len(raw) > max_length
    if truncated:
        raw = raw[:max_length].rstrip()
    clean_terms = sorted(
        {str(term).strip() for term in (terms or []) if str(term).strip()},
        key=len, reverse=True,
    )
    if clean_terms:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])(" + "|".join(re.escape(term) for term in clean_terms)
            + r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        parts = []
        cursor = 0
        for match in pattern.finditer(raw):
            if match.start() > cursor:
                parts.append(html.escape(raw[cursor:match.start()]))
            parts.append("<mark class='rr-highlight'>" + html.escape(match.group(0)) + "</mark>")
            cursor = match.end()
        if cursor < len(raw):
            parts.append(html.escape(raw[cursor:]))
        rendered = "".join(parts)
    else:
        rendered = html.escape(raw)
    if truncated:
        rendered += "…"
    return rendered
