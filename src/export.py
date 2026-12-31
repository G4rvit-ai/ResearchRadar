"""Export helpers for saved reading lists."""


def saved_papers_markdown(papers_frame) -> str:
    """Render saved papers as a portable Markdown reading list."""
    if papers_frame is None or papers_frame.empty:
        return "# Saved papers\n\nNo saved papers yet.\n"
    sections = []
    for row in papers_frame.itertuples(index=False):
        sections.append(f"## {str(row.title).strip()}\n\n"
                        f"*Paper ID: `{row.paper_id}`*\n\n"
                        f"{str(row.abstract).strip()}\n")
    return "# Saved papers\n\n" + "\n---\n\n".join(sections)
