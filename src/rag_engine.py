"""Lightweight extractive RAG over the existing TF-IDF paper index."""
import re

from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import preprocess_text, tokenize


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split abstracts conservatively while preserving their original wording."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return [sentence.strip() for sentence in _SENTENCE_BOUNDARY.split(text.strip()) if sentence.strip()]


def _query_coverage(question: str, evidence: list[dict]) -> tuple[list[str], list[str], float]:
    query_terms = []
    seen = set()
    for token in preprocess_text(question).split():
        if token not in seen:
            seen.add(token)
            query_terms.append(token)
    if not query_terms:
        return [], [], 0.0
    evidence_tokens = set()
    for item in evidence:
        evidence_tokens.update(tokenize(item["text"]))
    matched = [term for term in query_terms if term in evidence_tokens]
    coverage = len(matched) / len(query_terms)
    return query_terms, matched, coverage


def answer_with_evidence(engine, question: str, top_papers: int = 5,
                         top_sentences: int = 5, max_per_paper: int = 2) -> dict:
    """Retrieve papers, rank their abstract sentences, and return source-linked excerpts."""
    if not question or not question.strip():
        return {"question": question or "", "evidence": [], "sources": [],
                "query_terms": [], "matched_terms": [], "coverage": 0.0}
    if (
        isinstance(top_papers, bool) or not isinstance(top_papers, int) or top_papers < 1
        or isinstance(top_sentences, bool) or not isinstance(top_sentences, int) or top_sentences < 1
        or isinstance(max_per_paper, bool) or not isinstance(max_per_paper, int) or max_per_paper < 1
    ):
        raise ValueError("top_papers, top_sentences, and max_per_paper must be positive integers.")
    if top_papers > 50 or top_sentences > 100:
        raise ValueError("RAG limits are capped at 50 papers and 100 evidence sentences.")

    retrieved = engine.search(question, top_papers)
    if not retrieved:
        query_terms, matched_terms, coverage = _query_coverage(question, [])
        return {"question": question, "evidence": [], "sources": [],
                "query_terms": query_terms, "matched_terms": matched_terms, "coverage": coverage}

    sentence_texts = []
    sentence_sources = []
    for source_number, paper in enumerate(retrieved, start=1):
        for sentence in split_sentences(paper["abstract"]):
            sentence_texts.append(sentence)
            sentence_sources.append((source_number, paper))
    if not sentence_texts:
        query_terms, matched_terms, coverage = _query_coverage(question, [])
        return {"question": question, "evidence": [], "sources": retrieved,
                "query_terms": query_terms, "matched_terms": matched_terms, "coverage": coverage}

    query_vector = engine.index.transform_query(question)
    sentence_vectors = engine.index.vectorizer.transform(sentence_texts)
    scores = cosine_similarity(query_vector, sentence_vectors).ravel()

    ranked_indices = scores.argsort(kind="stable")[::-1]
    evidence = []
    seen_sentences = set()
    per_source_counts = {}
    for sentence_index in ranked_indices:
        score = float(scores[sentence_index])
        sentence = sentence_texts[sentence_index]
        normalized = re.sub(r"\W+", "", sentence.lower())
        if score <= 0 or normalized in seen_sentences:
            continue
        source_number, paper = sentence_sources[sentence_index]
        if per_source_counts.get(source_number, 0) >= max_per_paper:
            continue
        per_source_counts[source_number] = per_source_counts.get(source_number, 0) + 1
        seen_sentences.add(normalized)
        evidence.append({
            "text": sentence,
            "citation": source_number,
            "title": paper["title"],
            "paper_id": paper["paper_id"],
            "paper_score": float(paper["score"]),
            "evidence_score": score,
        })
        if len(evidence) >= top_sentences:
            break

    query_terms, matched_terms, coverage = _query_coverage(question, evidence)
    return {"question": question, "evidence": evidence, "sources": retrieved,
            "query_terms": query_terms, "matched_terms": matched_terms, "coverage": coverage}
