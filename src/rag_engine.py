"""Lightweight extractive RAG over the existing TF-IDF paper index."""
import re

from sklearn.metrics.pairwise import cosine_similarity


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split abstracts conservatively while preserving their original wording."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return [sentence.strip() for sentence in _SENTENCE_BOUNDARY.split(text.strip()) if sentence.strip()]


def answer_with_evidence(engine, question: str, top_papers: int = 5,
                         top_sentences: int = 5) -> dict:
    """Retrieve papers, rank their abstract sentences, and return source-linked excerpts."""
    if not question or not question.strip():
        return {"question": question or "", "evidence": [], "sources": []}
    if (
        isinstance(top_papers, bool) or not isinstance(top_papers, int) or top_papers < 1
        or isinstance(top_sentences, bool) or not isinstance(top_sentences, int) or top_sentences < 1
    ):
        raise ValueError("top_papers and top_sentences must be positive integers.")
    if top_papers > 50 or top_sentences > 100:
        raise ValueError("RAG limits are capped at 50 papers and 100 evidence sentences.")

    retrieved = engine.search(question, top_papers)
    if not retrieved:
        return {"question": question, "evidence": [], "sources": []}

    sentence_texts = []
    sentence_sources = []
    for source_number, paper in enumerate(retrieved, start=1):
        for sentence in split_sentences(paper["abstract"]):
            sentence_texts.append(sentence)
            sentence_sources.append((source_number, paper))
    if not sentence_texts:
        return {"question": question, "evidence": [], "sources": retrieved}

    query_vector = engine.index.transform_query(question)
    sentence_vectors = engine.index.vectorizer.transform(sentence_texts)
    scores = cosine_similarity(query_vector, sentence_vectors).ravel()

    ranked_indices = scores.argsort()[::-1]
    evidence = []
    seen_sentences = set()
    for sentence_index in ranked_indices:
        score = float(scores[sentence_index])
        sentence = sentence_texts[sentence_index]
        normalized = re.sub(r"\W+", "", sentence.lower())
        if score <= 0 or normalized in seen_sentences:
            continue
        seen_sentences.add(normalized)
        source_number, paper = sentence_sources[sentence_index]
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

    return {"question": question, "evidence": evidence, "sources": retrieved}
