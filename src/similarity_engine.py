"""Efficient sparse cosine similarity operations."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _validate_top_k(top_k):
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")


def score_query(index, query_vector, top_k: int = 10, allowed_mask=None) -> list[tuple[int, float]]:
    """Rank indexed documents against a precomputed sparse query vector."""
    _validate_top_k(top_k)
    scores = cosine_similarity(query_vector, index.matrix).ravel()
    if allowed_mask is not None:
        allowed_mask = np.asarray(allowed_mask, dtype=bool)
        if allowed_mask.shape != scores.shape:
            raise ValueError("allowed_mask must match the number of indexed documents.")
        scores = np.where(allowed_mask, scores, 0.0)
    matching = np.flatnonzero(scores > 0)
    if matching.size == 0:
        return []
    top_k = min(top_k, len(scores), matching.size)
    candidates = matching[np.argpartition(-scores[matching], top_k - 1)[:top_k]]
    return sorted(((int(i), float(scores[i])) for i in candidates), key=lambda item: -item[1])


def ranked_search(index, query: str, top_k: int = 10, allowed_mask=None) -> list[tuple[int, float]]:
    if not isinstance(query, str):
        raise TypeError("query must be a string.")
    _validate_top_k(top_k)
    if not query.strip():
        return []
    return score_query(index, index.transform_query(query), top_k, allowed_mask=allowed_mask)


def similar_documents(index, document_index: int, top_k: int = 10) -> list[tuple[int, float]]:
    if isinstance(document_index, bool) or not isinstance(document_index, int):
        raise TypeError("document_index must be an integer.")
    _validate_top_k(top_k)
    if document_index < 0 or document_index >= index.matrix.shape[0]:
        raise IndexError("Document index is outside the TF-IDF matrix.")
    scores = cosine_similarity(index.matrix[document_index], index.matrix).ravel()
    scores[document_index] = -1.0
    matching = np.flatnonzero(scores > 0)
    if matching.size == 0:
        return []
    count = min(top_k, matching.size)
    candidates = matching[np.argpartition(-scores[matching], count - 1)[:count]]
    return sorted(((int(i), float(scores[i])) for i in candidates if i != document_index),
                  key=lambda item: -item[1])
