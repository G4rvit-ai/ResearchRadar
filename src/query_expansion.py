"""Transparent pseudo-relevance feedback (query expansion) over sparse TF-IDF."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import GENERIC_TERMS, STOPWORDS


def _validate_expansion_options(top_terms, feedback_documents, weight):
    if isinstance(top_terms, bool) or not isinstance(top_terms, int) or top_terms < 1:
        raise ValueError("top_terms must be a positive integer.")
    if (isinstance(feedback_documents, bool) or not isinstance(feedback_documents, int)
            or feedback_documents < 1):
        raise ValueError("feedback_documents must be a positive integer.")
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not np.isfinite(weight) or not 0 < float(weight) <= 2):
        raise ValueError("weight must be a number greater than 0 and at most 2.")


def expand_query_vector(index, query_vector, top_terms: int = 6,
                        feedback_documents: int = 5, weight: float = 0.35):
    """Blend top-document feedback terms into a query vector.

    Returns the combined sparse query vector and the terms that were added.
    Feedback only uses documents that already match the original query, so a
    query with no positive matches is returned unchanged.
    """
    _validate_expansion_options(top_terms, feedback_documents, weight)
    scores = cosine_similarity(query_vector, index.matrix).ravel()
    positives = np.flatnonzero(scores > 0)
    if positives.size == 0:
        return query_vector.tocsr(), []

    feedback_count = min(feedback_documents, positives.size)
    candidates = positives[np.argpartition(-scores[positives], feedback_count - 1)[:feedback_count]]
    candidates = candidates[np.argsort(-scores[candidates])]
    feedback_matrix = index.matrix[candidates]
    weights = scores[candidates].astype(float)
    centroid = np.asarray(feedback_matrix.T.dot(weights)).ravel().astype(float)
    norm = np.linalg.norm(centroid)
    if norm <= 0:
        return query_vector.tocsr(), []
    centroid /= norm

    query_row = query_vector.tocsr()
    already_present = np.zeros(centroid.shape[0], dtype=bool)
    already_present[query_row.indices] = True
    centroid[already_present] = 0.0
    support = np.asarray((feedback_matrix > 0).sum(axis=0)).ravel()

    order = np.argsort(-centroid, kind="stable")
    terms = index.feature_names()
    selected_indices = []
    selected_terms = []
    for feature_index in order:
        if centroid[feature_index] <= 0:
            break
        term = str(terms[feature_index])
        if term.endswith((".", "-")):
            continue
        tokens = term.split()
        if any(token in STOPWORDS or token in GENERIC_TERMS for token in tokens):
            continue
        if len(tokens) > 1 and support[feature_index] < 2:
            continue
        selected_indices.append(int(feature_index))
        selected_terms.append(term)
        if len(selected_indices) >= top_terms:
            break
    if not selected_terms:
        return query_row, []

    selected_weights = centroid[selected_indices]
    selected_norm = np.linalg.norm(selected_weights)
    if selected_norm > 0:
        selected_weights = selected_weights / selected_norm
    feedback_row = csr_matrix(
        (selected_weights, (np.zeros(len(selected_indices), dtype=int), selected_indices)),
        shape=(1, centroid.shape[0]),
    )
    combined = (query_row + float(weight) * feedback_row).tocsr()
    return combined, selected_terms


def expand_query(index, query: str, top_terms: int = 6,
                 feedback_documents: int = 5, weight: float = 0.35):
    """Transform a text query and expand it with feedback terms from top matches."""
    if not isinstance(query, str):
        raise TypeError("query must be a string.")
    query_vector = index.transform_query(query)
    combined, terms = expand_query_vector(
        index, query_vector, top_terms=top_terms,
        feedback_documents=feedback_documents, weight=weight,
    )
    return combined, terms
