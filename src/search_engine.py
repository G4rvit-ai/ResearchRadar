"""Application-facing facade for search and recommendations."""
import numpy as np
import pandas as pd
from .keyword_extraction import extract_keywords
from .query_expansion import expand_query
from .similarity_engine import ranked_search, score_query, similar_documents


class SearchEngine:
    def __init__(self, papers: pd.DataFrame, index, topic_model=None):
        if len(papers) != index.matrix.shape[0]:
            raise ValueError("Paper table and TF-IDF index must contain the same number of rows.")
        if topic_model is not None and topic_model.assignments is not None:
            assignments = np.asarray(topic_model.assignments)
            if assignments.ndim != 1:
                raise ValueError("Topic assignments must be a one-dimensional sequence.")
            if len(assignments) > len(papers):
                raise ValueError("Topic assignments cannot exceed the number of indexed papers.")
            if ((assignments < 0) | (assignments >= topic_model.model.n_components)).any():
                raise ValueError("Topic assignments contain identifiers outside the fitted topic range.")
        self.papers, self.index, self.topic_model = papers.reset_index(drop=True), index, topic_model
        self._keyword_cache = {}
        self._recommendation_cache = {}

    def _topic_mask(self, topic_id):
        if topic_id is None:
            return None
        if isinstance(topic_id, bool) or not isinstance(topic_id, int):
            raise TypeError("topic_id must be an integer or None.")
        if self.topic_model is None or self.topic_model.assignments is None:
            raise ValueError("Topic filtering requires a fitted topic model with assignments.")
        n_components = self.topic_model.model.n_components
        if not 0 <= topic_id < n_components:
            raise ValueError("topic_id is outside the fitted topic range.")
        assignments = np.asarray(self.topic_model.assignments)
        assigned_count = min(len(assignments), len(self.papers))
        mask = np.zeros(len(self.papers), dtype=bool)
        mask[:assigned_count] = assignments[:assigned_count] == topic_id
        return mask

    def search_explained(self, query, top_k=10, topic_id=None, expand=False):
        """Search and also return any terms added by pseudo-relevance feedback."""
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        allowed_mask = self._topic_mask(topic_id)
        if not query.strip():
            return [], []
        expanded_terms = []
        if expand:
            query_vector, expanded_terms = expand_query(self.index, query)
            ranked = score_query(self.index, query_vector, top_k, allowed_mask=allowed_mask)
        else:
            ranked = ranked_search(self.index, query, top_k, allowed_mask=allowed_mask)
        return [self._result(row_index, self.papers.iloc[row_index], score)
                for row_index, score in ranked], expanded_terms

    def search(self, query, top_k=10, topic_id=None, expand=False):
        results, _ = self.search_explained(query, top_k, topic_id=topic_id, expand=expand)
        return results

    def recommendations(self, row_index, top_k=5):
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        key = (row_index, top_k)
        cached = self._recommendation_cache.get(key)
        if cached is None:
            cached = [self._result(i, self.papers.iloc[i], score)
                      for i, score in similar_documents(self.index, row_index, top_k)]
            self._recommendation_cache[key] = cached
        return list(cached)

    def result_for_row(self, row_index, score=0.0):
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer.")
        if row_index < 0 or row_index >= len(self.papers):
            raise IndexError("row_index is outside the paper table.")
        return self._result(row_index, self.papers.iloc[row_index], score)

    def _keywords_for_row(self, row_index):
        cached = self._keyword_cache.get(row_index)
        if cached is None:
            if hasattr(self.index, "top_terms"):
                cached = [term for term, _
                          in self.index.top_terms(row_index, 8, unigrams_only=True)]
            else:
                paper = self.papers.iloc[row_index]
                cached = [term for term, _ in extract_keywords(f"{paper.title}. {paper.abstract}", 8)]
            self._keyword_cache[row_index] = cached
        return cached

    def _result(self, row_index, paper, score):
        topic_id = None
        if (self.topic_model is not None and self.topic_model.assignments is not None
                and row_index < len(self.topic_model.assignments)):
            topic_id = int(self.topic_model.assignments[row_index])
        return {"row_index": row_index, "paper_id": paper.paper_id, "title": paper.title,
                "abstract": paper.abstract, "score": score,
                "keywords": list(self._keywords_for_row(row_index)),
                "topic_id": topic_id}
