"""Application-facing facade for search and recommendations."""
import pandas as pd
import numpy as np
from .keyword_extraction import extract_keywords
from .similarity_engine import ranked_search, similar_documents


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

    def search(self, query, top_k=10):
        results = []
        for row_index, score in ranked_search(self.index, query, top_k):
            paper = self.papers.iloc[row_index]
            results.append(self._result(row_index, paper, score))
        return results

    def recommendations(self, row_index, top_k=5):
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer.")
        return [self._result(i, self.papers.iloc[i], score)
                for i, score in similar_documents(self.index, row_index, top_k)]

    def result_for_row(self, row_index, score=0.0):
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer.")
        if row_index < 0 or row_index >= len(self.papers):
            raise IndexError("row_index is outside the paper table.")
        return self._result(row_index, self.papers.iloc[row_index], score)

    def _result(self, row_index, paper, score):
        topic_id = None
        if (self.topic_model is not None and self.topic_model.assignments is not None
                and row_index < len(self.topic_model.assignments)):
            topic_id = int(self.topic_model.assignments[row_index])
        return {"row_index": row_index, "paper_id": paper.paper_id, "title": paper.title,
                "abstract": paper.abstract, "score": score,
                "keywords": [term for term, _ in extract_keywords(f"{paper.title}. {paper.abstract}", 8)],
                "topic_id": topic_id}
