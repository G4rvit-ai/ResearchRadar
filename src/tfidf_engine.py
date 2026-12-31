"""Sparse TF-IDF indexing with title boosting."""
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import GENERIC_TERMS, STOPWORDS, TOKEN_PATTERN, combine_title_abstract


class TfidfIndex:
    def __init__(self, vectorizer: TfidfVectorizer, matrix: csr_matrix, title_weight: int = 2):
        if isinstance(title_weight, bool) or not isinstance(title_weight, int) or not 1 <= title_weight <= 10:
            raise ValueError("title_weight must be an integer from 1 to 10.")
        if matrix.shape[1] != len(vectorizer.get_feature_names_out()):
            raise ValueError("TF-IDF matrix feature count does not match the vectorizer vocabulary.")
        self.vectorizer, self.matrix, self.title_weight = vectorizer, matrix, title_weight
        self._feature_names = None

    def feature_names(self):
        """Return the vocabulary terms as a cached array."""
        if getattr(self, "_feature_names", None) is None:
            self._feature_names = self.vectorizer.get_feature_names_out()
        return self._feature_names

    def top_terms(self, row_index: int, limit: int = 8,
                  unigrams_only: bool = False) -> list[tuple[str, float]]:
        """Return the strongest TF-IDF terms for one indexed document."""
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer.")
        if row_index < 0 or row_index >= self.matrix.shape[0]:
            raise IndexError("row_index is outside the TF-IDF matrix.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        row = self.matrix.getrow(row_index)
        if row.nnz == 0:
            return []
        terms = self.feature_names()
        order = np.argsort(-row.data, kind="stable")
        results = []
        for position in order:
            term = str(terms[row.indices[position]])
            if term[-1:] in {".", "-"}:
                continue
            tokens = term.split()
            if any(token in STOPWORDS or token in GENERIC_TERMS for token in tokens):
                continue
            if unigrams_only and len(tokens) > 1:
                continue
            results.append((term, float(row.data[position])))
            if len(results) >= limit:
                break
        return results

    @classmethod
    def fit(cls, titles, abstracts, max_features=100000, title_weight=2):
        if isinstance(max_features, bool) or not isinstance(max_features, int) or max_features < 1:
            raise ValueError("max_features must be a positive integer.")
        if isinstance(title_weight, bool) or not isinstance(title_weight, int) or not 1 <= title_weight <= 10:
            raise ValueError("title_weight must be an integer from 1 to 10.")
        if len(titles) != len(abstracts):
            raise ValueError("titles and abstracts must contain the same number of documents.")
        documents = [combine_title_abstract(title, abstract, title_weight) for title, abstract in zip(titles, abstracts)]
        if not documents:
            raise ValueError("At least one document is required to fit the TF-IDF index.")
        if not any(document.strip() for document in documents):
            raise ValueError("No searchable terms remain after preprocessing the supplied documents.")
        document_count = len(documents)
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1 if document_count < 10 else 2,
            max_df=1.0 if document_count < 10 else 0.98,
            token_pattern=TOKEN_PATTERN,
            max_features=max_features,
            sublinear_tf=True,
        )
        return cls(vectorizer, vectorizer.fit_transform(documents).tocsr(), title_weight)

    def transform_query(self, query: str):
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        return self.vectorizer.transform([combine_title_abstract(query, "", self.title_weight)])

    def save(self, directory: str | Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "title_weight": self.title_weight}, directory / "vectorizer.joblib")
        save_npz(directory / "tfidf.npz", self.matrix)

    @classmethod
    def load(cls, directory: str | Path):
        directory = Path(directory)
        payload = joblib.load(directory / "vectorizer.joblib")
        if not isinstance(payload, dict) or not {"vectorizer", "title_weight"} <= payload.keys():
            raise ValueError("TF-IDF vectorizer artifact has an invalid format.")
        matrix = load_npz(directory / "tfidf.npz").tocsr()
        return cls(payload["vectorizer"], matrix, payload["title_weight"])
