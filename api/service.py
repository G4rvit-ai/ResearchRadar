"""Loading and caching of local ResearchRadar model artifacts for the API."""
from __future__ import annotations

import hashlib
import json
import pickle
import threading
from typing import Any

import numpy as np
import pandas as pd

from src.clustering import load_cluster_labels as load_verified_cluster_labels
from src.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DIR
from src.preprocessing import meaningful_terms
from src.search_engine import SearchEngine
from src.tfidf_engine import TfidfIndex
from src.topic_modeling import TopicModel


_lock = threading.Lock()
_cache: dict[str, Any] = {"signature": None, "runtime": None}


def artifact_signature() -> str:
    paths = [
        PROCESSED_DIR / "papers.parquet",
        MODELS_DIR / "tfidf" / "tfidf.npz",
        MODELS_DIR / "tfidf" / "vectorizer.joblib",
        MODELS_DIR / "lda" / "topic_model.joblib",
        MODELS_DIR / "clustering.joblib",
        ARTIFACTS_DIR / "metadata.json",
    ]
    signature = hashlib.sha256()
    for path in paths:
        if path.exists():
            stat = path.stat()
            signature.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8"))
        else:
            signature.update(f"{path}:missing".encode("utf-8"))
    return signature.hexdigest()


def _load_cluster_labels(signature: str, metadata: dict[str, Any]):
    cluster_path = MODELS_DIR / "clustering.joblib"
    if not cluster_path.exists():
        return None
    fingerprint = metadata.get("corpus_fingerprint")
    if not fingerprint:
        return None
    try:
        labels = load_verified_cluster_labels(cluster_path, fingerprint)
        if labels is None or len(labels) != metadata.get("paper_count"):
            return None
        return labels
    except (OSError, EOFError, ValueError, KeyError, pickle.UnpicklingError,
            AttributeError, ImportError, TypeError):
        return None


def _build_runtime(signature: str) -> dict[str, Any]:
    papers_path = PROCESSED_DIR / "papers.parquet"
    tfidf_matrix_path = MODELS_DIR / "tfidf" / "tfidf.npz"
    tfidf_vectorizer_path = MODELS_DIR / "tfidf" / "vectorizer.joblib"
    if not papers_path.exists() or not tfidf_matrix_path.exists() or not tfidf_vectorizer_path.exists():
        raise RuntimeError(
            "No local model artifacts found. Build them first with "
            "`python scripts/build_models.py --max-documents 5000`."
        )
    papers = pd.read_parquet(papers_path)
    index = TfidfIndex.load(MODELS_DIR / "tfidf")
    metadata: dict[str, Any] = {}
    metadata_path = ARTIFACTS_DIR / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(
                "Build metadata is missing or corrupt. Rebuild artifacts with scripts/build_models.py."
            ) from exc
        if metadata.get("paper_count") != len(papers):
            raise RuntimeError(
                "Processed papers and build metadata contain different row counts. "
                "Rebuild artifacts with scripts/build_models.py."
            )
        if metadata.get("vector_shape") != [index.matrix.shape[0], index.matrix.shape[1]]:
            raise RuntimeError(
                "TF-IDF index and build metadata are inconsistent. "
                "Rebuild artifacts with scripts/build_models.py."
            )
        fingerprint = hashlib.sha256()
        for paper_id, title, abstract in papers[["paper_id", "title", "abstract"]].itertuples(index=False, name=None):
            fingerprint.update(f"{paper_id}\0{title}\0{abstract}\0".encode("utf-8"))
        if metadata.get("corpus_fingerprint") and metadata["corpus_fingerprint"] != fingerprint.hexdigest():
            raise RuntimeError(
                "Processed papers do not match the model build fingerprint. "
                "Rebuild artifacts with scripts/build_models.py."
            )
    if len(papers) != index.matrix.shape[0]:
        raise RuntimeError(
            "Processed papers and TF-IDF index contain different numbers of rows. "
            "Rebuild artifacts with scripts/build_models.py."
        )
    topic_model = TopicModel.load(MODELS_DIR / "lda") if (MODELS_DIR / "lda" / "topic_model.joblib").exists() else None
    if topic_model is not None and topic_model.assignments is not None and len(topic_model.assignments) > len(papers):
        raise RuntimeError(
            "The LDA artifact contains more assignments than the processed papers. "
            "Rebuild artifacts with scripts/build_models.py."
        )
    engine = SearchEngine(papers, index, topic_model)
    topics = (
        topic_model.topic_summary()
        if topic_model is not None and topic_model.assignments is not None
        else []
    )
    common_terms = meaningful_terms(papers["abstract"], 25)
    cluster_labels = _load_cluster_labels(signature, metadata)
    cluster_distribution = None
    if cluster_labels is not None:
        values, counts = np.unique(np.asarray(cluster_labels).astype(int), return_counts=True)
        cluster_distribution = [
            {"cluster": int(value), "paper_count": int(count)}
            for value, count in zip(values, counts)
        ]
    return {
        "signature": signature,
        "engine": engine,
        "papers": papers,
        "topics": topics,
        "common_terms": common_terms,
        "cluster_distribution": cluster_distribution,
        "metadata": metadata,
    }


def get_runtime() -> dict[str, Any]:
    """Return the cached runtime, rebuilding it when artifact files change."""
    signature = artifact_signature()
    with _lock:
        if _cache.get("signature") == signature and _cache.get("runtime") is not None:
            return _cache["runtime"]
        runtime = _build_runtime(signature)
        _cache["signature"] = signature
        _cache["runtime"] = runtime
        return runtime


def runtime_status() -> tuple[bool, str | None]:
    try:
        get_runtime()
        return True, None
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as a setup message
        return False, str(exc)


def clear_runtime_cache() -> None:
    with _lock:
        _cache["signature"] = None
        _cache["runtime"] = None
