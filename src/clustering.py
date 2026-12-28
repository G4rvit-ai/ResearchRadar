"""Optional K-Means experiment over sparse TF-IDF vectors."""
import joblib
import numpy as np
import os
import tempfile
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans


def fit_clusters(matrix, n_clusters=10, random_state=42):
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")
    if matrix.shape[0] < n_clusters:
        raise ValueError("n_clusters cannot exceed the number of documents.")
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, n_init=3, batch_size=1024)
    labels = model.fit_predict(matrix)
    return model, labels


def save_clusters(model, labels, path, corpus_fingerprint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(file_descriptor)
    try:
        joblib.dump({"model": model, "labels": np.asarray(labels),
                     "corpus_fingerprint": corpus_fingerprint}, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_cluster_labels(path, expected_fingerprint):
    payload = joblib.load(path)
    if not isinstance(payload, dict) or not {"labels", "corpus_fingerprint"} <= payload.keys():
        raise ValueError("Clustering artifact has an invalid or outdated format.")
    if payload["corpus_fingerprint"] != expected_fingerprint:
        return None
    labels = np.asarray(payload["labels"])
    if labels.ndim != 1:
        raise ValueError("Clustering labels must be one-dimensional.")
    return labels
