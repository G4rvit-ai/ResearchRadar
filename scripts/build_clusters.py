"""Build the optional MiniBatch K-Means experiment from the saved TF-IDF index."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clustering import fit_clusters, save_clusters
from src.config import ARTIFACTS_DIR, MODELS_DIR
from src.tfidf_engine import TfidfIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", type=int, default=10)
    args = parser.parse_args()
    if args.clusters < 2:
        raise SystemExit("--clusters must be at least 2.")
    metadata_path = ARTIFACTS_DIR / "metadata.json"
    if not metadata_path.exists():
        raise SystemExit("Build search/topic artifacts first with scripts/build_models.py.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    corpus_fingerprint = metadata.get("corpus_fingerprint")
    if not corpus_fingerprint:
        raise SystemExit("Build metadata has no corpus fingerprint; rebuild with scripts/build_models.py.")
    index = TfidfIndex.load(MODELS_DIR / "tfidf")
    if list(index.matrix.shape) != metadata.get("vector_shape"):
        raise SystemExit("TF-IDF index does not match build metadata; rebuild with scripts/build_models.py.")
    model, labels = fit_clusters(index.matrix, args.clusters)
    output = MODELS_DIR / "clustering.joblib"
    save_clusters(model, labels, output, corpus_fingerprint)
    print(f"Built {args.clusters} clusters for {len(labels):,} papers: {output}")


if __name__ == "__main__":
    main()
