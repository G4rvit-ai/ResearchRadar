from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ARTIFACTS = [
    ROOT / "data" / "processed" / "papers.parquet",
    ROOT / "models" / "tfidf" / "tfidf.npz",
    ROOT / "models" / "tfidf" / "vectorizer.joblib",
    ROOT / "models" / "lda" / "topic_model.joblib",
    ROOT / "artifacts" / "metadata.json",
]
requires_artifacts = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_ARTIFACTS),
    reason="Local model artifacts are not built in this environment.",
)

client = TestClient(app)


def test_health_endpoint_reports_status():
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"ok", "degraded"}
    assert isinstance(payload["artifacts_ready"], bool)
    if not payload["artifacts_ready"]:
        assert payload["error"]


@requires_artifacts
def test_overview_and_search_endpoints():
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    payload = overview.json()
    assert payload["paper_count"] > 0
    assert payload["feature_count"] > 0
    assert payload["topics"]
    assert payload["common_terms"]

    search = client.get(
        "/api/search",
        params={"q": "deep learning", "top_k": 3, "expand": "true"},
    )
    assert search.status_code == 200
    body = search.json()
    assert body["query"] == "deep learning"
    assert body["results"]
    assert len(body["results"]) <= 3
    assert body["highlight_terms"]
    first = body["results"][0]
    assert first["title"]
    assert 0.0 <= first["score"] <= 1.0
    assert isinstance(first["keywords"], list)

    recommendations = client.get(
        f"/api/papers/{first['row_index']}/recommendations", params={"top_k": 2}
    )
    assert recommendations.status_code == 200
    assert len(recommendations.json()["results"]) <= 2


@requires_artifacts
def test_rag_topic_and_keyword_endpoints():
    rag = client.get(
        "/api/rag",
        params={
            "q": "deep learning for image classification",
            "top_papers": 3,
            "top_sentences": 3,
            "max_per_paper": 2,
        },
    )
    assert rag.status_code == 200
    body = rag.json()
    assert body["evidence"]
    assert body["sources"]
    assert len(body["evidence"]) <= 3
    assert 0.0 <= body["coverage"] <= 1.0
    assert body["evidence"][0]["citation"] == 1

    topic = client.get("/api/topics/0")
    assert topic.status_code == 200
    topic_body = topic.json()
    assert topic_body["topic"]["topic_id"] == 0
    assert topic_body["keywords"]
    assert topic_body["papers"]

    missing_topic = client.get("/api/topics/999999")
    assert missing_topic.status_code == 404

    keyword = client.get("/api/keywords", params={"keyword": "transformer", "top_k": 5})
    assert keyword.status_code == 200
    keyword_body = keyword.json()
    assert keyword_body["keyword"] == "transformer"
    assert keyword_body["results"]
    assert keyword_body["highlight_terms"]


def test_query_validation_rejects_empty_search():
    response = client.get("/api/search", params={"q": ""})
    assert response.status_code == 422
