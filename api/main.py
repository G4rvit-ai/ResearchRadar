"""FastAPI backend and static frontend server for ResearchRadar."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.service import get_runtime, runtime_status
from src.highlighting import query_highlight_terms
from src.rag_engine import answer_with_evidence


FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

app = FastAPI(
    title="ResearchRadar API",
    description="Local, transparent TF-IDF search, LDA topics, and extractive RAG over ML-ArXiv-Papers.",
    version="2.0.0",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "RESEARCHRADAR_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_runtime() -> dict[str, Any]:
    try:
        return get_runtime()
    except Exception as exc:  # noqa: BLE001 - convert any artifact failure into a 503
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def result_payload(result: dict[str, Any]) -> dict[str, Any]:
    topic_id = result.get("topic_id")
    return {
        "row_index": int(result["row_index"]),
        "paper_id": str(result["paper_id"]),
        "title": str(result["title"]),
        "abstract": str(result["abstract"]),
        "score": float(result.get("score", 0.0)),
        "keywords": [str(term) for term in result.get("keywords", [])],
        "topic_id": None if topic_id is None else int(topic_id),
    }


def topic_payload(topic: dict[str, Any]) -> dict[str, Any]:
    return {
        "topic_id": int(topic["topic_id"]),
        "keywords": [str(keyword) for keyword in topic["keywords"]],
        "paper_count": int(topic["paper_count"]),
    }


def highlight_terms(query: str) -> list[str]:
    return [str(term) for term in query_highlight_terms(query)]


@app.get("/api/health")
def health() -> dict[str, Any]:
    ready, error = runtime_status()
    return {
        "status": "ok" if ready else "degraded",
        "artifacts_ready": ready,
        "error": error,
    }


@app.get("/api/overview")
def overview(runtime: dict[str, Any] = Depends(require_runtime)) -> dict[str, Any]:
    engine = runtime["engine"]
    topics = [topic_payload(topic) for topic in runtime["topics"]]
    metadata = runtime.get("metadata") or {}
    return {
        "dataset": str(metadata.get("dataset", "CShorten/ML-ArXiv-Papers")),
        "paper_count": int(len(runtime["papers"])),
        "feature_count": int(engine.index.matrix.shape[1]),
        "topic_count": len(topics),
        "topic_assignments": (
            int(len(engine.topic_model.assignments))
            if engine.topic_model is not None and engine.topic_model.assignments is not None
            else 0
        ),
        "topics": topics,
        "topic_distribution": [
            {"topic_id": topic["topic_id"], "paper_count": topic["paper_count"]}
            for topic in topics
        ],
        "common_terms": [
            {"term": str(term), "count": int(count)}
            for term, count in runtime["common_terms"]
        ],
        "cluster_distribution": runtime.get("cluster_distribution"),
    }


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(10, ge=1, le=100),
    min_score: float = Query(0.0, ge=0.0, le=1.0),
    topic_id: int | None = Query(None),
    expand: bool = Query(False),
    runtime: dict[str, Any] = Depends(require_runtime),
) -> dict[str, Any]:
    try:
        results, expanded_terms = runtime["engine"].search_explained(
            q, top_k, topic_id=topic_id, expand=expand
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    filtered = [result for result in results if float(result["score"]) >= min_score]
    return {
        "query": q,
        "results": [result_payload(result) for result in filtered],
        "expanded_terms": [str(term) for term in expanded_terms],
        "highlight_terms": highlight_terms(q),
        "total": len(filtered),
    }


@app.get("/api/papers/{row_index}/recommendations")
def recommendations(
    row_index: int,
    top_k: int = Query(5, ge=1, le=20),
    runtime: dict[str, Any] = Depends(require_runtime),
) -> dict[str, Any]:
    try:
        results = runtime["engine"].recommendations(row_index, top_k)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"results": [result_payload(result) for result in results]}


@app.get("/api/rag")
def rag(
    q: str = Query(..., min_length=1, description="Research question"),
    top_papers: int = Query(5, ge=1, le=50),
    top_sentences: int = Query(5, ge=1, le=100),
    max_per_paper: int = Query(2, ge=1, le=10),
    runtime: dict[str, Any] = Depends(require_runtime),
) -> dict[str, Any]:
    try:
        result = answer_with_evidence(
            runtime["engine"], q, top_papers, top_sentences, max_per_paper
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    evidence = [
        {
            "text": str(item["text"]),
            "citation": int(item["citation"]),
            "title": str(item["title"]),
            "paper_id": str(item["paper_id"]),
            "paper_score": float(item["paper_score"]),
            "evidence_score": float(item["evidence_score"]),
        }
        for item in result["evidence"]
    ]
    return {
        "question": str(result["question"]),
        "evidence": evidence,
        "sources": [result_payload(source) for source in result["sources"]],
        "query_terms": [str(term) for term in result.get("query_terms", [])],
        "matched_terms": [str(term) for term in result.get("matched_terms", [])],
        "coverage": float(result.get("coverage", 0.0)),
        "highlight_terms": highlight_terms(q),
    }


@app.get("/api/topics/{topic_id}")
def topic_detail(
    topic_id: int,
    runtime: dict[str, Any] = Depends(require_runtime),
) -> dict[str, Any]:
    topics = runtime["topics"]
    if not topics or not 0 <= topic_id < len(topics):
        raise HTTPException(status_code=404, detail="topic_id is outside the fitted topic range.")
    engine = runtime["engine"]
    topic_model = engine.topic_model
    assignments = np.asarray(topic_model.assignments)
    rows = runtime["papers"].iloc[:len(assignments)]
    topic_rows = rows[assignments == topic_id].head(10)
    papers = [
        result_payload(engine.result_for_row(int(row_index), 0.0))
        for row_index in topic_rows.index
    ]
    keywords = [
        {"term": str(term), "weight": float(weight)}
        for term, weight in topic_model.topic_keywords(topic_id, 10)
    ]
    return {
        "topic": topic_payload(topics[topic_id]),
        "keywords": keywords,
        "papers": papers,
    }


@app.get("/api/keywords")
def keyword_explore(
    keyword: str = Query(..., min_length=1),
    top_k: int = Query(10, ge=1, le=50),
    runtime: dict[str, Any] = Depends(require_runtime),
) -> dict[str, Any]:
    try:
        results = runtime["engine"].search(keyword, top_k)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    counts: dict[str, int] = {}
    normalized = keyword.lower()
    for result in results:
        for term in result.get("keywords", []):
            if normalized in term.lower():
                counts[term] = counts.get(term, 0) + 1
    associations = [
        {"term": str(term), "count": int(count)}
        for term, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "keyword": keyword,
        "results": [result_payload(result) for result in results],
        "associations": associations,
        "highlight_terms": highlight_terms(keyword),
    }


if (FRONTEND_DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "name": "ResearchRadar API",
            "docs": "/docs",
            "frontend": "Build the React app with `cd frontend && npm install && npm run build`.",
        }
